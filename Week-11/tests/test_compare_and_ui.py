"""Tes Tahap 3: perbandingan model dan logika UI. Tidak melatih model apa pun."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

WEEK_DIR = Path(__file__).resolve().parents[1]
if str(WEEK_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK_DIR))

try:
    import pytest  # type: ignore
except ImportError:
    class _Approx:
        def __init__(self, expected, abs=1e-6):
            self.expected = expected
            self.abs = abs

        def __eq__(self, actual):
            return abs(actual - self.expected) <= self.abs

        def __repr__(self):
            return f"approx({self.expected} ± {self.abs})"

    class _Raises:
        def __init__(self, exc_type):
            self.exc_type = exc_type

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            if exc_type is None:
                raise AssertionError(f"Expected exception {self.exc_type.__name__} was not raised")
            return issubclass(exc_type, self.exc_type)

    class _FakePytest:
        @staticmethod
        def approx(expected, abs=1e-6):
            return _Approx(expected, abs)

        @staticmethod
        def raises(exc_type):
            return _Raises(exc_type)

        @staticmethod
        def fixture(*args, **kwargs):
            def decorator(fn):
                return fn
            return decorator

        class mark:
            @staticmethod
            def parametrize(argnames, argvalues):
                def decorator(fn):
                    fn._parametrize = (argnames, argvalues)
                    return fn
                return decorator

    pytest = _FakePytest()

from src import compare_models as cm
from src import ui_logic as ui
from src.gold_data_pipeline import FEATURES, load_gold_data, make_gold_samples


def _ensure_artifacts() -> None:
    if not (cm.RESULTS_DIR / "model_selection.json").exists() or not (cm.RESULTS_DIR / "model_comparison.csv").exists():
        cm.write_outputs(cm.build_comparison(), make_plots=False)


@pytest.fixture(autouse=True, scope="module")
def ensure_comparison_artifacts():
    """Pastikan artefak perbandingan tersedia sebelum tes perbandingan berjalan."""
    _ensure_artifacts()


def _m(rmse, r2=0.5, mae=4.0):
    return {"RMSE": rmse, "R2": r2, "MAE": mae}


# ---- aturan seleksi ----------------------------------------------------
def test_select_lowest_cv_rmse():
    out = cm.select_best_model({"xgboost": _m(5.40), "lightgbm": _m(5.51)})
    assert out["selected"] == "xgboost"
    out = cm.select_best_model({"xgboost": _m(5.60), "lightgbm": _m(5.51)})
    assert out["selected"] == "lightgbm"


def test_select_tiebreak_r2_then_mae():
    out = cm.select_best_model({"xgboost": _m(5.0, r2=0.40), "lightgbm": _m(5.0, r2=0.50)})
    assert out["selected"] == "lightgbm" and "R2" in out["reason"]
    out = cm.select_best_model({"xgboost": _m(5.0, 0.5, 4.2), "lightgbm": _m(5.0, 0.5, 4.0)})
    assert out["selected"] == "lightgbm" and "MAE" in out["reason"]


def test_select_rejects_empty():
    with pytest.raises(ValueError):
        cm.select_best_model({})


# ---- konsistensi artefak ----------------------------------------------
def test_stored_test_metrics_reproducible_from_predictions():
    for key in cm.MODEL_KEYS:
        cm.verify_stored_test_metrics(key)


def test_same_342_test_targets_and_persistence():
    table = cm.check_same_test_targets()
    assert len(table) == 342
    close = load_gold_data().frame.Close
    expected = close.loc[table.source_row.to_numpy()].to_numpy(float)
    np.testing.assert_allclose(table.persistence_prediction.to_numpy(float), expected,
                               rtol=0, atol=1e-9)   # persistence = Close(t)


def test_build_comparison_decision(tmp_path=None):
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as td:
            return test_build_comparison_decision(Path(td))
    result = cm.build_comparison()
    d = result["decision"]
    assert d["selected_model"] == "xgboost"          # mean CV RMSE 5.4069 < 5.5098
    assert d["n_test"] == 342
    assert d["beats_persistence_on_test"] == {"xgboost": False, "lightgbm": False}
    assert d["test_rmse_vs_persistence_percent"]["xgboost"] == pytest.approx(8.43, abs=0.01)
    assert d["test_rmse_vs_persistence_percent"]["lightgbm"] == pytest.approx(10.52, abs=0.01)
    files = cm.write_outputs(result, tmp_path / "r", tmp_path / "f", make_plots=False)
    saved = json.loads((tmp_path / "r" / "model_selection.json").read_text(encoding="utf-8"))
    assert saved["selected_model"] == d["selected_model"] and len(files) == 3
    assert set(result["table"].columns) == {"model", "subset", "MAE", "MAPE", "MSE", "RMSE", "R2"}


def test_saved_selection_file_matches_fresh_computation():
    _ensure_artifacts()
    saved = ui.load_selection()
    assert saved["selected_model"] == cm.build_comparison()["decision"]["selected_model"]


def test_load_selection_missing_file(tmp_path=None):
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as td:
            return test_load_selection_missing_file(Path(td))
    with pytest.raises(FileNotFoundError):
        ui.load_selection(tmp_path / "nope.json")


# ---- logika input UI ----------------------------------------------------
def test_manual_features_match_real_pipeline():
    ds = load_gold_data()
    samples = make_gold_samples(ds)
    close = ds.frame.Close
    for row in (samples.X.index[0], samples.X.index[800], samples.X.index[-1]):
        f = ds.frame.loc[row]
        loc_idx = ds.frame.index.get_loc(row)
        prev = [float(v) for v in close.iloc[loc_idx - 5:loc_idx]]
        built = ui.build_features_from_history(f.Open, f.High, f.Low, f.Close, f.Volume, prev)
        assert list(built) == list(FEATURES)
        np.testing.assert_allclose([built[c] for c in FEATURES],
                                   samples.X.loc[row, list(FEATURES)].to_numpy(float),
                                   rtol=1e-12, atol=1e-12)


def _valid():
    return ui.build_features_from_history(120, 121, 119, 120.5, 8_000_000,
                                          [119, 119.5, 120, 120.2, 120.4])


def test_valid_input_passes_and_frame_order():
    v = _valid()
    assert ui.validate_features(v) == []
    frame = ui.to_frame(v)
    assert tuple(frame.columns) == FEATURES and frame.shape == (1, 11)


@pytest.mark.parametrize("change", [
    {"High": 100.0},               # High di bawah Low/Close
    {"Low": 130.0},                # Low di atas High
    {"Volume": -1.0},
    {"Close": -5.0},
    {"Open": float("nan")},
    {"close_std_prev_5": -0.1},
    {"Close": float("inf")},
])
def test_invalid_inputs_rejected(change):
    v = _valid()
    v.update(change)
    assert ui.validate_features(v)
    with pytest.raises(ValueError):
        ui.to_frame(v)


def test_missing_feature_and_wrong_history_length():
    v = _valid()
    v.pop("Volume")
    assert "Fitur hilang" in ui.validate_features(v)[0]
    with pytest.raises(ValueError):
        ui.build_features_from_history(1, 1, 1, 1, 1, [1, 2, 3])


def test_range_warning_only_outside_training_range():
    v = _valid()
    assert ui.range_warnings(v, 100, 130) == []
    assert len(ui.range_warnings(v, 130, 150)) == 1


def test_format_metric_table_labels():
    _ensure_artifacts()
    out = ui.format_metric_table(pd.read_csv(cm.RESULTS_DIR / "model_comparison.csv"))
    assert {"Model", "Subset", "MAPE (%)"} <= set(out.columns)
    assert "CV rata-rata" in out.Subset.tolist()


if __name__ == "__main__":
    _ensure_artifacts()
    test_select_lowest_cv_rmse()
    test_select_tiebreak_r2_then_mae()
    test_select_rejects_empty()
    test_stored_test_metrics_reproducible_from_predictions()
    test_same_342_test_targets_and_persistence()
    test_build_comparison_decision()
    test_saved_selection_file_matches_fresh_computation()
    test_load_selection_missing_file()
    test_manual_features_match_real_pipeline()
    test_valid_input_passes_and_frame_order()
    for c in [
        {"High": 100.0}, {"Low": 130.0}, {"Volume": -1.0}, {"Close": -5.0},
        {"Open": float("nan")}, {"close_std_prev_5": -0.1}, {"Close": float("inf")},
    ]:
        test_invalid_inputs_rejected(c)
    test_missing_feature_and_wrong_history_length()
    test_range_warning_only_outside_training_range()
    test_format_metric_table_labels()
    print("test_compare_and_ui: ALL 14 TESTS PASSED!")
