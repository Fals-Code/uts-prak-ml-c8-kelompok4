"""Smoke test aplikasi Streamlit. Dilewati otomatis bila library belum terpasang."""
from __future__ import annotations

import sys
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parents[1]
if str(WEEK_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK_DIR))

try:
    import pytest  # type: ignore
except ImportError:
    pytest = None

try:
    import streamlit  # type: ignore
    from streamlit.testing.v1 import AppTest  # type: ignore
except ImportError:
    AppTest = None

# Cek dependensi opsional
MISSING_DEPS = []
for dep in ("streamlit", "xgboost", "lightgbm"):
    try:
        __import__(dep)
    except ImportError:
        MISSING_DEPS.append(dep)

if pytest is not None and MISSING_DEPS:
    pytestmark = pytest.mark.skip(
        reason=f"Library belum terpasang: {', '.join(MISSING_DEPS)}"
    )

APP = WEEK_DIR / "app" / "streamlit_app.py"


def _ensure_artifacts() -> None:
    from src import compare_models as cm
    if not (cm.RESULTS_DIR / "model_selection.json").exists() or not (cm.RESULTS_DIR / "model_comparison.csv").exists():
        cm.write_outputs(cm.build_comparison(), make_plots=False)


if pytest is not None:
    @pytest.fixture(autouse=True, scope="module")
    def ensure_comparison_artifacts():
        """Pastikan artefak perbandingan tersedia sebelum app dijalankan."""
        _ensure_artifacts()


def test_app_starts_without_exception_and_predicts() -> None:
    if MISSING_DEPS or AppTest is None:
        if pytest is not None:
            pytest.skip(f"Library belum terpasang: {', '.join(MISSING_DEPS)}")
        else:
            print(f"SKIPPED: Library belum terpasang ({', '.join(MISSING_DEPS)})")
            return

    _ensure_artifacts()

    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, f"Aplikasi mengalami eksepsi: {[e.value for e in at.exception]}"
    assert len(at.title) > 0
    assert at.title[0].value.startswith("Prediksi Harga GLD ETF")
    # mode default: tanggal terakhir pada data testing -> ada metrik prediksi
    assert len(at.metric) >= 3


def test_app_can_select_history_and_switch_model() -> None:
    if MISSING_DEPS or AppTest is None:
        if pytest is not None:
            pytest.skip(f"Library belum terpasang: {', '.join(MISSING_DEPS)}")
        else:
            print(f"SKIPPED: Library belum terpasang ({', '.join(MISSING_DEPS)})")
            return

    _ensure_artifacts()

    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, f"Aplikasi mengalami eksepsi: {[e.value for e in at.exception]}"
    if len(at.sidebar.selectbox) > 0:
        at.sidebar.selectbox[0].select("lightgbm").run()
        assert not at.exception, f"Gagal saat mengganti model ke LightGBM: {[e.value for e in at.exception]}"
        assert len(at.metric) >= 3


if __name__ == "__main__":
    if MISSING_DEPS:
        print(f"Dilewati otomatis: library {', '.join(MISSING_DEPS)} belum terpasang.")
        print("Untuk menjalankan test ini, pasang dependensi:")
        print("    pip install -r requirements.txt")
    else:
        test_app_starts_without_exception_and_predicts()
        test_app_can_select_history_and_switch_model()
        print("test_streamlit_app PASSED")
