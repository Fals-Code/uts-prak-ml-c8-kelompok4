"""Logika murni untuk UI Streamlit (tanpa import streamlit, agar dapat diuji)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.gold_data_pipeline import FEATURES, WEEK_DIR

SELECTION_PATH = WEEK_DIR / "results" / "gold" / "model_selection.json"
MODEL_DIR = WEEK_DIR / "models" / "gold"


def load_selection(path: Path = SELECTION_PATH) -> dict:
    """Baca keputusan model dari compare_models; gagal jelas bila belum dijalankan."""
    if not Path(path).exists():
        raise FileNotFoundError(
            "model_selection.json belum ada. Jalankan: python -m src.compare_models")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("selected_model") not in ("xgboost", "lightgbm"):
        raise ValueError("selected_model tidak valid")
    return data


def model_path(key: str) -> Path:
    return MODEL_DIR / f"{key}_pipeline.joblib"


def build_features_from_history(open_: float, high: float, low: float, close: float,
                                volume: float, prev_closes: list[float]) -> dict[str, float]:
    """Bentuk 11 fitur persis seperti pipeline Falah.

    prev_closes berurutan dari terlama ke terbaru: [Close(t-5), ..., Close(t-1)].
    """
    if len(prev_closes) != 5:
        raise ValueError("Butuh tepat 5 Close sebelumnya: t-5 sampai t-1")
    prev = np.asarray(prev_closes, dtype=float)
    return {
        "Open": float(open_), "High": float(high), "Low": float(low),
        "Close": float(close), "Volume": float(volume),
        "close_lag_1": float(prev[-1]),
        "close_lag_5": float(prev[0]),
        "close_mean_prev_5": float(prev.mean()),
        "close_std_prev_5": float(prev.std(ddof=1)),
        "close_return_1": float(close / prev[-1] - 1.0),
        "close_return_5": float(close / prev[0] - 1.0),
    }


def validate_features(values: dict[str, float]) -> list[str]:
    """Kembalikan daftar pesan kesalahan (kosong berarti valid)."""
    errors: list[str] = []
    missing = [f for f in FEATURES if f not in values]
    if missing:
        return [f"Fitur hilang: {', '.join(missing)}"]
    for name in FEATURES:
        v = values[name]
        try:
            ok = math.isfinite(float(v))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            errors.append(f"{name} harus berupa angka yang valid (bukan kosong/NaN/tak hingga).")
    if errors:
        return errors
    for name in ("Open", "High", "Low", "Close", "close_lag_1", "close_lag_5",
                 "close_mean_prev_5"):
        if values[name] <= 0:
            errors.append(f"{name} harus lebih besar dari 0.")
    if values["Volume"] < 0:
        errors.append("Volume tidak boleh negatif.")
    if values["close_std_prev_5"] < 0:
        errors.append("close_std_prev_5 tidak boleh negatif.")
    if not errors:
        if values["High"] < max(values["Open"], values["Close"], values["Low"]):
            errors.append("High harus >= Open, Close, dan Low.")
        if values["Low"] > min(values["Open"], values["Close"], values["High"]):
            errors.append("Low harus <= Open, Close, dan High.")
    return errors


def range_warnings(values: dict[str, float], train_close_min: float,
                   train_close_max: float) -> list[str]:
    """Peringatan (bukan error) bila Close di luar rentang data latih."""
    warnings = []
    c = values["Close"]
    if c < train_close_min or c > train_close_max:
        warnings.append(
            f"Close {c:.2f} berada di luar rentang data latih "
            f"({train_close_min:.2f} sampai {train_close_max:.2f}). Model berbasis "
            "pohon tidak mengekstrapolasi dengan baik; hasil kurang dapat diandalkan.")
    return warnings


def to_frame(values: dict[str, float]) -> pd.DataFrame:
    """DataFrame satu baris dengan urutan kolom FEATURES."""
    errors = validate_features(values)
    if errors:
        raise ValueError("; ".join(errors))
    return pd.DataFrame([[float(values[f]) for f in FEATURES]], columns=list(FEATURES))


def format_metric_table(table: pd.DataFrame) -> pd.DataFrame:
    """Tabel metrik siap tampil (angka dibulatkan, label subset dalam Indonesia)."""
    labels = {"training": "Training", "cv_mean": "CV rata-rata", "testing": "Testing"}
    out = table.copy()
    out["subset"] = out["subset"].map(labels).fillna(out["subset"])
    out = out.rename(columns={"model": "Model", "subset": "Subset", "MAPE": "MAPE (%)"})
    for col in ("MAE", "MAPE (%)", "MSE", "RMSE", "R2"):
        out[col] = out[col].astype(float).round(6)
    return out