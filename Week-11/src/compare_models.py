"""Tahap 3: perbandingan XGBoost vs LightGBM vs persistence.

Skrip ini TIDAK melatih atau menyetel ulang model. Ia hanya membaca artefak
yang sudah disimpan (metrik, hasil CV, prediksi test), memverifikasi bahwa
metrik tersimpan dapat direproduksi dari prediksi test, memilih model dengan
aturan validasi yang sama, lalu menulis tabel, keputusan, dan grafik.

Jalankan dari folder Week-11:
    python -m src.compare_models
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import METRIC_NAMES, evaluate_regression
from src.gold_data_pipeline import WEEK_DIR

RESULTS_DIR = WEEK_DIR / "results" / "gold"
FIGURES_DIR = WEEK_DIR / "figures" / "gold"
MODEL_KEYS = ("xgboost", "lightgbm")
DISPLAY = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "persistence": "Persistence"}
TIE_TOLERANCE = 1e-12


def load_metrics(key: str, results_dir: Path = RESULTS_DIR) -> dict:
    return json.loads((results_dir / f"{key}_metrics.json").read_text(encoding="utf-8"))


def load_predictions(key: str, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    return pd.read_csv(results_dir / f"{key}_test_predictions.csv")


def select_best_model(cv_means: dict[str, dict[str, float]]) -> dict:
    """Pilih model dari mean CV (training saja).

    Urutan aturan: RMSE CV terendah; jika selisih <= toleransi, R2 CV tertinggi;
    jika masih sama, MAE CV terendah. Test set tidak dipakai di sini.
    """
    if not cv_means:
        raise ValueError("cv_means kosong")
    names = list(cv_means)

    best = names[0]
    reason = "RMSE CV terendah"
    for name in names[1:]:
        a, b = cv_means[best], cv_means[name]
        if abs(b["RMSE"] - a["RMSE"]) > TIE_TOLERANCE:
            if b["RMSE"] < a["RMSE"]:
                best = name
        elif abs(b["R2"] - a["R2"]) > TIE_TOLERANCE:
            reason = "RMSE CV imbang; dipilih R2 CV tertinggi"
            if b["R2"] > a["R2"]:
                best = name
        else:
            reason = "RMSE dan R2 CV imbang; dipilih MAE CV terendah"
            if b["MAE"] < a["MAE"]:
                best = name
    return {"selected": best, "reason": reason}


def verify_stored_test_metrics(key: str, results_dir: Path = RESULTS_DIR,
                               rtol: float = 1e-9) -> dict[str, float]:
    """Hitung ulang metrik test dari tabel prediksi dan cocokkan dengan JSON."""
    pred = load_predictions(key, results_dir)
    stored = load_metrics(key, results_dir)[f"{key}_testing"]
    recomputed = evaluate_regression(pred["actual"], pred[f"{key}_prediction"])
    for name in METRIC_NAMES:
        if not np.isclose(recomputed[name], stored[name], rtol=rtol, atol=1e-12):
            raise ValueError(f"Metrik {key}/{name} tidak cocok: "
                             f"{recomputed[name]} vs {stored[name]}")
    return recomputed


def check_same_test_targets(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Pastikan kedua model dievaluasi pada 342 target test yang identik."""
    x = load_predictions("xgboost", results_dir)
    l = load_predictions("lightgbm", results_dir)
    cols = ["source_row", "target_row", "source_date", "target_date", "actual",
            "persistence_prediction"]
    if len(x) != len(l):
        raise ValueError("Jumlah baris test berbeda antar model")
    for col in cols:
        if not (x[col].astype(str).tolist() == l[col].astype(str).tolist()
                or np.allclose(x[col].to_numpy(dtype=float), l[col].to_numpy(dtype=float))):
            raise ValueError(f"Kolom {col} berbeda antar model")
    merged = x[cols].copy()
    merged["xgboost_prediction"] = x["xgboost_prediction"]
    merged["lightgbm_prediction"] = l["lightgbm_prediction"]
    return merged


def build_comparison(results_dir: Path = RESULTS_DIR) -> dict:
    metrics = {k: load_metrics(k, results_dir) for k in MODEL_KEYS}
    test_table = check_same_test_targets(results_dir)
    for k in MODEL_KEYS:
        verify_stored_test_metrics(k, results_dir)

    persistence = metrics["xgboost"]["persistence_testing"]
    if metrics["lightgbm"]["persistence_testing"] != persistence:
        raise ValueError("Metrik persistence berbeda antar model")

    rows = []
    for k in MODEL_KEYS:
        m = metrics[k]
        rows.append({"model": DISPLAY[k], "subset": "training", **m[f"{k}_training"]})
        rows.append({"model": DISPLAY[k], "subset": "cv_mean", **m[f"{k}_cv"]["mean"]})
        rows.append({"model": DISPLAY[k], "subset": "testing", **m[f"{k}_testing"]})
    rows.append({"model": "Persistence", "subset": "testing", **persistence})
    table = pd.DataFrame(rows, columns=["model", "subset", *METRIC_NAMES])

    cv_means = {k: metrics[k][f"{k}_cv"]["mean"] for k in MODEL_KEYS}
    choice = select_best_model(cv_means)
    selected = choice["selected"]

    fold_rows = []
    for k in MODEL_KEYS:
        for i, fm in enumerate(metrics[k][f"{k}_cv"]["fold_metrics"], 1):
            fold_rows.append({"model": DISPLAY[k], "fold": i, **fm})
    folds = pd.DataFrame(fold_rows)

    def vs_persistence(k: str) -> float:
        t = metrics[k][f"{k}_testing"]["RMSE"]
        return (t - persistence["RMSE"]) / persistence["RMSE"] * 100.0

    decision = {
        "selected_model": selected,
        "selected_display": DISPLAY[selected],
        "selection_basis": "Mean CV RMSE (TimeSeriesSplit 5 fold, training saja); "
                           "tie-break R2 CV lalu MAE CV.",
        "selection_reason": choice["reason"],
        "cv_mean_rmse": {k: cv_means[k]["RMSE"] for k in MODEL_KEYS},
        "cv_mean_r2": {k: cv_means[k]["R2"] for k in MODEL_KEYS},
        "cv_mean_mae": {k: cv_means[k]["MAE"] for k in MODEL_KEYS},
        "test_rmse": {k: metrics[k][f"{k}_testing"]["RMSE"] for k in MODEL_KEYS},
        "persistence_test_rmse": persistence["RMSE"],
        "test_rmse_vs_persistence_percent": {k: vs_persistence(k) for k in MODEL_KEYS},
        "beats_persistence_on_test": {k: vs_persistence(k) < 0 for k in MODEL_KEYS},
        "n_test": int(len(test_table)),
        "metrics_reproduced_from_predictions": True,
        "note": "Test set tidak dipakai untuk memilih model. Tidak ada model yang "
                "mengungguli persistence pada test set; R2 tinggi saja bukan bukti "
                "keunggulan forecasting.",
    }
    return {"table": table, "folds": folds, "decision": decision, "test_table": test_table}


def _plots(result: dict, figures_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    table, folds, test = result["table"], result["folds"], result["test_table"]
    colors = {"XGBoost": "#1f77b4", "LightGBM": "#2ca02c", "Persistence": "#7f7f7f"}
    out = []

    # 1) metrik test
    t = table[table.subset == "testing"].set_index("model")
    order = ["XGBoost", "LightGBM", "Persistence"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(2)
    w = 0.25
    for i, name in enumerate(order):
        axes[0].bar(x + (i - 1) * w, [t.loc[name, "MAE"], t.loc[name, "RMSE"]], w,
                    label=name, color=colors[name])
    axes[0].set_xticks(x, ["MAE", "RMSE"])
    axes[0].set_ylabel("Satuan harga dataset")
    axes[0].set_title("MAE dan RMSE (test)")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(ncol=3, loc="upper center", fontsize=8)
    axes[1].bar(order, [t.loc[n, "MAPE"] for n in order], color=[colors[n] for n in order])
    axes[1].set_title("MAPE % (test)")
    axes[2].bar(order, [t.loc[n, "R2"] for n in order], color=[colors[n] for n in order])
    axes[2].set_ylim(0.96, 0.98)
    axes[2].set_title("R² (test, sumbu dipotong 0,96-0,98)")
    fig.tight_layout()
    p = figures_dir / "comparison_test_metrics.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    out.append(p)

    # 2) RMSE per fold CV
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, name in enumerate(["XGBoost", "LightGBM"]):
        sub = folds[folds.model == name]
        ax.bar(sub.fold + (i - 0.5) * 0.35, sub.RMSE, 0.35, label=name, color=colors[name])
    ax.set_xlabel("Fold TimeSeriesSplit")
    ax.set_ylabel("RMSE validasi (satuan harga dataset)")
    ax.set_title("RMSE CV per fold")
    ax.legend()
    fig.tight_layout()
    p = figures_dir / "comparison_cv_rmse_per_fold.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    out.append(p)

    # 3) deret waktu test
    dates = pd.to_datetime(test["target_date"])
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(dates, test["actual"], color="black", lw=1.4, label="Aktual")
    ax.plot(dates, test["persistence_prediction"], color=colors["Persistence"],
            lw=1, ls=":", label="Persistence")
    ax.plot(dates, test["xgboost_prediction"], color=colors["XGBoost"], lw=1, label="XGBoost")
    ax.plot(dates, test["lightgbm_prediction"], color=colors["LightGBM"], lw=1, label="LightGBM")
    ax.set_xlabel("Tanggal target")
    ax.set_ylabel("GLD adjusted close (satuan harga dataset)")
    ax.set_title("Aktual vs prediksi pada test set (342 target)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    p = figures_dir / "comparison_test_timeseries.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    out.append(p)
    return out


def write_outputs(result: dict, results_dir: Path = RESULTS_DIR,
                  figures_dir: Path = FIGURES_DIR, make_plots: bool = True) -> list[Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    written = []
    p = results_dir / "model_comparison.csv"
    result["table"].to_csv(p, index=False)
    written.append(p)
    p = results_dir / "cv_fold_rmse_comparison.csv"
    result["folds"].to_csv(p, index=False)
    written.append(p)
    p = results_dir / "model_selection.json"
    p.write_text(json.dumps(result["decision"], indent=2, allow_nan=False) + "\n",
                 encoding="utf-8")
    written.append(p)
    if make_plots:
        written.extend(_plots(result, figures_dir))
    return written


def main() -> None:
    result = build_comparison()
    files = write_outputs(result)
    pd.set_option("display.width", 140)
    print(result["table"].round(6).to_string(index=False))
    print()
    print(json.dumps(result["decision"], indent=2))
    print()
    for f in files:
        print("ditulis:", f.relative_to(WEEK_DIR))


if __name__ == "__main__":
    main()