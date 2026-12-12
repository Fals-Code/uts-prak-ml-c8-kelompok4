"""Create the canonical split, tune on training validation, run scenarios 1–2."""
import json
from pathlib import Path

import joblib
import pandas as pd
from pipeline import SEED, run_scenario, runtime_metadata, save_split, scale_data, split_data, tuning_split, tune_cnn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw" / "creditcard.csv"
OUT = ROOT / "artifacts"


def main():
    runtime_dir = OUT / "models"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    archived_metrics = pd.read_csv(runtime_dir / "previous_metrics.csv") if (runtime_dir / "previous_metrics.csv").exists() else None
    archived_confusions = pd.read_csv(runtime_dir / "previous_confusion_matrices.csv") if (runtime_dir / "previous_confusion_matrices.csv").exists() else None
    for name in ("metrics.csv", "confusion_matrices.csv", "tuning.json"):
        old = OUT / name
        if old.exists():
            old.replace(runtime_dir / f"previous_{name}")
    for name in ("pca",):
        for suffix in (".keras", ".json", "_pca.joblib"):
            old = runtime_dir / f"{name}{suffix}"
            if old.exists():
                old.replace(runtime_dir / f"previous_{name}{suffix}")
    for suffix in ("_test_predictions.csv", "_scaler.joblib"):
        old = runtime_dir / f"pca{suffix}"
        if old.exists():
                old.replace(runtime_dir / f"previous_pca{suffix}")
    for name in ("metrics.csv", "confusion_matrices.csv", "pca_prediction_audit.json"):
        old = OUT / name
        if old.exists():
            old.replace(runtime_dir / f"previous_{name}")
    raw = pd.read_csv(DATA)
    split = split_data(raw)
    save_split(split, OUT / "split")
    joblib_path = OUT / "models"
    joblib_path.mkdir(parents=True, exist_ok=True)
    X_fit, X_val, y_fit, y_val, tuning_scaler = tuning_split(split["X_train"], split["y_train"])
    best, tuning = tune_cnn(X_fit, y_fit, X_val=X_val, y_val=y_val)
    X_train, X_test, scaler = scale_data(split["X_train"], split["X_test"])
    joblib.dump(scaler, joblib_path / "scaler.joblib")
    joblib.dump(tuning_scaler, joblib_path / "tuning_scaler.joblib")
    (OUT / "tuning.json").write_text(json.dumps({"candidates": tuning, "selected": best,
        "selection_split": "80% train / 20% validation of training split", "seed": SEED,
        "runtime": runtime_metadata()}, indent=2), encoding="utf-8")
    results = [run_scenario("pca", X_train, X_test, split["y_train"], split["y_test"], best,
                            joblib_path, pca_components=0.95)]
    metrics = pd.DataFrame(results)
    confusions = pd.DataFrame([{k: result[k] for k in ("scenario", "tn", "fp", "fn", "tp")}
                               for result in results])
    if archived_metrics is not None:
        metrics = pd.concat([archived_metrics[archived_metrics.scenario == "baseline"], metrics], ignore_index=True)
    if archived_confusions is not None:
        confusions = pd.concat([archived_confusions[archived_confusions.scenario == "baseline"], confusions], ignore_index=True)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    confusions.to_csv(OUT / "confusion_matrices.csv", index=False)
    (OUT / "pca_prediction_audit.json").write_text(json.dumps({
        "scenario": "pca", "roc_auc_source": "continuous sigmoid probability for Class=1",
        "prediction_artifact": "models/pca_test_predictions.csv",
        "score_count": len(split["y_test"]),
        "threshold": results[0]["threshold"],
        "confusion_matrix_rows_true_cols_pred": [[results[0]["tn"], results[0]["fp"]],
                                                   [results[0]["fn"], results[0]["tp"]]]
    }, indent=2), encoding="utf-8")
    (OUT / "tuning.json").write_text(json.dumps({"candidates": tuning, "selected": best,
        "selection_split": "80% train / 20% validation of training split", "seed": SEED,
        "runtime": runtime_metadata(),
        "manifest": split["manifest"]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
