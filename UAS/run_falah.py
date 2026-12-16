"""Create a canonical split, tune on training validation, run Scenarios 1-2."""
import json
from pathlib import Path

import joblib
import pandas as pd
from pipeline import (SEED, run_scenario, runtime_metadata, save_split, split_data,
                      tuning_split, tune_cnn)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw" / "creditcard.csv"
OUT = ROOT / "artifacts"


def run_scenarios(split, X_train, X_test, config, directory):
    return [
        run_scenario("baseline", X_train, X_test, split["y_train"], split["y_test"],
                     config, directory),
        run_scenario("pca", X_train, X_test, split["y_train"], split["y_test"],
                     config, directory, pca_components=0.95),
    ]


def main():
    raw = pd.read_csv(DATA)
    split = split_data(raw)
    save_split(split, OUT / "split")
    joblib_path = OUT / "models"
    joblib_path.mkdir(parents=True, exist_ok=True)
    X_fit, X_val, y_fit, y_val, tuning_scaler = tuning_split(split["X_train"], split["y_train"])
    best, tuning = tune_cnn(X_fit, y_fit, X_val=X_val, y_val=y_val)
    joblib.dump(tuning_scaler, joblib_path / "tuning_scaler.joblib")
    (OUT / "tuning.json").write_text(json.dumps({"candidates": tuning, "selected": best,
        "selection_split": "80% train / 20% validation of training split", "seed": SEED,
        "runtime": runtime_metadata()}, indent=2), encoding="utf-8")
    results = run_scenarios(split, split["X_train"], split["X_test"], best, joblib_path)
    metrics = pd.DataFrame(results)
    confusions = pd.DataFrame([{k: result[k] for k in ("scenario", "tn", "fp", "fn", "tp")}
                               for result in results])
    metrics.to_csv(OUT / "metrics.csv", index=False)
    confusions.to_csv(OUT / "confusion_matrices.csv", index=False)
    (OUT / "tuning.json").write_text(json.dumps({"candidates": tuning, "selected": best,
        "selection_split": "80% train / 20% validation of training split", "seed": SEED,
        "runtime": runtime_metadata(),
        "manifest": split["manifest"]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
