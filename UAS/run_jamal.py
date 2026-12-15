"""Scenario 3 (SMOTE) and 4 (RUS): scale -> resample training only -> CNN."""
import ast
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)

from pipeline import (SEED, THRESHOLD, build_cnn, prepare_fit_validation_test,
                      resample_training, runtime_metadata, split_data)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw" / "creditcard.csv"
MODELS = ROOT / "artifacts" / "models"
RESULTS = ROOT / "results"
METHODS = ("smote", "rus")          # scenario 3, scenario 4
BATCH = {"smote": 2048, "rus": 32}  # RUS leaves ~600 rows, so a small batch is needed


def load():
    split = split_data(pd.read_csv(DATA))
    base = pd.read_csv(RESULTS / "falah_metrics.csv").set_index("scenario").loc["baseline"]
    assert len(split["y_test"]) == base[["tn", "fp", "fn", "tp"]].sum(), "split differs from Falah"
    assert split["y_test"].sum() == base["fn"] + base["tp"], "split differs from Falah"
    return split, ast.literal_eval(base["config"])


def class_distribution(split):
    p = prepare_fit_validation_test(split["X_train"], split["X_test"], split["y_train"], SEED)
    before = p["train_labels"].value_counts()
    rows = []
    for method in METHODS:
        _, y_res = resample_training(p["train_features"], p["train_labels"], method)
        after = pd.Series(y_res).value_counts()
        rows.append({"scenario": method, "before_0": before[0], "before_1": before[1],
                     "after_0": after[0], "after_1": after[1]})
    return pd.DataFrame(rows)


def main():
    split, config = load()
    class_distribution(split).to_csv(RESULTS / "jamal_class_distribution.csv", index=False)


if __name__ == "__main__":
    main()
