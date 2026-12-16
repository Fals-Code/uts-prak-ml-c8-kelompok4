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


def run_resampled(method, split, config, epochs=20):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    p = prepare_fit_validation_test(split["X_train"], split["X_test"], split["y_train"], SEED)
    X_res, y_res = resample_training(p["train_features"], p["train_labels"], method)
    X_val, y_val = p["validation_features"], p["validation_labels"]
    X_test, y_test = p["test_features"], split["y_test"]

    model = build_cnn(X_res.shape[1], config)
    model.compile(optimizer=tf.keras.optimizers.Adam(config["learning_rate"]),
                  loss="binary_crossentropy", metrics=[tf.keras.metrics.AUC(name="auc")])
    # Validation stays imbalanced, so val_loss is misleading after resampling; monitor val_auc.
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=3,
                                            restore_best_weights=True)
    start = time.perf_counter()
    history = model.fit(X_res[..., None], np.asarray(y_res, dtype="int8"), epochs=epochs,
                        batch_size=BATCH[method], callbacks=[stop], verbose=0,
                        validation_data=(X_val[..., None], np.asarray(y_val)))
    train_time = time.perf_counter() - start
    start = time.perf_counter()
    prob = model.predict(X_test[..., None], verbose=0).ravel()
    test_time = time.perf_counter() - start
    pred = prob >= THRESHOLD
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()

    MODELS.mkdir(parents=True, exist_ok=True)
    model.save(MODELS / f"{method}.keras")
    joblib.dump(p["scaler"], MODELS / f"{method}_scaler.joblib")
    pd.DataFrame({"row_number": np.arange(len(y_test)), "Class": np.asarray(y_test),
                  "fraud_probability": prob, "prediction_at_0_5": pred.astype("int8")}
                 ).to_csv(MODELS / f"{method}_test_predictions.csv", index=False)
    # Same keys and order as Falah's run_scenario so the CSVs can be concatenated.
    return {"scenario": method, "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, prob), "train_time_sec": train_time,
            "test_time_sec": test_time, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "feature_count": int(X_res.shape[1]), "seed": SEED, "threshold": THRESHOLD,
            **runtime_metadata(), "config": config, "epochs_max": epochs,
            "pca_explained_variance": None, "pca_components": None,
            "input_shape": list(model.input_shape), "output_shape": list(model.output_shape),
            "fit_label_counts": {str(k): int(v) for k, v in pd.Series(y_res).value_counts().items()},
            "fit_loss": [float(x) for x in history.history["loss"]],
            "val_loss": [float(x) for x in history.history["val_loss"]],
            "epochs_trained": len(history.history["loss"])}


def main():
    split, config = load()
    class_distribution(split).to_csv(RESULTS / "jamal_class_distribution.csv", index=False)
    results = [run_resampled(method, split, config) for method in METHODS]
    pd.DataFrame(results).to_csv(RESULTS / "jamal_metrics.csv", index=False)


if __name__ == "__main__":
    main()
