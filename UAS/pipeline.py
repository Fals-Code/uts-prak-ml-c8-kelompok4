"""Shared, leakage-safe pipeline for the credit-card CNN assignment."""

import json
import platform
import random
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import joblib
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

SEED = 42
TARGET = "Class"
THRESHOLD = 0.5
CONFIGS = ({"filters": 16, "kernel_size": 3, "learning_rate": 0.001},
           {"filters": 32, "kernel_size": 5, "learning_rate": 0.001})


def runtime_metadata():
    import tensorflow as tf
    return {"python_version": platform.python_version(), "tensorflow_version": tf.__version__,
            "numpy_version": version("numpy"), "pandas_version": version("pandas"),
            "scikit_learn_version": version("scikit-learn"),
            "imbalanced_learn_version": version("imbalanced-learn")}


def split_data(frame, target=TARGET, test_size=0.2, seed=SEED):
    if target not in frame or frame[target].nunique() != 2:
        raise ValueError(f"Expected binary target column {target!r}")
    before = len(frame)
    clean = frame.drop_duplicates().reset_index(drop=True)
    X, y = clean.drop(columns=target), clean[target].astype("int8")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    return {"X_train": X_train, "X_test": X_test, "y_train": y_train,
            "y_test": y_test, "manifest": {
                "source_rows": before, "duplicates_removed": before-len(clean),
                "rows_after_deduplication": len(clean), "columns": list(X.columns),
                "target": target, "seed": seed, "test_size": test_size,
                "train_rows": len(X_train), "test_rows": len(X_test),
                "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().items()},
                "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().items()}}}


def save_split(split, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for key in ("X_train", "X_test", "y_train", "y_test"):
        split[key].to_csv(directory / f"{key}.csv", index=False, header=key.startswith("X_"))
    (directory / "manifest.json").write_text(json.dumps(split["manifest"], indent=2), encoding="utf-8")


def scale_data(X_train, X_test):
    scaler = MinMaxScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), scaler


def pca_data(X_train_scaled, X_test_scaled, variance=0.95):
    pca = PCA(n_components=variance, svd_solver="full").fit(X_train_scaled)
    return pca.transform(X_train_scaled), pca.transform(X_test_scaled), pca


def tuning_split(X_train, y_train, seed=SEED):
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=seed)
    scaler = MinMaxScaler().fit(X_fit)
    return scaler.transform(X_fit), scaler.transform(X_val), y_fit, y_val, scaler


def prepare_pca_scenario(X_train, X_test, y_train, seed=SEED, variance=0.95):
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=seed)
    fit_indices, validation_indices = y_fit.index.to_numpy(), y_val.index.to_numpy()
    scaler = MinMaxScaler().fit(X_fit)
    pca = PCA(n_components=variance, svd_solver="full").fit(scaler.transform(X_fit))
    return {"train_features": pca.transform(scaler.transform(X_fit)),
            "validation_features": pca.transform(scaler.transform(X_val)),
            "test_features": pca.transform(scaler.transform(X_test)),
            "train_labels": y_fit, "validation_labels": y_val,
            "test_indices": np.arange(len(X_test)),
            "fit_indices": fit_indices, "validation_indices": validation_indices,
            "inner_scaler": scaler, "inner_pca": pca}


def prepare_fit_validation_test(X_train, X_test, y_train, seed=SEED):
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=seed)
    scaler = MinMaxScaler().fit(X_fit)
    return {"train_features": scaler.transform(X_fit),
            "validation_features": scaler.transform(X_val),
            "test_features": scaler.transform(X_test), "train_labels": y_fit,
            "validation_labels": y_val, "scaler": scaler}


def resample_training(X_train, y_train, method, seed=SEED):
    samplers = {"smote": SMOTE(random_state=seed),
                "rus": RandomUnderSampler(random_state=seed)}
    if method not in samplers:
        raise ValueError("method must be 'smote' or 'rus'")
    return samplers[method].fit_resample(X_train, y_train)


def build_cnn(feature_count, config):
    import tensorflow as tf
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(feature_count, 1)),
        tf.keras.layers.Conv1D(config["filters"], config["kernel_size"], activation="relu", padding="same"),
        tf.keras.layers.MaxPooling1D(pool_size=2, padding="same"),
        tf.keras.layers.Conv1D(config["filters"] * 2, 3, activation="relu", padding="same"),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")])


def tune_cnn(X_train, y_train, seed=SEED, epochs=12, X_val=None, y_val=None):
    import tensorflow as tf
    if X_val is None or y_val is None:
        X_train, X_val, y_train, y_val, _ = tuning_split(X_train, y_train, seed)
    results = []
    for config in CONFIGS:
        tf.keras.utils.set_random_seed(seed)
        model = build_cnn(X_train.shape[1], config)
        model.compile(optimizer=tf.keras.optimizers.Adam(config["learning_rate"]),
                      loss="binary_crossentropy", metrics=[tf.keras.metrics.AUC(name="auc")])
        model.fit(X_train[..., None], np.asarray(y_train), validation_data=(X_val[..., None], np.asarray(y_val)),
                  epochs=epochs, batch_size=2048, class_weight={0: 1, 1: 100},
                  callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=3,
                                                               restore_best_weights=True)], verbose=0)
        score = float(roc_auc_score(y_val, model.predict(X_val[..., None], verbose=0).ravel()))
        results.append((score, config))
    return max(results, key=lambda item: item[0])[1], [{"val_roc_auc": s, **c} for s, c in results]


def run_scenario(scenario, X_train, X_test, y_train, y_test, config, directory,
                 seed=SEED, epochs=20, pca_components=None):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    if scenario == "pca":
        prepared = prepare_pca_scenario(X_train, X_test, y_train, seed, pca_components or 0.95)
        X_fit, X_val = prepared["train_features"], prepared["validation_features"]
        y_fit, y_val = prepared["train_labels"], prepared["validation_labels"]
        X_test, pca = prepared["test_features"], prepared["inner_pca"]
        scaler = prepared["inner_scaler"]
    else:
        pca = None
        prepared = prepare_fit_validation_test(X_train, X_test, y_train, seed)
        X_fit, X_val, y_fit, y_val, scaler = (prepared[k] for k in
            ("train_features", "validation_features", "train_labels", "validation_labels", "scaler"))
    model = build_cnn(X_fit.shape[1], config)
    model.compile(optimizer=tf.keras.optimizers.Adam(config["learning_rate"]), loss="binary_crossentropy")
    start = time.perf_counter()
    history = model.fit(X_fit[..., None], np.asarray(y_fit, dtype="int8"), epochs=epochs, batch_size=2048,
              validation_data=(X_val[..., None], np.asarray(y_val)), class_weight={0: 1, 1: 100},
              callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                           restore_best_weights=True)], verbose=0)
    train_time = time.perf_counter() - start
    start = time.perf_counter()
    probabilities = model.predict(X_test[..., None], verbose=0).ravel()
    test_time = time.perf_counter() - start
    predictions = probabilities >= THRESHOLD
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    metrics = {"scenario": scenario, "accuracy": accuracy_score(y_test, predictions),
               "precision": precision_score(y_test, predictions, zero_division=0),
               "recall": recall_score(y_test, predictions, zero_division=0),
               "roc_auc": roc_auc_score(y_test, probabilities), "train_time_sec": train_time,
               "test_time_sec": test_time, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
               "feature_count": int(X_fit.shape[1]), "seed": seed, "threshold": THRESHOLD,
               **runtime_metadata(),
               "config": config, "epochs_max": epochs,
               "pca_explained_variance": float(pca.explained_variance_ratio_.sum()) if pca else None,
               "pca_components": int(pca.n_components_) if pca else None}
    metrics["input_shape"] = list(model.input_shape)
    metrics["output_shape"] = list(model.output_shape)
    metrics["fit_label_counts"] = {str(k): int(v) for k, v in pd.Series(y_fit).value_counts().items()}
    metrics["fit_loss"] = [float(x) for x in history.history["loss"]]
    metrics["val_loss"] = [float(x) for x in history.history["val_loss"]]
    metrics["epochs_trained"] = len(history.history["loss"])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.save(directory / f"{scenario}.keras")
    joblib.dump(scaler, directory / f"{scenario}_scaler.joblib")
    if pca is not None:
        joblib.dump(pca, directory / f"{scenario}_pca.joblib")
    (directory / f"{scenario}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"row_number": np.arange(len(y_test)), "Class": np.asarray(y_test),
                  "fraud_probability": probabilities,
                  "prediction_at_0_5": predictions.astype("int8")}).to_csv(
                      directory / f"{scenario}_test_predictions.csv", index=False)
    return metrics
