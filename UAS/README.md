# UAS: Credit-card fraud classification with 1D CNN

Falah's shared pipeline and Scenarios 1–2. Scenario 1 uses 30 inputs; Scenario 2 applies an additional PCA retaining at least 95% training variance. The source `V1`–`V28` columns are already PCA-derived; this second stage is separate.

## Setup and execution

Use Python 3.12, install `UAS/requirements.txt` into `.venv-uas`, then run `.venv-uas\Scripts\python.exe UAS/run_falah.py`. Keep the original dataset at `UAS/data/raw/creditcard.csv`. This path and all generated `UAS/artifacts/` outputs are git-ignored. Full execution uses the full dataset and a bounded 2-configuration validation-only tuning search; CPU runtime may be substantial.

The pipeline removes exact duplicate rows before splitting, then makes one stratified 80/20 split with seed 42. For tuning and scenario early stopping, an internal training-only split has its own scaler fit only on its fit subset. The final scaler and PCA are fit on the full training set only. The test split is never used for tuning. Threshold is fixed at 0.5. `UAS/artifacts/metrics.csv`, `confusion_matrices.csv`, and per-scenario JSON hold metrics, timing, confusion matrix, configuration, seed, and actual runtime versions. `.keras` models and fitted transforms remain local.

## Shared teammate interface

`UAS/pipeline.py`: `split_data(frame)`, `save_split(split, directory)`, `scale_data(X_train, X_test)`, `pca_data(X_train_scaled, X_test_scaled, variance=0.95)`, `resample_training(X_train, y_train, method)` (`smote` or `rus`), `build_cnn(feature_count, config)`, and `run_scenario(...)`. Resampling helpers accept only the training arrays; never sample the test set. For Scenarios 5–6 use scale → PCA → resample training only → CNN. `UAS/artifacts/split/manifest.json` records the canonical split.

Run the focused checks with `python -m pytest UAS/tests -q`. `UAS/docs/report-drafts/falah.md` has measured Scenario 1–2 results; Scenarios 3–6 and final cross-scenario selection remain pending.
