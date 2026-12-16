# UAS: Credit-card fraud classification with 1D CNN

Falah's shared pipeline and Scenarios 1–2. Scenario 1 uses 30 inputs; Scenario 2 applies an additional PCA retaining at least 95% training variance. The source `V1`–`V28` columns are already PCA-derived; this second stage is separate.

## Setup and execution

Use Python 3.12, install `UAS/requirements.txt` into `.venv-uas`, place the original dataset at `UAS/data/raw/creditcard.csv`, then run `.venv-uas\Scripts\python.exe UAS/run_falah.py`. One run creates the common split, tunes using training-only validation, trains and evaluates both Baseline and PCA on the same test split, and writes both scenario records to `UAS/artifacts/metrics.csv` and `confusion_matrices.csv`. Model files, transforms, tuning details, split and per-row predictions are also written under ignored `UAS/artifacts/`; current outputs are overwritten, but unrelated files such as `previous_*` are left untouched. Full execution uses the full dataset and a bounded 2-configuration tuning search; CPU runtime may be substantial.

The pipeline removes exact duplicate rows before splitting, then makes one stratified 80/20 split with seed 42. For tuning and scenario early stopping, an internal training-only split is used; the scenario scaler (and PCA for Scenario 2) is fitted only on that internal fit subset and applied to validation and test rows. The test split is never used for tuning. Baseline and PCA use no resampling or class weights; threshold is fixed at 0.5. `UAS/artifacts/metrics.csv`, `confusion_matrices.csv`, and per-scenario JSON hold metrics, timing, confusion matrix, configuration, seed, and actual runtime versions. `.keras` models and fitted transforms remain local.

## Shared teammate interface

`UAS/pipeline.py`: `split_data(frame)`, `save_split(split, directory)`, `scale_data(X_train, X_test)`, `pca_data(X_train_scaled, X_test_scaled, variance=0.95)`, `resample_training(X_train, y_train, method)` (`smote` or `rus`), `build_cnn(feature_count, config)`, and `run_scenario(...)`. Resampling helpers accept only the training arrays; never sample the test set. For Scenarios 5–6 use scale → PCA → resample training only → CNN. `UAS/artifacts/split/manifest.json` records the canonical split.

Run the focused checks with `python -m pytest UAS/tests -q`. `UAS/results/falah_metrics.csv` contains the shareable final metrics produced by the same runner. Scenarios 3-6 and final cross-scenario selection remain the responsibility of the other group members.
## Skenario 5 dan 6 serta aplikasi

Model dan dataset tidak disertakan di Git. Untuk clone baru, letakkan creditcard.csv di folder UAS dan jalankan `python build_ui.py` dari folder tersebut untuk membuat model demo S3. Jika model sudah tersedia, langsung jalankan `python -m streamlit run app.py`. Aplikasi memakai artefak tersimpan dan tidak membutuhkan dataset penuh. Pilih Normal atau Fraud lalu Prediksi. Unggahan CSV memerlukan Time, V1 sampai V28 dan Amount. Kolom Class tidak masuk ke model.

Lingkungan lokal Python 3.14 tercatat di requirements-azzam.txt. requirements.txt lama ditujukan untuk lingkungan Falah. Gunakan lingkungan terpisah bila perlu. Untuk eksperimen letakkan creditcard.csv di folder ini. Skrip asli Falah dan Jamal menggunakan data/raw/creditcard.csv.

- `python run_azzam.py` membuat ulang split dari CSV lalu melatih S5 dan S6. Hasil lokal kedua skenario akan diganti.
- `python compare.py` memvalidasi matriks dan AUC S5–6 lalu menggabungkan tiga CSV asli. S3 dipilih berdasarkan recall dan ROC-AUC. S2 paling tinggi untuk F1.
- `python build_ui.py` opsional, melatih ulang S3 khusus demo ke artifacts/ui dan results/ui_metrics.csv. Lewati jika model S3 sudah tersedia.
- `python check_ui.py` menguji satu contoh normal dan satu contoh fraud di results/contoh.csv dan membuat gambar ringkasan dari Streamlit AppTest. Gambar test_* bukan tangkapan layar browser.
- `python -m pytest -q` menjalankan uji pipeline dari folder bernama UAS.
- ZIP kode belum berisi PDF laporan, dataset penuh, artefak asli S1–4 maupun tabel tuning asli.
