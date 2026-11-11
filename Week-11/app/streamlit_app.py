"""UI Streamlit: prediksi harga GLD ETF (next recorded observation).

Jalankan dari folder Week-11:
    python -m src.compare_models          # opsional, otomatis dibuat jika belum ada
    streamlit run app/streamlit_app.py

Aplikasi hanya MEMUAT model tersimpan (tidak ada training) dan secara default memakai
model yang dipilih oleh src/compare_models.py berdasarkan mean CV RMSE.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gold_data_pipeline import FEATURES, WEEK_DIR, replay_gold_manifest  # noqa: E402
from src.ui_logic import (  # noqa: E402
    build_features_from_history, format_metric_table, load_selection, model_path,
    range_warnings, to_frame, validate_features,
)

RESULTS = WEEK_DIR / "results" / "gold"
FIGURES = WEEK_DIR / "figures" / "gold"
DISPLAY = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}

st.set_page_config(page_title="Prediksi Harga GLD ETF", page_icon="📈", layout="wide")


@st.cache_resource(show_spinner="Memuat model tersimpan...")
def get_model(key: str):
    p = model_path(key)
    if not p.exists():
        st.error(f"File model tidak ditemukan: {p}")
        st.stop()
    try:
        return joblib.load(p)
    except Exception as exc:
        st.error(f"Gagal memuat pipeline {DISPLAY.get(key, key)}: {exc}")
        st.stop()


@st.cache_resource(show_spinner="Memuat data dan split...")
def get_split():
    return replay_gold_manifest()


def get_decision() -> dict:
    """Muat keputusan seleksi model; otomatis hitung jika file belum ada."""
    try:
        return load_selection()
    except (FileNotFoundError, ValueError):
        from src.compare_models import build_comparison, write_outputs
        result = build_comparison()
        write_outputs(result)
        return load_selection()


@st.cache_data
def get_csv(name: str) -> pd.DataFrame:
    path = RESULTS / name
    if not path.exists():
        from src.compare_models import build_comparison, write_outputs
        result = build_comparison()
        write_outputs(result)
    return pd.read_csv(path)


@st.cache_data
def get_importance(key: str) -> pd.Series:
    path = RESULTS / f"{key}_metadata.json"
    if not path.exists():
        st.error(f"Metadata {key} tidak ditemukan di {path}")
        st.stop()
    meta = json.loads(path.read_text(encoding="utf-8"))
    return pd.Series(meta["feature_importance_normalized_gain"]).sort_values()


def show_result(pred: float, close_t: float, actual: float | None, key: str) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Prediksi {DISPLAY[key]}", f"{pred:,.4f}")
    c2.metric("Persistence: Close(t)", f"{close_t:,.4f}",
              delta=f"{pred - close_t:+.4f} vs prediksi model", delta_color="off")
    if actual is not None:
        c3.metric("Nilai aktual t+1", f"{actual:,.4f}")
        e1, e2 = abs(actual - pred), abs(actual - close_t)
        st.write(f"Galat absolut model: **{e1:.4f}**, galat absolut persistence: **{e2:.4f}**.")
    else:
        c3.metric("Nilai aktual t+1", "tidak tersedia")
    st.caption("Satuan: harga GLD ETF adjusted close dalam satuan harga dataset "
               "(bukan harga emas per gram dan bukan rupiah).")


def tab_predict(key: str) -> None:
    model = get_model(key)
    split = get_split()
    samples, timeline = split.samples, split.samples.timeline
    mode = st.radio("Sumber input", ["Pilih tanggal dari data historis", "Input manual"],
                    horizontal=True)

    if mode.startswith("Pilih"):
        subset = st.radio("Subset data", ["Testing (data terbaru, belum dilihat model)",
                                          "Training (model sudah melihat data ini)"],
                          horizontal=True)
        idx_list = split.test_indices if subset.startswith("Testing") else split.train_indices
        labels = {i: timeline.loc[i, "source_date"].strftime("%Y-%m-%d") for i in idx_list}
        chosen = st.selectbox("Tanggal observasi t", idx_list, index=len(idx_list) - 1,
                              format_func=lambda i: labels[i])
        row = samples.X.loc[[chosen]]
        if subset.startswith("Training"):
            st.warning("Baris training sudah dipakai untuk melatih model, sehingga hasil "
                       "ini bukan ukuran kinerja yang jujur.")
        st.write(f"Prediksi untuk observasi berikutnya, tanggal target "
                 f"**{timeline.loc[chosen, 'target_date'].strftime('%Y-%m-%d')}**.")
        st.dataframe(row.round(6).T.rename(columns={chosen: "nilai"}))
        pred = float(model.predict(row[list(FEATURES)])[0])
        show_result(pred, float(row["Close"].iloc[0]), float(samples.y.loc[chosen]), key)
        return

    # Input manual dari riwayat harga; fitur turunan dihitung otomatis.
    last = samples.X.iloc[-1]
    st.write("Masukkan data observasi **t** dan lima Close sebelumnya. "
             "Fitur lag, rata-rata, standar deviasi, dan return dihitung otomatis.")
    c1, c2, c3, c4, c5 = st.columns(5)
    open_ = c1.number_input("Open(t)", value=float(last["Open"]), format="%.4f")
    high = c2.number_input("High(t)", value=float(last["High"]), format="%.4f")
    low = c3.number_input("Low(t)", value=float(last["Low"]), format="%.4f")
    close = c4.number_input("Close(t)", value=float(last["Close"]), format="%.4f")
    volume = c5.number_input("Volume(t)", value=float(last["Volume"]), min_value=0.0,
                             format="%.0f")
    st.write("Close sebelumnya (dari terlama ke terbaru):")
    last_row = int(samples.X.index[-1])
    frame = samples.dataset.frame
    loc_idx = frame.index.get_loc(last_row)
    defaults = [float(v) for v in frame["Close"].iloc[loc_idx - 5:loc_idx]]
    cols = st.columns(5)
    names = ["Close(t-5)", "Close(t-4)", "Close(t-3)", "Close(t-2)", "Close(t-1)"]
    prev = [col.number_input(n, value=d, format="%.4f", key=f"prev_{n}")
            for col, n, d in zip(cols, names, defaults)]

    if st.button("Prediksi harga berikutnya", type="primary"):
        values = build_features_from_history(open_, high, low, close, volume, prev)
        errors = validate_features(values)
        if errors:
            for e in errors:
                st.error(e)
            return
        train_close = samples.X.loc[split.train_indices, "Close"]
        for w in range_warnings(values, float(train_close.min()), float(train_close.max())):
            st.warning(w)
        pred = float(model.predict(to_frame(values))[0])
        show_result(pred, close, None, key)
        with st.expander("Lihat 11 fitur yang dihitung"):
            st.dataframe(pd.DataFrame([values]).round(6).T.rename(columns={0: "nilai"}))


def tab_evaluation(key: str, decision: dict) -> None:
    st.subheader("Tabel evaluasi (MAE, MAPE, MSE, RMSE, R²)")
    st.dataframe(format_metric_table(get_csv("model_comparison.csv")), hide_index=True)
    st.caption("MAPE dalam persen. MAE/RMSE dalam satuan harga dataset, MSE dalam satuan "
               "kuadrat, R² tanpa satuan. CV rata-rata adalah rata-rata tanpa bobot dari lima fold.")
    pct = decision["test_rmse_vs_persistence_percent"]
    selected_name = DISPLAY[decision["selected_model"]]
    st.write(f"**Model terpilih: {selected_name}** ({decision['selection_basis']}) "
             f"Mean CV RMSE XGBoost {decision['cv_mean_rmse']['xgboost']:.4f} vs "
             f"LightGBM {decision['cv_mean_rmse']['lightgbm']:.4f}.")
    st.info(f"Pada test set, RMSE XGBoost {pct['xgboost']:+.2f}% dan LightGBM "
            f"{pct['lightgbm']:+.2f}% dibandingkan persistence. Tidak ada model yang "
            "mengungguli persistence; R² yang tinggi tidak membuktikan keunggulan forecasting.")
    st.subheader("RMSE CV per fold")
    folds = get_csv("cv_fold_rmse_comparison.csv")
    st.dataframe(folds.pivot(index="fold", columns="model", values="RMSE").round(4))


def tab_visual(key: str) -> None:
    pred = get_csv(f"{key}_test_predictions.csv")
    pred["target_date"] = pd.to_datetime(pred["target_date"])
    chart = pred.set_index("target_date")[
        ["actual", f"{key}_prediction", "persistence_prediction"]].rename(columns={
            "actual": "Aktual", f"{key}_prediction": DISPLAY[key],
            "persistence_prediction": "Persistence"})
    st.subheader("Aktual vs prediksi (test set)")
    st.line_chart(chart)
    st.subheader("Residual test (aktual - prediksi)")
    st.line_chart(pred.set_index("target_date")[[f"{key}_residual"]].rename(
        columns={f"{key}_residual": f"Residual {DISPLAY[key]}"}))
    st.subheader("Feature importance (normalized gain)")
    st.bar_chart(get_importance(key))
    st.caption("Importance menjelaskan kontribusi prediktif, bukan hubungan sebab-akibat.")
    has_metrics_plot = (FIGURES / "comparison_test_metrics.png").exists()
    has_ts_plot = (FIGURES / "comparison_test_timeseries.png").exists()
    if has_metrics_plot or has_ts_plot:
        st.subheader("Perbandingan model")
        if has_metrics_plot:
            st.image(str(FIGURES / "comparison_test_metrics.png"))
        if has_ts_plot:
            st.image(str(FIGURES / "comparison_test_timeseries.png"))


def tab_about() -> None:
    st.markdown(
        """
**Target.** Pada akhir observasi t, model memprediksi GLD ETF *adjusted close* pada
*next recorded observation* (t+1). Next recorded observation belum tentu sesi bursa berikutnya.

**Data.** Gold Price Prediction Dataset (Kaggle, sid321axn), 15 Desember 2011 sampai
31 Desember 2018. Hanya 11 fitur historis GLD; tanpa fitur aset eksternal.

**Validasi.** Split kronologis tanpa shuffle (1367 training, 1 purge, 342 testing) dan
`TimeSeriesSplit(n_splits=5, gap=1)` hanya pada training.

**Keterbatasan.**
- Data berakhir pada 2018; aplikasi ini tidak menggambarkan kinerja pasar terkini.
- Model tidak mengungguli baseline persistence pada test set.
- Variasi CV antar periode besar (fold 1 jauh lebih buruk dari fold 5).
- Lisensi, satuan/currency, dan asal penyesuaian harga dataset belum terverifikasi penuh.
- Ini alat praktikum, **bukan saran investasi**.
        """
    )


def main() -> None:
    st.title("Prediksi Harga GLD ETF (next recorded observation)")
    st.caption("Praktikum Machine Learning C8, Kelompok 1: XGBoost dan LightGBM")
    try:
        decision = get_decision()
    except Exception as exc:
        st.error(f"Gagal memuat konfigurasi seleksi model: {exc}")
        st.stop()

    selected_key = decision["selected_model"]
    st.sidebar.header("Pilihan Model")
    key = st.sidebar.selectbox(
        "Model aktif:",
        options=["xgboost", "lightgbm"],
        index=0 if selected_key == "xgboost" else 1,
        format_func=lambda k: f"{DISPLAY[k]} (Model Terpilih)" if k == selected_key else DISPLAY[k],
    )
    st.sidebar.info(f"Model rekomendasi CV: **{DISPLAY[selected_key]}** ({decision['selection_reason']})")
    st.sidebar.write("Dipilih dari mean CV RMSE terendah (training saja).")
    st.sidebar.write(f"Mean CV RMSE ({DISPLAY[key]}): {decision['cv_mean_rmse'][key]:.4f}")
    st.sidebar.write(f"Test RMSE ({DISPLAY[key]}): {decision['test_rmse'][key]:.4f}")
    st.sidebar.write(f"Persistence test RMSE: {decision['persistence_test_rmse']:.4f}")

    t1, t2, t3, t4 = st.tabs(["Prediksi", "Evaluasi", "Visualisasi", "Tentang & keterbatasan"])
    with t1:
        tab_predict(key)
    with t2:
        tab_evaluation(key, decision)
    with t3:
        tab_visual(key)
    with t4:
        tab_about()


if __name__ == "__main__":
    main()
