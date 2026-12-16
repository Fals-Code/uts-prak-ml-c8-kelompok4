from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
M = ROOT / "artifacts/models"
R = ROOT / "results"
st.set_page_config(page_title="Deteksi Fraud",layout="wide")
st.caption("PRAKTIKUM MACHINE LEARNING  /  C8")
st.title("Deteksi fraud kartu kredit")
table = pd.read_csv(R/"comparison.csv").set_index("scenario")
options = {"smote":"S3 · SMOTE","pca_smote":"S5 · PCA + SMOTE","pca_rus":"S6 · PCA + RUS"}
def folder(k):
    return ROOT/"artifacts/ui" if k=="smote" else M

available = [k for k in options if (folder(k)/f"{k}.keras").exists() and (folder(k)/f"{k}_scaler.joblib").exists()]
if not available:
    st.warning("Model belum tersedia. Letakkan creditcard.csv di folder UAS, lalu jalankan python build_ui.py dari folder tersebut.")
    st.stop()
key = st.selectbox("Model CNN 1D",available,format_func=options.get)
row = table.loc[key]
if key=="smote" and (R/"ui_metrics.csv").exists():
    row = pd.read_csv(R/"ui_metrics.csv").iloc[0]
    st.info("Salinan SMOTE dilatih ulang untuk demo. Metrik berikut berasal dari salinan ini.")
elif "smote" not in available:
    st.info("Model asli S3 belum tersedia. Demo memakai model lokal yang dipilih.")
for c,label,k in zip(st.columns(4),["Akurasi","Presisi","Recall","ROC-AUC"],["accuracy","precision","recall","roc_auc"]):
    c.metric(label, f"{row[k]:.4f}" if k=="roc_auc" else f"{row[k]:.2%}")

@st.cache_resource
def load(name):
    from tensorflow.keras.models import load_model
    return (load_model(folder(name)/f"{name}.keras",compile=False), joblib.load(folder(name)/f"{name}_scaler.joblib"),
            joblib.load(folder(name)/f"{name}_pca.joblib") if name.startswith("pca_") else None)

st.subheader("Uji transaksi")
st.caption("Gunakan Time, V1 hingga V28, dan Amount. Kolom Class diabaikan saat prediksi.")
examples=pd.read_csv(R/"contoh.csv")
mode=st.radio("Sumber data",["Normal","Fraud","Unggah CSV"],horizontal=True)
if mode=="Unggah CSV":
    st.download_button("Unduh contoh CSV",examples.drop(columns="Class").to_csv(index=False),"contoh.csv")
    upload=st.file_uploader("CSV transaksi",type="csv")
    if upload is None:
        st.stop()
    try:
        data=pd.read_csv(upload)
    except (ValueError,UnicodeError):
        st.error("CSV tidak dapat dibaca. Periksa format berkas.")
        st.stop()
else:
    data=examples[examples.Class==int(mode=="Fraud")].reset_index(drop=True)
st.dataframe(data.head(5),hide_index=True)
if st.button("Prediksi",type="primary"):
    model,scaler,pca=load(key)
    try:
        features=data[list(scaler.feature_names_in_)].astype(float)
        if features.empty or not np.isfinite(features.values).all():
            raise ValueError
    except (KeyError,ValueError):
        st.error("Pastikan 30 fitur lengkap dan berisi angka yang valid.")
        st.stop()
    x=scaler.transform(features)
    if pca is not None:
        x=pca.transform(x)
    scores=np.concatenate([model(x[i:i+1024,...,None],training=False).numpy().ravel() for i in range(0,len(x),1024)])
    result=pd.DataFrame({"Baris":np.arange(1,len(scores)+1),"Skor":scores,"Prediksi":np.where(scores>=.5,"Fraud","Normal")})
    st.subheader(f"{sum(scores>=.5)} dari {len(scores)} transaksi ditandai sebagai fraud")
    if len(scores)==1:
        st.write(f"Prediksi **{result.iloc[0].Prediksi}** · Skor **{scores[0]:.6f}**")
    st.dataframe(result,hide_index=True)
    st.caption("Ambang 0,5. Skor model belum dikalibrasi. Peringatan perlu diperiksa kembali.")
    st.download_button("Unduh hasil",result.to_csv(index=False),"prediksi.csv")
with st.expander("Perbandingan enam skenario awal"):
    st.dataframe(table.iloc[:,:10])
    st.image(str(R/"comparison.png"))
