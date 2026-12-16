from pathlib import Path
import ast
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, ConfusionMatrixDisplay, roc_auc_score, confusion_matrix

root = Path(__file__).resolve().parent
out = root / "results"
models = root / "artifacts/models"
df = pd.concat([pd.read_csv(out / f"{owner}_metrics.csv") for owner in ("falah","jamal","azzam")], ignore_index=True)
assert df.scenario.tolist() == ["baseline","pca","smote","rus","pca_smote","pca_rus"]
assert (df.tn + df.fp == 56651).all() and (df.tp + df.fn == 95).all()
assert (df.threshold == .5).all() and (df.seed == 42).all()
df["f1"] = 2*df.tp/(2*df.tp+df.fp+df.fn)
df.iloc[:, :14].assign(f1=df.f1).to_csv(out/"comparison.csv",index=False)
print(df.iloc[:, :11].assign(f1=df.f1).to_string(index=False))
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
names = ["Baseline","PCA","SMOTE","RUS","PCA + SMOTE","PCA + RUS"]
def save(fig,name):
    fig.tight_layout()
    fig.savefig(out / (name+".png"),dpi=180,bbox_inches="tight")
    plt.close(fig)

fig,axes=plt.subplots(2,3,figsize=(12,6))
for i,r in df.iterrows():
    cm=np.array([[r.tn,r.fp],[r.fn,r.tp]])
    ax=axes.flat[i]
    ConfusionMatrixDisplay(cm,display_labels=["Normal","Fraud"]).plot(ax=ax,colorbar=False,cmap="Blues",values_format="d")
    ax.set(title=f"S{i+1}  {names[i]}",xlabel="Prediksi",ylabel="Aktual")
    if i<4:
        continue
    p=pd.read_csv(models/f"{r.scenario}_test_predictions.csv")
    assert np.array_equal(cm,confusion_matrix(p.Class,p.fraud_probability>=.5))
    assert np.isclose(r.roc_auc,roc_auc_score(p.Class,p.fraud_probability))
    f,a=plt.subplots(1,3,figsize=(13,3.6))
    for k,label in [("fit_loss","Latih"),("val_loss","Validasi")]:
        a[0].plot(range(1,r.epochs_trained+1),ast.literal_eval(r[k]),marker=".",label=label)
    a[0].set(xlabel="Epoch",ylabel="Binary cross-entropy",title="Riwayat pelatihan")
    a[0].legend()
    ConfusionMatrixDisplay(cm,display_labels=["Normal","Fraud"]).plot(ax=a[1],colorbar=False,cmap="Blues",values_format="d")
    a[1].set(title="Matriks konfusi",xlabel="Prediksi",ylabel="Aktual")
    RocCurveDisplay.from_predictions(p.Class,p.fraud_probability,ax=a[2],name=names[i])
    a[2].plot([0,1],[0,1],"--",color="grey")
    a[2].set_title("Kurva ROC")
    f.suptitle(f"Skenario {i+1}   |   {names[i]}",fontweight="bold")
    save(f,r.scenario)
save(fig,"confusion")
fig,axes=plt.subplots(2,3,figsize=(14,6))
for ax,key,title in zip(axes.flat,["accuracy","precision","recall","roc_auc","train_time_sec","test_time_sec"],["Akurasi","Presisi","Recall","ROC-AUC","Pelatihan (detik)","Pengujian (detik)"]):
    bars=ax.barh(names,df[key],color=["#667c93"]*4+["#007c76","#bd5427"])
    ax.bar_label(bars,fmt="%.4f" if "sec" not in key else "%.2f",padding=3)
    ax.set_xlim(0,df[key].max()*1.35)
    ax.invert_yaxis()
    ax.set_title(title,fontweight="bold")
save(fig,"comparison")
