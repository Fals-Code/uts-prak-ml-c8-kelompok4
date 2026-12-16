from streamlit.testing.v1 import AppTest
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import ImageFormatter
root=Path(__file__).resolve().parent
out=root/"results"
lines=(root/"run_azzam.py").read_text(encoding="utf-8-sig").splitlines()
a=AppTest.from_file(str(root/"app.py"),default_timeout=150).run()
assert not a.exception and a.selectbox[0].value=="smote"
for mode in ["ui","Normal","Fraud"]:
    if mode!="ui":
        a.radio[0].set_value(mode).run()
        a.button[0].click().run()
        assert not a.exception
        data=a.dataframe[1].value.iloc[0]
        print(data,flush=True)
        assert data.Prediksi==mode
    fig=plt.figure(figsize=(11,4.4),facecolor="#f4f7fa")
    def label(x,y,t,size=12,c="#152e46",weight="normal"):
        fig.text(x,y,t,fontsize=size,color=c,weight=weight)
    label(.05,.9,"STREAMLIT   /   HASIL PENGUJIAN APLIKASI     •     S3   SMOTE",10,"#006e72","bold")
    label(.05,.77,a.title[0].value,23,weight="bold")
    for i,m in enumerate(a.metric):
        label(.05+.23*i,.63,m.label)
        label(.05+.23*i,.52,m.value,19,weight="bold")
    label(.05,.39,"Model dilatih ulang untuk demonstrasi. Ambang klasifikasi 0,5.",11)
    if mode=="ui":
        label(.05,.23,a.subheader[0].value,16,weight="bold")
        label(.05,.11,"Sumber data     /     "+"     •     ".join(a.radio[0].options))
    else:
        label(.05,.23,f"Sampel aktual    {mode}        /        Skor    {data.Skor:.6f}",14)
        label(.05,.10,f"Prediksi    {data.Prediksi}",19,"#00786d" if mode=="Normal" else "#ab4816","bold")
    fig.savefig(out/f"test_{mode.lower()}.png",dpi=170)
    plt.close(fig)
for k,start,end in [("latih",48,65),("evaluasi",66,76)]:
    (out/f"kode_{k}.png").write_bytes(highlight("\n".join(lines[start-1:end]),PythonLexer(),ImageFormatter(font_name="Consolas",font_size=22,line_number_start=start,style="monokai")))
