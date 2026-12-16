"""Rebuild only the UI copy. Never replace Jamal's metrics or original binaries."""
import run_jamal as j
import pandas as pd

if __name__ == "__main__":
    j.DATA = j.ROOT / "creditcard.csv"
    j.MODELS = j.ROOT / "artifacts/ui"
    split,config=j.load()
    row=j.run_resampled("smote",split,config)
    pd.DataFrame([row]).to_csv(j.RESULTS/"ui_metrics.csv",index=False)
    print(str(row)[:400])
