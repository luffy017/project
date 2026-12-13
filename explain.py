"""Stage 7: SHAP on the unseen test period."""
import json
import numpy as np, pandas as pd, shap, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from config import *

def main():
    meta = json.loads((MODELS/"meta.json").read_text())
    t = pd.read_csv(PROC/"model_table.csv"); t = t[t.part=="test"]; X = t[meta["features"]]
    for name, Model in [("classifier",CatBoostClassifier), ("regressor",CatBoostRegressor)]:
        m = Model(); m.load_model(MODELS/f"{name}.cbm")
        ex = shap.TreeExplainer(m)
        sv = ex.shap_values(Pool(X, cat_features=meta["categorical"]))
        imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
        imp.to_csv(RES/f"shap_importance_{name}.csv", header=["mean_abs_shap"])
        print(name, "\n", imp.head(12).round(3).to_string())
        shown = X.copy()
        for c in meta["categorical"]: shown[c] = shown[c].astype("category").cat.codes
        shap.summary_plot(sv, shown, max_display=15, show=False); plt.title(f"SHAP: {name} (test)"); plt.tight_layout()
        plt.savefig(FIGS/f"09_shap_{name}.png", dpi=150); plt.close()
        top = [f for f in imp.index if f not in meta["categorical"]][:4]
        fig, ax = plt.subplots(2,2,figsize=(10,7))
        for a, f in zip(ax.ravel(), top):
            j = list(X.columns).index(f); a.scatter(X[f], sv[:,j], s=8, alpha=.5); a.set(xlabel=f, ylabel="SHAP value")
            if f=="budget": a.set_xscale("log")
            r = pd.Series(X[f].to_numpy()).corr(pd.Series(sv[:,j]), method="spearman"); print(f"  direction {f}: spearman(value, shap)={r:.2f}")
        plt.tight_layout(); plt.savefig(FIGS/f"10_shap_dependence_{name}.png", dpi=150); plt.close()

if __name__ == "__main__": main()
