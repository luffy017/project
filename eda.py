"""Stage 3: EDA. Charts that describe outcomes use the TRAINING period only."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from config import *
from data import load
from features import split

def save(name, title):
    plt.title(title); plt.tight_layout(); plt.savefig(FIGS/f"{name}.png", dpi=150); plt.close()

def main():
    sns.set_theme(style="whitegrid")
    d = load()
    u = d[d.budget.notna() & d.revenue.notna()].reset_index(drop=True)
    u["success"] = (u.revenue > SUCCESS_MULTIPLE*u.budget).astype(int)
    u["part"] = split(u.release_date)
    t = u[u.part == "train"].copy()
    d.groupby(d.release_date.dt.year).size().plot(figsize=(9,4)); plt.ylabel("films"); save("01_films_per_year","Films per release year (all rows)")
    fig, ax = plt.subplots(1,2,figsize=(10,4))
    for a, col in zip(ax, ["budget","revenue"]):
        sns.histplot(t[col], log_scale=True, ax=a); a.set_title(col)
    save("02_money_distributions","revenue (log scale)")
    plt.figure(figsize=(7,5)); sns.scatterplot(data=t, x="budget", y="revenue", hue="success", s=12, alpha=.6)
    x = np.array([t.budget.min(), t.budget.max()]); plt.plot(x, 2*x, "k--", lw=1); plt.xscale("log"); plt.yscale("log")
    save("03_budget_vs_revenue","Budget vs revenue (dashed: 2x budget)")
    g = t.explode("genres").groupby("genres").success.agg(["mean","size"]).query("size>=30").sort_values("mean")
    plt.figure(figsize=(8,6)); plt.barh([f"{i} (n={n})" for i,n in zip(g.index,g["size"])], g["mean"]); plt.axvline(t.success.mean(), color="k", ls="--"); save("04_success_by_genre","Success rate by genre")
    mm = t.groupby(t.release_date.dt.month).success.mean(); plt.figure(figsize=(8,4)); plt.bar(mm.index, mm); plt.xticks(range(1,13)); plt.xlabel("month"); save("05_success_by_month","Success rate by release month")
    q = pd.qcut(t.budget, 5, labels=["lowest","low","middle","high","highest"]); r = t.groupby(q, observed=True).success.mean()
    plt.figure(figsize=(7,4)); plt.bar(r.index.astype(str), r); save("06_success_by_budget","Success rate by budget quintile")
    num = t.assign(month=t.release_date.dt.month, year=t.release_date.dt.year)[["budget","revenue","runtime","n_languages","month","year","success"]]
    plt.figure(figsize=(7,6)); sns.heatmap(num.corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm", center=0); save("07_correlation","Spearman correlation")
    s = u.groupby("part").agg(films=("success","size"), start=("release_date","min"), end=("release_date","max"), success_rate=("success","mean"), median_budget=("budget","median"), median_revenue=("revenue","median")).sort_values("start")
    s.to_csv(RES/"stage3_split_summary.csv"); print(s.to_string())
    print("\ngenre success (train):\n", g.round(3).to_string()); print("\nmonth:\n", mm.round(3).to_string()); print("\nbudget quintile:\n", r.round(3).to_string())
    print("\ncorr:\n", num.corr(method="spearman")[["revenue","success"]].round(2).to_string())

if __name__ == "__main__": main()
