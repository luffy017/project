"""Stage 1: read-only audit of the raw TMDB 5000 files. Nothing is modified."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
m = pd.read_csv(ROOT / "data/raw/tmdb_5000_movies.csv")
c = pd.read_csv(ROOT / "data/raw/tmdb_5000_credits.csv")
m["release_date_p"] = pd.to_datetime(m["release_date"], errors="coerce")
m["year"] = m["release_date_p"].dt.year

def head(t): print(f"\n=== {t} ===")

head("SHAPES"); print("movies", m.shape[0], m.shape[1] - 2, "| credits", c.shape)
head("KEYS / DUPLICATES")
print("dup movie ids:", m.id.duplicated().sum(), "| dup credit ids:", c.movie_id.duplicated().sum())
print("ids matched:", len(set(m.id) & set(c.movie_id)))
j = m.merge(c, left_on="id", right_on="movie_id", suffixes=("", "_cr"), validate="1:1")
print("title mismatches after id join:", (j.title != j.title_cr).sum())
print("dup titles (different ids):", m.title.duplicated().sum())
print("dup title+release_date:", m.duplicated(["title", "release_date"]).sum())

head("MISSING (NaN)"); na = m.isna().sum()[lambda s: s > 0]; print(na.drop("year", errors="ignore").to_string())
head("HIDDEN MISSING: zeros")
for col in ["budget", "revenue", "runtime", "vote_count"]:
    z = (m[col] == 0).sum(); print(f"{col:11s} {z:5d}  ({z/len(m):.1%})")

head("JSON COLUMNS: parse check and empty lists")
def parse(s): return s.map(json.loads)
for df, cols in [(m, ["genres","keywords","production_companies","production_countries","spoken_languages"]), (c, ["cast","crew"])]:
    for col in cols:
        x = parse(df[col]); n = x.map(len)
        print(f"{col:21s} empty={int((n==0).sum()):4d}  median_len={n.median():.0f}  max={n.max()}")
crew = parse(c.crew)
nd = crew.map(lambda l: sum(p["job"] == "Director" for p in l))
print("no director:", int((nd == 0).sum()), "| multiple directors:", int((nd > 1).sum()))

head("STATUS"); print(m.status.value_counts().to_string())
head("DATES"); print(m.release_date_p.min().date(), "->", m.release_date_p.max().date())
print("movies per 5-year block:"); print((m.year // 5 * 5).value_counts().sort_index().astype(int).to_string())

head("FINANCIAL COVERAGE")
both = m[(m.budget > 0) & (m.revenue > 0)]
print("budget>0:", (m.budget > 0).sum(), "| revenue>0:", (m.revenue > 0).sum(), "| both>0:", len(both))
for t in [1_000, 10_000, 100_000]:
    print(f"both>0 but budget or revenue < {t:>7,}: {((both.budget < t) | (both.revenue < t)).sum()}")
print("\nexamples of implausible values:")
print(both[(both.budget < 1000) | (both.revenue < 1000)][["title","year","budget","revenue"]].head(12).to_string(index=False))
print("\nusable share (both>0) by decade:")
print(m.assign(ok=(m.budget > 0) & (m.revenue > 0)).groupby((m.year // 10 * 10))["ok"].agg(["size","mean"]).round(2).to_string())

head("DISTRIBUTIONS (rows with both>0)")
print(both[["budget","revenue","runtime"]].describe().round(0).to_string())
print("skew budget %.2f revenue %.2f" % (both.budget.skew(), both.revenue.skew()))

head("CANDIDATE SUCCESS DEFINITIONS (rows with both>0; decided in Stage 2/3)")
for k in [1.0, 2.0, 2.5]:
    print(f"revenue > {k} x budget: {(both.revenue > k*both.budget).mean():.1%} positive")

head("LEAKAGE PROBES")
kw = parse(m.keywords).map(lambda l: {k["name"] for k in l})
st = kw.map(lambda s: bool(s & {"aftercreditsstinger", "duringcreditsstinger"}))
print("movies tagged with a credits-stinger keyword:", int(st.sum()))
r = m.revenue > 0
print("median revenue, tagged vs untagged: %.0f vs %.0f" % (m.revenue[r & st].median(), m.revenue[r & ~st].median()))
for col in ["popularity", "vote_count", "vote_average"]:
    print(f"Spearman({col}, revenue) = {both[col].corr(both.revenue, method='spearman'):.2f}")
hp = m.homepage.notna()
print("homepage present, by decade:"); print(hp.groupby(m.year // 10 * 10).mean().round(2).to_string())
print("\nnon-released rows with revenue>0:", int(((m.status != "Released") & r).sum()))
