"""Stage 2: cleaning and merging."""
import json
import numpy as np
import pandas as pd
from config import *

def names(s, limit=None):
    return [x["name"] for x in json.loads(s)][:limit]

def main():
    m = pd.read_csv(RAW/"tmdb_5000_movies.csv")
    c = pd.read_csv(RAW/"tmdb_5000_credits.csv").drop(columns="title")
    d = m.merge(c, left_on="id", right_on="movie_id", validate="1:1")
    log = [("merged rows", len(d))]
    d["release_date"] = pd.to_datetime(d.release_date, errors="coerce")
    d = d[(d.status == "Released") & d.release_date.notna()].copy()
    log.append(("released with a date", len(d)))
    for col in ["budget", "revenue"]:
        log.append((f"{col}: zero or < {MIN_MONEY:,} set to missing", int((d[col] < MIN_MONEY).sum())))
        d[col] = d[col].where(d[col] >= MIN_MONEY).astype(float)
    d["runtime"] = d.runtime.where(d.runtime > 0)
    for col in ["genres", "production_companies"]:
        d[col] = d[col].map(names)
    d["countries"] = d.production_countries.map(names)
    d["n_languages"] = d.spoken_languages.map(lambda s: len(json.loads(s)))
    d["cast"] = d.cast.map(lambda s: [p["name"] for p in sorted(json.loads(s), key=lambda p: p["order"])][:5])
    d["directors"] = d.crew.map(lambda s: [p["name"] for p in json.loads(s) if p["job"] == "Director"])
    keep = ["id","title","release_date","budget","revenue","runtime","original_language","genres",
            "production_companies","countries","n_languages","cast","directors"]
    d = d[keep].sort_values(["release_date","id"]).reset_index(drop=True)
    log.append(("modelling rows (valid budget and revenue)", int((d.budget.notna() & d.revenue.notna()).sum())))
    PROC.mkdir(exist_ok=True)
    d.to_json(PROC/"movies_clean.json", orient="records", date_format="iso")
    pd.DataFrame(log, columns=["step","count"]).to_csv(RES/"stage2_cleaning_log.csv", index=False)
    print(pd.DataFrame(log, columns=["step","count"]).to_string(index=False))

def load():
    d = pd.read_json(PROC/"movies_clean.json", orient="records", convert_dates=["release_date"], dtype=False)
    d["release_date"] = pd.to_datetime(d.release_date).dt.tz_localize(None)
    for col in ["budget","revenue","runtime"]: d[col] = d[col].astype(float)
    return d

if __name__ == "__main__": main()
