"""Stage 4: pre-release features. The SAME function serves training and the app."""
from bisect import bisect_right
import numpy as np
import pandas as pd
from config import *

GENRES = ["Action","Adventure","Animation","Comedy","Crime","Documentary","Drama","Family","Fantasy",
          "History","Horror","Music","Mystery","Romance","Science Fiction","Thriller","War","Western"]
GROUPS = {"director": "directors", "cast": "cast", "company": "production_companies"}
CATEGORICAL = ["original_language", "main_director", "lead_actor"]

class History:
    """Outcomes of past films, queryable only up to (release date - LAG_DAYS)."""
    def __init__(self, d):
        d = d.sort_values(["release_date","id"])
        self.index = {g: {} for g in GROUPS}
        for r in d[d.revenue.notna()].itertuples():
            ok = float(r.revenue > SUCCESS_MULTIPLE*r.budget) if r.budget == r.budget else np.nan
            for g, col in GROUPS.items():
                for name in set(getattr(r, col)):
                    dates, vals = self.index[g].setdefault(name, ([], []))
                    dates.append(r.release_date); vals.append((np.log(r.revenue), ok))
        b = d[d.budget.notna()]
        self.bdates, self.budgets = list(b.release_date), b.budget.to_numpy()

    def stats(self, group, people, cutoff):
        counts, revs, oks = [], [], []
        for name in people:
            dates, vals = self.index[group].get(name, ([], []))
            past = vals[:bisect_right(dates, cutoff)]
            counts.append(len(past))
            if past:
                revs.append(np.mean([v[0] for v in past]))
                o = [v[1] for v in past if v[1] == v[1]]
                if o: oks.append(np.mean(o))
        return {f"{group}_prior_films": float(sum(counts)),
                f"{group}_prior_log_revenue": np.mean(revs) if revs else np.nan,
                f"{group}_prior_success_rate": np.mean(oks) if oks else np.nan}

    def recent_budget(self, cutoff, n=200):
        i = bisect_right(self.bdates, cutoff)
        return np.median(self.budgets[max(0, i-n):i]) if i >= 20 else np.nan

def features_for(movie, history):
    date = pd.Timestamp(movie["release_date"]); cutoff = date - pd.Timedelta(days=LAG_DAYS)
    f = {"budget": float(movie["budget"]), "runtime": movie["runtime"],
         "budget_vs_recent": movie["budget"]/history.recent_budget(cutoff),
         "release_year": date.year, "release_month": date.month, "release_weekday": date.dayofweek,
         "original_language": movie["original_language"] or "unknown",
         "main_director": movie["directors"][0] if movie["directors"] else "unknown",
         "lead_actor": movie["cast"][0] if movie["cast"] else "unknown",
         "n_genres": len(movie["genres"]), "n_companies": len(movie["production_companies"]),
         "n_countries": len(movie["countries"]), "n_languages": movie["n_languages"],
         "us_production": int("United States of America" in movie["countries"])}
    f.update({f"genre_{g}": int(g in movie["genres"]) for g in GENRES})
    for g, col in GROUPS.items(): f.update(history.stats(g, movie[col], cutoff))
    return f

def build(d):
    h = History(d)
    rows = d[d.budget.notna() & d.revenue.notna()].reset_index(drop=True)
    X = pd.DataFrame([features_for(r, h) for r in rows.to_dict("records")])
    return rows, X

def split(dates, train=0.70, val=0.15):
    """Chronological split; films sharing a date stay in the same part."""
    s = dates.reset_index(drop=True)
    a, b = s.iloc[int(len(s)*train)], s.iloc[int(len(s)*(train+val))]
    return np.where(s < a, "train", np.where(s < b, "val", "test"))
