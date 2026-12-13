"""Stages 4-6: features, split, tuning, evaluation of both CatBoost models."""
import json
import numpy as np, pandas as pd, optuna, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn import metrics as M
from config import *
from data import load
from features import build, split, CATEGORICAL

def clf_scores(y, p, thr):
    h = (p >= thr).astype(int)
    return {"roc_auc": M.roc_auc_score(y,p), "pr_auc": M.average_precision_score(y,p), "accuracy": M.accuracy_score(y,h),
            "balanced_accuracy": M.balanced_accuracy_score(y,h), "precision": M.precision_score(y,h,zero_division=0),
            "recall": M.recall_score(y,h), "f1": M.f1_score(y,h), "brier": M.brier_score_loss(y,p)}

def reg_scores(y, z):   # y, z are log revenue
    a, b = np.exp(y), np.exp(z)
    return {"r2_log": M.r2_score(y,z), "rmse_log": M.root_mean_squared_error(y,z), "mae_log": M.mean_absolute_error(y,z),
            "mae_usd": M.mean_absolute_error(a,b), "median_ae_usd": float(np.median(np.abs(a-b))), "r2_usd": M.r2_score(a,b)}

def tune(Model, extra, tr, va, score):
    def objective(t):
        p = dict(iterations=1500, learning_rate=t.suggest_float("learning_rate",.01,.1,log=True),
                 depth=t.suggest_int("depth",3,7), l2_leaf_reg=t.suggest_float("l2_leaf_reg",1,30,log=True),
                 random_strength=t.suggest_float("random_strength",0,3), rsm=t.suggest_float("rsm",.5,1.0),
                 min_data_in_leaf=t.suggest_int("min_data_in_leaf",1,40), **extra)
        m = Model(**p); m.fit(tr, eval_set=va, early_stopping_rounds=100)
        t.set_user_attr("trees", m.tree_count_); t.set_user_attr("params", p)
        return score(m)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(objective, n_trials=TRIALS)
    best = dict(st.best_trial.user_attrs["params"]); best["iterations"] = st.best_trial.user_attrs["trees"]
    st.trials_dataframe().to_csv(RES/f"tuning_{Model.__name__}.csv", index=False)
    return best

def main():
    rows, X = build(load())
    part = split(rows.release_date)
    y = (rows.revenue > SUCCESS_MULTIPLE*rows.budget).astype(int).to_numpy()
    z = np.log(rows.revenue.to_numpy())
    pd.concat([rows[["id","title","release_date","revenue"]], X], axis=1).assign(part=part, success=y).to_csv(PROC/"model_table.csv", index=False)
    tr, va, te, dev = part=="train", part=="val", part=="test", part!="test"
    pool = lambda mask, target: Pool(X[mask], target[mask], cat_features=CATEGORICAL)
    common = dict(random_seed=SEED, verbose=0, has_time=True, thread_count=1, allow_writing_files=False)
    out = {"n": {k: int((part==k).sum()) for k in ["train","val","test"]}, "n_features": X.shape[1]}
    num = [c for c in X.columns if c not in CATEGORICAL]
    linear = lambda est: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), est)

    # ---- classifier
    bp = tune(CatBoostClassifier, {**common, "loss_function":"Logloss", "eval_metric":"Logloss"}, pool(tr,y), pool(va,y),
              lambda m: M.log_loss(y[va], m.predict_proba(X[va])[:,1]))
    m = CatBoostClassifier(**bp).fit(pool(tr,y))
    pv = m.predict_proba(X[va])[:,1]
    grid = np.arange(.30,.71,.01); thr = float(grid[np.argmax([M.balanced_accuracy_score(y[va], pv>=g) for g in grid])])
    clf = CatBoostClassifier(**bp).fit(pool(dev,y)); p = clf.predict_proba(X[te])[:,1]
    base = linear(LogisticRegression(max_iter=3000)).fit(X[dev][num], y[dev])
    out["classifier"] = {"params": {k: bp[k] for k in ["iterations","learning_rate","depth","l2_leaf_reg","random_strength","rsm","min_data_in_leaf"]},
        "threshold": thr, "test_positive_rate": float(y[te].mean()),
        "validation": clf_scores(y[va], pv, thr), "test": clf_scores(y[te], p, thr),
        "baseline_majority": clf_scores(y[te], np.full(te.sum(), y[dev].mean()), .5),
        "baseline_logistic": clf_scores(y[te], base.predict_proba(X[te][num])[:,1], .5)}
    # ---- regressor (log revenue)
    rp = tune(CatBoostRegressor, {**common, "loss_function":"RMSE"}, pool(tr,z), pool(va,z),
              lambda m: M.root_mean_squared_error(z[va], m.predict(X[va])))
    m = CatBoostRegressor(**rp).fit(pool(tr,z)); zv = m.predict(X[va])
    q = np.quantile(z[va]-zv, [.1,.9])
    reg = CatBoostRegressor(**rp).fit(pool(dev,z)); zt = reg.predict(X[te])
    budget_only = LinearRegression().fit(np.log(X[dev][["budget"]]), z[dev])
    ridge = linear(Ridge(alpha=10)).fit(X[dev][num], z[dev])
    out["regressor"] = {"params": {k: rp[k] for k in out["classifier"]["params"]},
        "validation": reg_scores(z[va], zv), "test": reg_scores(z[te], zt),
        "baseline_median": reg_scores(z[te], np.full(te.sum(), np.median(z[dev]))),
        "baseline_budget_only": reg_scores(z[te], budget_only.predict(np.log(X[te][["budget"]]))),
        "baseline_ridge": reg_scores(z[te], ridge.predict(X[te][num])),
        "log_residual_q10_q90": q.tolist(), "test_interval_coverage": float(np.mean((z[te]>=zt+q[0])&(z[te]<=zt+q[1])))}
    # ---- ablation: no history features, same hyperparameters
    drop = [c for c in X.columns if "_prior_" in c or c in ("main_director","lead_actor")]
    cats = ["original_language"]; X2 = X.drop(columns=drop)
    a = CatBoostClassifier(**bp).fit(X2[dev], y[dev], cat_features=cats)
    b = CatBoostRegressor(**rp).fit(X2[dev], z[dev], cat_features=cats)
    out["ablation_no_history"] = {"roc_auc": M.roc_auc_score(y[te], a.predict_proba(X2[te])[:,1]), "r2_log": M.r2_score(z[te], b.predict(X2[te]))}
    # ---- bootstrap 95% intervals on test
    rng = np.random.default_rng(SEED); n = te.sum(); yt, zz = y[te], z[te]
    idx = [rng.integers(0,n,n) for _ in range(2000)]
    out["ci95"] = {"roc_auc": np.quantile([M.roc_auc_score(yt[i],p[i]) for i in idx],[.025,.975]).tolist(),
                   "r2_log": np.quantile([M.r2_score(zz[i],zt[i]) for i in idx],[.025,.975]).tolist()}
    MODELS.mkdir(exist_ok=True); clf.save_model(MODELS/"classifier.cbm"); reg.save_model(MODELS/"regressor.cbm")
    meta = {"features": list(X.columns), "categorical": CATEGORICAL, "threshold": thr, "residual_q": q.tolist(),
            "data_end": str(rows.release_date.max().date())}
    (MODELS/"meta.json").write_text(json.dumps(meta, indent=1))
    (RES/"metrics.json").write_text(json.dumps(out, indent=1, default=float))
    # ---- plots
    fig, ax = plt.subplots(2,2,figsize=(10,8))
    M.RocCurveDisplay.from_predictions(y[te], p, ax=ax[0,0]); ax[0,0].plot([0,1],[0,1],"k--"); ax[0,0].set_title("ROC (test)")
    M.PrecisionRecallDisplay.from_predictions(y[te], p, ax=ax[0,1]); ax[0,1].set_title("Precision-recall (test)")
    M.ConfusionMatrixDisplay.from_predictions(y[te], p>=thr, display_labels=["not","success"], ax=ax[1,0], colorbar=False)
    ax[1,1].scatter(np.exp(zz), np.exp(zt), s=9, alpha=.5); lim=[np.exp(zz).min(), np.exp(zz).max()]; ax[1,1].plot(lim,lim,"k--")
    ax[1,1].set(xscale="log", yscale="log", xlabel="actual revenue", ylabel="predicted", title="Regressor (test)")
    plt.tight_layout(); plt.savefig(FIGS/"08_model_evaluation.png", dpi=150); plt.close()
    print(json.dumps(out, indent=1, default=float))

if __name__ == "__main__": main()
