"""Feature evaluation and pruning, on the TRAINING galaxies only (the test set is never touched).

1. near-duplicates: features with |Spearman rho| > 0.9 are grouped; each group keeps the member with the
   highest single-feature AUC on train.
2. usefulness: permutation importance (drop in validation AUC when one feature is shuffled), measured on the
   validation folds of 5 x 5 repeated stratified CV. A feature is kept only if its mean drop is > MIN_GAIN
   and positive in at least 60% of folds.
3. check: CV AUC of the slim set vs the full set; the slim set is accepted if it is not worse than
   the full set by more than one standard error.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from . import config
from .evaluate import V5_RF, columns, load_table

MIN_GAIN = 0.005
RF_FAST = {**V5_RF, "n_estimators": 300}


def dedupe(X: pd.DataFrame, y, thr=0.9):
    auc = {c: abs(roc_auc_score(y, X[c].fillna(X[c].median())) - 0.5) for c in X}
    rho = np.abs(spearmanr(X.fillna(X.median())).statistic)
    rho = pd.DataFrame(rho, index=X.columns, columns=X.columns)
    keep, dropped = [], {}
    for c in sorted(X.columns, key=lambda c: -auc[c]):
        twin = next((k for k in keep if rho.loc[c, k] > thr), None)
        if twin:
            dropped[c] = twin
        else:
            keep.append(c)
    return keep, dropped


def cv_auc(X, y, model):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=config.SEED)
    a = [roc_auc_score(y[va], clone(model).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]) for tr, va in cv.split(X, y)]
    return float(np.mean(a)), float(np.std(a) / np.sqrt(len(a)))


def perm_importance(X, y, model):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=config.SEED)
    rows = []
    for tr, va in cv.split(X, y):
        m = clone(model).fit(X[tr], y[tr])
        r = permutation_importance(m, X[va], y[va], scoring="roc_auc", n_repeats=5, random_state=config.SEED, n_jobs=-1)
        rows.append(r.importances_mean)
    return np.array(rows)


def select(kind, task="bar"):
    df = load_table(task=task)
    tr = df[df["split"] == "train"]
    cols = columns(df, kind)
    Xdf, y = tr[cols], tr["y"].to_numpy()
    Xdf = Xdf.fillna(Xdf.median())
    model = RandomForestClassifier(**RF_FAST)

    kept, dupes = dedupe(Xdf, y)
    imp = perm_importance(Xdf[kept].to_numpy(), y, model)
    table = pd.DataFrame({"feature": kept, "auc_drop": imp.mean(0), "positive_folds": (imp > 0).mean(0)})
    table["keep"] = (table.auc_drop > MIN_GAIN) & (table.positive_folds >= 0.6)
    slim = table.loc[table.keep, "feature"].tolist()

    full = cv_auc(Xdf.to_numpy(), y, model)
    small = cv_auc(Xdf[slim].to_numpy(), y, model)
    accepted = small[0] >= full[0] - full[1]
    print(f"[{kind} {task}] {len(cols)} features -> {len(kept)} after duplicates -> {len(slim)} useful")
    print(f"  CV AUC all {full[0]:.3f}+/-{full[1]:.3f}   slim {small[0]:.3f}+/-{small[1]:.3f}   accepted={accepted}")
    print(table.sort_values("auc_drop", ascending=False).to_string(index=False, float_format="%.4f"))
    print("  duplicates dropped:", dupes)
    out = dict(kind=kind, task=task, all=cols, duplicates=dupes, importance=table.to_dict("records"), slim=slim,
               cv_auc_all=full, cv_auc_slim=small, accepted=bool(accepted))
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / f"features_{kind}_{task}.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    import sys
    task = sys.argv[1] if len(sys.argv) > 1 else "bar"
    for k in ("v1", "v2"):
        select(k, task)
