"""Honest evaluation: every choice is made on the training galaxies; the test set is scored once.

For each model:
  * repeated stratified 5-fold CV on the training set (5 x 5 = 25 folds) -> mean +/- std
  * fit on all training galaxies, score the held-out test set once at threshold 0.5
  * 95% bootstrap confidence intervals on the test scores (2000 resamples)

Models (all on the same clean labels and split, data/catalog/galaxies.csv):
  v5_rf       original V5 features + the original V5 random forest (threshold 0.5, no test-set tuning)
  v2_rf       new deprojected bar features + the same forest
  zoobot_lr   Zoobot embeddings + logistic regression (C chosen by inner CV on train)
"""
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .catalog import load_galaxies

V5_RF = dict(n_estimators=1200, max_depth=18, max_features=0.65, min_samples_split=2, min_samples_leaf=1,
             bootstrap=True, class_weight="balanced", random_state=config.SEED, n_jobs=-1, max_samples=0.85)


def models():
    rf = make_pipeline(StandardScaler(), RandomForestClassifier(**V5_RF))
    lr = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 12), cv=5, scoring="roc_auc",
                                                              class_weight="balanced", max_iter=5000))
    return {"v5_rf": ("v1", rf), "v2_rf": ("v2", rf), "v2_slim_rf": ("v2_slim", rf), "zoobot_lr": ("zoobot", lr)}


TASKS = {"bar": ("strong", "weak", "none"),  # barred (SB + SAB) vs unbarred (SA)
         "strong_vs_none": ("strong", "none")}  # SB vs SA: weak bars left out


def load_table(label_col="label", task="bar"):
    gal = load_galaxies()
    feat = pd.read_csv(config.FEATURES_CSV)
    emb = np.load(config.DATA / "embeddings_zoobot.npz", allow_pickle=True)
    z = pd.DataFrame(emb["X"], columns=[f"z{i}" for i in range(emb["X"].shape[1])])
    z.insert(0, "name", emb["names"])
    df = gal.merge(feat, on="name").merge(z, on="name")
    df = df[df[label_col].notna()].copy()
    df["y"] = df[label_col].astype(int)
    if label_col == "label":
        df = df[df["family"].isin(TASKS[task])]
    return df


def columns(df, kind, task="bar"):
    if kind == "v2_slim":  # features kept by select_features.py for this task (train only)
        return json.loads((config.REPORTS_DIR / f"features_v2_{task}.json").read_text())["slim"]
    pick = {"v1": ["v1_"], "v2": ["v2_"], "zoobot": ["z"], "zoobot+v2": ["z", "v2_"]}[kind]
    return [c for c in df.columns if any(c.startswith(p) for p in pick) and (c[0] != "z" or c[1:].isdigit())]


def scores(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return dict(auc=roc_auc_score(y, p), accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred), f1=f1_score(y, pred),
                recall_unbarred=float(((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)),
                recall_barred=float(((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)))


def bootstrap_ci(y, p, n=2000, seed=config.SEED):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        out.append(scores(y[i], p[i]))
    df = pd.DataFrame(out)
    return {k: [float(df[k].quantile(0.025)), float(df[k].quantile(0.975))] for k in df}


def cv_scores(model, X, y):
    """Repeated CV scores, plus the threshold that maximises balanced accuracy on the out-of-fold
    probabilities (averaged over repeats). Chosen on training galaxies only."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=config.SEED)
    rows, oof, cnt = [], np.zeros(len(y)), np.zeros(len(y))
    for tr, va in cv.split(X, y):
        m = clone(model).fit(X[tr], y[tr])
        p = m.predict_proba(X[va])[:, 1]
        rows.append(scores(y[va], p))
        oof[va] += p
        cnt[va] += 1
    oof /= cnt
    grid = np.arange(0.2, 0.81, 0.01)
    thr = float(grid[np.argmax([balanced_accuracy_score(y, (oof >= t).astype(int)) for t in grid])])
    df = pd.DataFrame(rows)
    out = {k: [float(df[k].mean()), float(df[k].std())] for k in df}
    out["threshold"] = thr
    return out


def evaluate(label_col="label", task="bar", only=None, out=None):
    df = load_table(label_col, task)
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    print(f"labels={label_col} task={task}: train {len(tr)} ({tr.y.mean():.0%} barred), test {len(te)} ({te.y.mean():.0%} barred)")
    report, preds = {}, te[["name", "morph_type", "family", "y"]].copy()
    for name, (kind, model) in models().items():
        if only and name not in only:
            continue
        cols = columns(df, kind, task)
        Xtr, Xte = tr[cols].to_numpy(float), te[cols].to_numpy(float)
        med = np.nanmedian(Xtr, axis=0)  # NaNs filled with TRAIN medians
        Xtr, Xte = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)
        cv = cv_scores(model, Xtr, tr.y.to_numpy())
        p = clone(model).fit(Xtr, tr.y.to_numpy()).predict_proba(Xte)[:, 1]
        test = scores(te.y.to_numpy(), p)
        test_thr = scores(te.y.to_numpy(), p, cv["threshold"])
        ci = bootstrap_ci(te.y.to_numpy(), p)
        report[name] = dict(n_features=len(cols), cv=cv, test=test, test_at_cv_threshold=test_thr, test_ci95=ci)
        preds[f"p_{name}"] = p
        print(f"  {name:12s} CV AUC {cv['auc'][0]:.3f}+/-{cv['auc'][1]:.3f} | test AUC {test['auc']:.3f} "
              f"[{ci['auc'][0]:.2f}-{ci['auc'][1]:.2f}] | bal.acc@0.5 {test['balanced_accuracy']:.3f} "
              f"| thr(CV) {cv['threshold']:.2f} -> bal.acc {test_thr['balanced_accuracy']:.3f} acc {test_thr['accuracy']:.3f}",
              flush=True)
    if out:
        config.REPORTS_DIR.mkdir(exist_ok=True)
        (config.REPORTS_DIR / f"{out}.json").write_text(json.dumps(report, indent=2))
        preds.to_csv(config.REPORTS_DIR / f"{out}_test_predictions.csv", index=False)
    return report


if __name__ == "__main__":
    import sys
    task = sys.argv[1] if len(sys.argv) > 1 else "bar"
    evaluate("label", task, out=f"eval_{task}")
