"""v3 evaluation (NUV only): does a bigger, Galaxy-Zoo-labelled training set help?

All images, train and test, come from the same hips2fits GALEX NUV service and the same pipeline
(original features on the original 1-99% stretch; v2 bar features on the unclipped linear cutout;
Zoobot on the asinh cutout). Two fixed exams, never used for any choice:
  atlas_test : the locked 107-galaxy GALEX Atlas test set (catalogue labels SA / SAB / SB)
  gz_test    : the 20% Galaxy Zoo hold-out (volunteer labels), stratified strong / weak / none
Training sets compared:
  atlas      : Atlas train only (427)          -> same as v2, now on hips images + new normalisation
  gz3 / gz4  : Galaxy Zoo train, half-light radius >= 3" / >= 4"
  atlas+gz3  : both
The decision threshold is picked on out-of-fold training predictions (max balanced accuracy).
Caveat: Zoobot was pretrained on Galaxy Zoo DESI volunteer answers (optical images), so its gz_test
score may be optimistic; atlas_test is the fair exam for it.
Usage: python -m galaxybars.evaluate_v3   -> reports/eval_v3.json, reports/eval_v3.md
"""
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config, gz
from .catalog import load_galaxies
from .evaluate import V5_RF, bootstrap_ci, scores

TASKS = {"bar": ("strong", "weak", "none"), "strong_vs_none": ("strong", "none")}
RF = {**V5_RF, "n_estimators": 500}  # V5 forest settings, fewer trees to keep v3 inside the time budget


def models():
    # class balance is handled with per-(source, class) sample weights instead of class_weight (see weights())
    rf = make_pipeline(StandardScaler(), RandomForestClassifier(**{**RF, "class_weight": None}))
    lr = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 12), cv=5, scoring="roc_auc",
                                                              max_iter=5000))
    return {"v5_rf": ("v1_", rf), "v2_rf": ("v2_", rf), "zoobot_lr": ("z", lr), "zoobot_raw_lr": ("r", lr)}


def weights(df):
    """Equal total weight for every (source, class) cell: each source contributes balanced barred/unbarred,
    so the model gains nothing from recognising which survey an image came from (Atlas is 78% barred,
    Galaxy Zoo 56%)."""
    key = df["source"].astype(str) + "|" + df["y"].astype(str)
    w = 1.0 / key.map(key.value_counts())
    return (w / w.mean()).to_numpy()


def fit_w(model, X, y, w):
    step = model.steps[-1][0]
    return model.fit(X, y, **{f"{step}__sample_weight": w})


def _emb(stem, variant="", prefix="z"):
    e = np.load(config.DATA / f"embeddings_zoobot{variant}_{stem}.npz", allow_pickle=True)
    z = pd.DataFrame(e["X"], columns=[f"{prefix}{i}" for i in range(e["X"].shape[1])])
    z.insert(0, "name", e["names"])
    return z


def load():
    """Galaxies kept by prepare_v3 (selection rules + quality), with features and both Zoobot embeddings."""
    from . import quality
    q = pd.read_csv(quality.QUALITY_CSV)[["name", "source", "family", "split", "keep"]]
    q = q[q["keep"]].drop(columns="keep")
    size = pd.read_csv(gz.GZ_CSV)[["name", gz.SIZE_COL]].rename(columns={gz.SIZE_COL: "size"})
    f = pd.read_csv(config.DATA / "features_v3.csv").drop(columns="source")
    d = q.merge(size, on="name", how="left").merge(f, on="name").merge(_emb("v3"), on="name").merge(_emb("v3", "_raw", "r"), on="name")
    return d


def train_sets(df):
    tr = df[df["split"] == "train"]
    atl, g = tr[tr.source == "atlas"], tr[tr.source == "gz"]
    return {"atlas": atl, "gz": g, "atlas+gz": pd.concat([atl, g])}


def best_threshold(y, p):
    grid = np.arange(0.2, 0.81, 0.01)
    return float(grid[np.argmax([balanced_accuracy_score(y, (p >= t).astype(int)) for t in grid])])


def oof(model, tr, cols, fill):
    """Out-of-fold probabilities on the training set (5-fold x 2, stratified by source + class)."""
    X, y, w = fill(tr[cols].to_numpy(float)), tr["y"].to_numpy(), weights(tr)
    strat = (tr["source"].astype(str) + tr["y"].astype(str)).to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=config.SEED)
    p, cnt, aucs = np.zeros(len(y)), np.zeros(len(y)), []
    for a, b in cv.split(X, strat):
        pb = fit_w(clone(model), X[a], y[a], w[a]).predict_proba(X[b])[:, 1]
        aucs.append(scores(y[b], pb)["auc"])
        p[b] += pb
        cnt[b] += 1
    return p / cnt, float(np.mean(aucs)), float(np.std(aucs))


def run():
    df = load()
    report, lines = {}, ["| task | train set | n train | model | CV AUC | Atlas test AUC [95% CI] | Atlas bal.acc | GZ test AUC [95% CI] | GZ bal.acc |",
                         "|---|---|---|---|---|---|---|---|---|"]
    for task, fams in TASKS.items():
        d = df[df["family"].isin(fams)].copy()
        d["y"] = (d["family"] != "none").astype(int)
        exams = {"atlas_test": d[(d.source == "atlas") & (d.split == "test")],
                 "gz_test": d[(d.source == "gz") & (d.split == "test")]}
        for ts_name, tr in train_sets(d).items():
            for m_name, (prefix, model) in models().items():
                cols = [c for c in d.columns if c.startswith(prefix) and (prefix not in ("z", "r") or c[1:].isdigit())]
                med = np.nanmedian(tr[cols].to_numpy(float), axis=0)
                fill = lambda X, med=med: np.where(np.isnan(X), med, X)  # noqa: E731  NaNs -> train medians
                p_oof, cv_auc, cv_sd = oof(model, tr, cols, fill)
                fit = fit_w(clone(model), fill(tr[cols].to_numpy(float)), tr["y"].to_numpy(), weights(tr))
                res = {"n_train": len(tr), "cv_auc": [cv_auc, cv_sd]}
                for ex_name, ex in exams.items():
                    src = ex_name.split("_")[0]
                    same = (tr["source"] == src).to_numpy()
                    # threshold from out-of-fold TRAINING predictions of the same source (falls back to all)
                    ref = same if same.sum() and len(set(tr["y"][same])) == 2 else np.ones(len(tr), bool)
                    thr = best_threshold(tr["y"].to_numpy()[ref], p_oof[ref])
                    y, p = ex["y"].to_numpy(), fit.predict_proba(fill(ex[cols].to_numpy(float)))[:, 1]
                    res[ex_name] = {"n": len(ex), "threshold": thr, **scores(y, p, thr),
                                    "auc_ci95": bootstrap_ci(y, p, n=1000)["auc"]}
                report[f"{task}|{ts_name}|{m_name}"] = res
                at, gt = res["atlas_test"], res["gz_test"]
                line = (f"| {task} | {ts_name} | {len(tr)} | {m_name} | {cv_auc:.3f} | {at['auc']:.3f} "
                        f"[{at['auc_ci95'][0]:.2f}-{at['auc_ci95'][1]:.2f}] | {at['balanced_accuracy']:.3f} | {gt['auc']:.3f} "
                        f"[{gt['auc_ci95'][0]:.2f}-{gt['auc_ci95'][1]:.2f}] | {gt['balanced_accuracy']:.3f} |")
                lines.append(line)
                print(line, flush=True)
    (config.REPORTS_DIR / "eval_v3_clean.json").write_text(json.dumps(report, indent=2))
    (config.REPORTS_DIR / "eval_v3_clean.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
