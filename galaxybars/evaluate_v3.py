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
    rf = make_pipeline(StandardScaler(), RandomForestClassifier(**RF))
    lr = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 12), cv=5, scoring="roc_auc",
                                                              class_weight="balanced", max_iter=5000))
    return {"v5_rf": ("v1_", rf), "v2_rf": ("v2_", rf), "zoobot_lr": ("z", lr), "zoobot_raw_lr": ("r", lr)}


def _emb(stem, variant="", prefix="z"):
    e = np.load(config.DATA / f"embeddings_zoobot{variant}_{stem}.npz", allow_pickle=True)
    z = pd.DataFrame(e["X"], columns=[f"{prefix}{i}" for i in range(e["X"].shape[1])])
    z.insert(0, "name", e["names"])
    return z


def load():
    a = load_galaxies()
    a = a[a["family"].isin(["strong", "weak", "none"])].assign(source="atlas", size=np.nan)
    a = a.merge(pd.read_csv(config.DATA / "features_hips_atlas_clean.csv"), on="name").merge(_emb("hips_atlas_clean"), on="name").merge(_emb("hips_atlas_clean", "_raw", "r"), on="name")
    g = pd.read_csv(gz.GZ_CSV).assign(source="gz").rename(columns={gz.SIZE_COL: "size"})
    g = g.merge(pd.read_csv(config.DATA / "features_hips_gz.csv"), on="name").merge(_emb("hips_gz"), on="name").merge(_emb("hips_gz", "_raw", "r"), on="name")
    keep = ["name", "source", "family", "split", "size"]
    feats = ["snr"] + [c for c in a.columns if c.startswith(("v1_", "v2_")) or (c[0] in "zr" and c[1:].isdigit())]
    return pd.concat([a[keep + feats], g[keep + feats]], ignore_index=True)


def train_sets(df):
    tr = df[df["split"] == "train"]
    atl, g = tr[tr.source == "atlas"], tr[tr.source == "gz"]
    return {"atlas": atl, "gz3": g[g["size"] >= 3], "gz4": g[g["size"] >= 4],
            "atlas+gz3": pd.concat([atl, g[g["size"] >= 3]])}


def oof_threshold(model, X, y):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=config.SEED)
    oof, cnt, aucs = np.zeros(len(y)), np.zeros(len(y)), []
    for tr, va in cv.split(X, y):
        p = clone(model).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        aucs.append(scores(y[va], p)["auc"])
        oof[va] += p
        cnt[va] += 1
    oof /= cnt
    grid = np.arange(0.2, 0.81, 0.01)
    thr = float(grid[np.argmax([balanced_accuracy_score(y, (oof >= t).astype(int)) for t in grid])])
    return thr, float(np.mean(aucs)), float(np.std(aucs))


def run():
    df = load()
    report, lines = {}, ["| task | train set | n train | model | CV AUC | Atlas test AUC [95% CI] | Atlas bal.acc | Atlas not edge-on AUC (n) | GZ test AUC [95% CI] | GZ bal.acc |",
                         "|---|---|---|---|---|---|---|---|---|---|"]
    for task, fams in TASKS.items():
        d = df[df["family"].isin(fams)].copy()
        d["y"] = (d["family"] != "none").astype(int)
        at = d[(d.source == "atlas") & (d.split == "test")]
        exams = {"atlas_test": at,
                 # rule fixed in advance, label-blind: drop discs measured edge-on in NUV (outer axis ratio < 0.35)
                 "atlas_test_not_edge_on": at[at["v2_outer_q"] >= 0.35],
                 "gz_test": d[(d.source == "gz") & (d.split == "test") & (d["size"] >= 3)]}
        for ts_name, tr in train_sets(d).items():
            for m_name, (prefix, model) in models().items():
                cols = [c for c in d.columns if c.startswith(prefix) and (prefix not in ("z", "r") or c[1:].isdigit())]
                Xtr, ytr = tr[cols].to_numpy(float), tr["y"].to_numpy()
                med = np.nanmedian(Xtr, axis=0)
                fill = lambda X: np.where(np.isnan(X), med, X)  # noqa: E731  NaNs -> train medians
                Xtr = fill(Xtr)
                thr, cv_auc, cv_sd = oof_threshold(model, Xtr, ytr)
                fit = clone(model).fit(Xtr, ytr)
                res = {"n_train": len(tr), "cv_auc": [cv_auc, cv_sd], "threshold": thr}
                for ex_name, ex in exams.items():
                    y, p = ex["y"].to_numpy(), fit.predict_proba(fill(ex[cols].to_numpy(float)))[:, 1]
                    res[ex_name] = {"n": len(ex), **scores(y, p, thr), "auc_ci95": bootstrap_ci(y, p, n=1000)["auc"]}
                report[f"{task}|{ts_name}|{m_name}"] = res
                at, gt, ae = res["atlas_test"], res["gz_test"], res["atlas_test_not_edge_on"]
                line = (f"| {task} | {ts_name} | {len(tr)} | {m_name} | {cv_auc:.3f} | {at['auc']:.3f} "
                        f"[{at['auc_ci95'][0]:.2f}-{at['auc_ci95'][1]:.2f}] | {at['balanced_accuracy']:.3f} | {ae['auc']:.3f} ({ae['n']}) | {gt['auc']:.3f} "
                        f"[{gt['auc_ci95'][0]:.2f}-{gt['auc_ci95'][1]:.2f}] | {gt['balanced_accuracy']:.3f} |")
                lines.append(line)
                print(line, flush=True)
    (config.REPORTS_DIR / "eval_v3.json").write_text(json.dumps(report, indent=2))
    (config.REPORTS_DIR / "eval_v3.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
