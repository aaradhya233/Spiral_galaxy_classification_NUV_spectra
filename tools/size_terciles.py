"""Does the Galaxy Zoo score depend on how many GALEX resolution elements a galaxy spans?

Out-of-fold test: every kept Galaxy Zoo galaxy (train and test) gets a prediction from a Zoobot + logistic
regression model (the zoobot_lr setup of evaluate.py) trained on the Atlas training galaxies plus the other
Galaxy Zoo folds (5-fold x 2, stratified by class). AUC is then reported per tercile of galaxy radius R (2.5 x half-light radius, as in quality.py) in GALEX elements.
Usage: python tools/size_terciles.py   -> reports/gz_size_terciles.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from galaxybars import config  # noqa: E402
from galaxybars.evaluate import TASKS, fit_w, load, models, weights  # noqa: E402

FWHM = 5.3  # GALEX NUV resolution element, arcsec


def run():
    df = load()
    prefix, model = models()["zoobot_lr"]
    lines = ["| task | size tercile | radius (GALEX elements) | n | barred share | AUC [95% CI] |", "|---|---|---|---|---|---|"]
    for task, fams in TASKS.items():
        d = df[df["family"].isin(fams)].copy()
        d["y"] = (d["family"] != "none").astype(int)
        cols = [c for c in d.columns if c.startswith(prefix) and c[1:].isdigit()]
        atl = d[(d.source == "atlas") & (d.split == "train")]
        g = d[d.source == "gz"].reset_index(drop=True)
        p, cnt = np.zeros(len(g)), np.zeros(len(g))
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=config.SEED)
        for a, b in cv.split(g, g["y"]):
            tr = pd.concat([atl, g.iloc[a]])
            fit = fit_w(clone(model), tr[cols].to_numpy(float), tr["y"].to_numpy(), weights(tr))
            p[b] += fit.predict_proba(g.iloc[b][cols].to_numpy(float))[:, 1]
            cnt[b] += 1
        g["p"] = p / cnt
        g["elem"] = 2.5 * g["size"] / FWHM  # galaxy radius R as in quality.py (2.5 x half-light radius)
        g["tercile"] = pd.qcut(g["elem"], 3, labels=["small", "middle", "large"])
        rng = np.random.default_rng(config.SEED)
        for t, s in [("all", g)] + list(g.groupby("tercile", observed=True)):
            y, pp = s["y"].to_numpy(), s["p"].to_numpy()
            boot = []
            for _ in range(1000):
                i = rng.integers(0, len(y), len(y))
                if len(set(y[i])) == 2:
                    boot.append(roc_auc_score(y[i], pp[i]))
            lo, hi = np.quantile(boot, [0.025, 0.975])
            lines.append(f"| {task} | {t} | {s['elem'].min():.1f}-{s['elem'].max():.1f} (median {s['elem'].median():.1f}) "
                         f"| {len(s)} | {y.mean():.0%} | {roc_auc_score(y, pp):.2f} [{lo:.2f}-{hi:.2f}] |")
            print(lines[-1], flush=True)
    (config.REPORTS_DIR / "gz_size_terciles.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
