"""Gate for the v3 NUV track: do hips2fits cutouts give the same features as the SkyView images?

Fetches every Atlas galaxy from hips2fits at the SkyView centre, runs the same crop + features,
and compares with features.csv (SkyView). Writes reports/check_hips.json.
Usage: python tools/check_hips.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from galaxybars import config, features, features_v1, hips  # noqa: E402
from galaxybars.preprocess import load_raw, make_cutout  # noqa: E402

HIPS_DIR = config.DATA / "hips_nuv_atlas"


def main():
    rows = []
    for f in sorted(config.SKYVIEW_DIR.glob("*.fits")):
        ra, dec = WCS(fits.getheader(f)).wcs.crval
        rows.append((f.stem, float(ra), float(dec)))
    status = hips.fetch_many(rows, HIPS_DIR)
    print({s: list(status.values()).count(s) for s in set(status.values())}, flush=True)

    cut_sv = dict(np.load(config.DATA / "cutouts.npz", allow_pickle=True))
    sv_radius = {n: r for n, r in zip(cut_sv["names"], cut_sv["radius"])}
    from galaxybars.catalog import file_stem
    stem_to_name = {file_stem(n): n for n in cut_sv["names"]}
    feats, radius = [], []
    for stem in sorted(status):
        p = HIPS_DIR / f"{stem}.fits"
        if not p.exists() or stem not in stem_to_name:
            continue
        img = load_raw(p)
        cut, r, _ = make_cutout(img)
        v1 = {f"v1_{k}": float(v) for k, v in features_v1.extract_from_array(cut).items()}
        v2 = {f"v2_{k}": float(v) for k, v in features.extract(cut).items()}
        name = stem_to_name[stem]
        feats.append({"name": name, **v1, **v2})
        radius.append((sv_radius[name], r))
    hp = pd.DataFrame(feats).set_index("name")
    sv = pd.read_csv(config.FEATURES_CSV).set_index("name").loc[hp.index]
    rad = np.array(radius, float)
    out = {"n": len(hp), "status": {s: list(status.values()).count(s) for s in set(status.values())},
           "radius_rel_diff_median": float(np.median(np.abs(rad[:, 1] / rad[:, 0] - 1))),
           "radius_within_10pct": float(np.mean(np.abs(rad[:, 1] / rad[:, 0] - 1) < 0.10)), "features": {}}
    for c in hp.columns:
        a, b = sv[c].values, hp[c].values
        ok = np.isfinite(a) & np.isfinite(b)
        rho = spearmanr(a[ok], b[ok]).statistic if ok.sum() > 10 else float("nan")
        out["features"][c] = {"spearman": round(float(rho), 3)}
    hp.to_csv(config.DATA / "features_hips_atlas.csv")
    (config.REPORTS_DIR / "check_hips.json").write_text(json.dumps(out, indent=2))
    rhos = pd.Series({k: v["spearman"] for k, v in out["features"].items()}).sort_values()
    print(f"n={out['n']} radius within 10%: {out['radius_within_10pct']:.0%}")
    print("feature agreement (Spearman, SkyView vs hips):")
    print(rhos.to_string())


if __name__ == "__main__":
    main()
