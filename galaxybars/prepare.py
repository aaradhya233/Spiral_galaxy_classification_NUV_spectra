"""Sample selection, cutouts, bar measurements and Zoobot embeddings for Atlas + Galaxy Zoo.

  python -m galaxybars.prepare           catalogue rules, wide fields, cutouts, bar measurements, image-quality rules
  python -m galaxybars.prepare rules     image rules: galaxy not clearly there, bright companion, S0/S0a
  python -m galaxybars.prepare resplit   80/20 split after cleaning, stratified by survey + bar class
  python -m galaxybars.prepare embed     Zoobot embeddings of the kept galaxies

Crop radius bounds from the catalogue size: Atlas 0.5-1.2 x R25 (RC3), Galaxy Zoo 2-5 x optical half-light radius.
Galaxies larger than the 7.5' field get a wider hips2fits field (300 px, field = 3.4 x R).
Every galaxy and its drop reason is written to data/catalog/quality.csv.
"""
import sys

import numpy as np
import pandas as pd

from . import config, features, gz, hips, quality
from .catalog import file_stem
from .preprocess import cutout, load_raw

WIDE_DIR = config.DATA / "hips_nuv_atlas_wide"

# Image rules. Thresholds are fixed from GALEX's resolution (FWHM 5.3") and noise statistics,
# never tuned on model results. There is no size cut.
MIN_VIS_SNR = 10.0      # galaxy peak >= 10 sigma after smoothing to GALEX resolution
MAX_COMP_FLUX = 0.5     # no other source inside the crop with >= 50% of the galaxy's NUV flux
MIN_T_TYPE = 1.0        # S0/S0a (T < 1): old-star discs appear as a smooth haze in the UV


def wide_fov_arcsec(size_r):
    return 3.4 * size_r


def fetch_wide(q):
    big = q[(q["source"] == "atlas") & q["needs_wide_field"] & (q["drop_reason"].fillna("") == "")]
    from astropy.coordinates import SkyCoord
    from .catalog import load_galaxies
    a = load_galaxies().set_index("name")
    for n, R in zip(big["name"], big["size_R_arcsec"]):
        c = SkyCoord(a.loc[n, "ra"], a.loc[n, "dec"], unit=("hourangle", "deg"))
        hips.fetch(c.ra.deg, c.dec.deg, WIDE_DIR / f"{file_stem(n)}.fits", pixel_deg=wide_fov_arcsec(R) / 300 / 3600)
    print(f"wide fields: {len(big)}")


def image_path_and_scale(row):
    if row.source == "gz":
        return gz.HIPS_GZ / f"{row.name}.fits", 1.5
    stem = file_stem(row.name)
    if row.needs_wide_field:
        return WIDE_DIR / f"{stem}.fits", wide_fov_arcsec(row.size_R_arcsec) / 300
    return gz.HIPS_ATLAS / f"{stem}.fits", 1.5


def bounds_px(row, scale):
    if not np.isfinite(row.size_R_arcsec):
        return None
    R = row.size_R_arcsec / scale
    lo, hi = (0.5 * R, 1.2 * R) if row.source == "atlas" else (0.8 * R, 2.0 * R)  # GZ: R = 2.5 r50 -> 2-5 r50
    lo = max(8, int(round(lo)))
    return lo, max(lo, int(round(hi)))


def run():
    q = quality.build()
    fetch_wide(q)
    rows, imgs, reasons = [], [], dict(zip(q["name"], q["drop_reason"].fillna("")))
    for row in q.itertuples(index=False):
        if reasons[row.name]:
            continue
        path, scale = image_path_and_scale(row)
        if not path.exists():
            reasons[row.name] = "no GALEX NUV image"
            continue
        raw = load_raw(path)
        try:
            lin, ash, r, crop, snr = cutout(raw, r_bounds=bounds_px(row, scale))
            if lin.sum() <= 0:
                reasons[row.name] = "poor NUV image (no detection)"
                continue
            h = crop // 2
            cy, cx = raw.shape[0] // 2, raw.shape[1] // 2
            box = raw[max(cy - h, 0):cy + h, max(cx - h, 0):cx + h]
            empty = float(np.mean(~np.isfinite(box) | (box == 0)))
            bar = {f"bar_{k}": float(v) for k, v in features.extract(lin).items()}
        except Exception as e:
            reasons[row.name] = f"crop failed: {e}"
            continue
        if snr < quality.MIN_SNR:
            reasons[row.name] = "poor NUV image (S/N < 20)"
        elif empty > quality.MAX_EMPTY:
            reasons[row.name] = "poor NUV image (crop > 40% without data)"
        elif not np.isfinite(row.ba) and bar["bar_outer_q"] < quality.MIN_BA:
            reasons[row.name] = "edge-on (NUV disc axis ratio < 0.39)"
        if reasons[row.name]:
            continue
        rows.append({"name": row.name, "source": row.source, "pixel_arcsec": scale, "radius_px": float(r),
                     "crop_px": int(crop), "snr": snr, "empty_frac": empty, **bar})
        imgs.append(ash)
    q["drop_reason"] = q["name"].map(reasons)
    q["keep"] = q["drop_reason"] == ""
    q.to_csv(quality.QUALITY_CSV, index=False)
    f = pd.DataFrame(rows)
    f.to_csv(config.FEATURES_CSV, index=False)
    np.savez_compressed(config.CUTOUTS_NPZ, names=f["name"].to_numpy(dtype=object), images=np.stack(imgs).astype(np.float32))
    print(q.groupby(["source", "keep"]).size().unstack().to_string())


def apply_image_rules():
    """Drop galaxies that are not clearly there, have a bright companion inside the crop, or are S0/S0a."""
    from .catalog import load_galaxies
    from .visibility import measure
    q = pd.read_csv(quality.QUALITY_CSV)
    redo = ("noise:", "interacting:", "S0/S0a")  # these rules are re-applied from scratch
    q.loc[q["drop_reason"].fillna("").str.startswith(redo), "drop_reason"] = ""
    q["keep"] = q["drop_reason"].fillna("") == ""
    t_type = pd.to_numeric(load_galaxies().set_index("name")["t_type"], errors="coerce")
    rows = []
    for row in q[q["keep"]].itertuples(index=False):
        path, scale = image_path_and_scale(row)
        m = measure(load_raw(path), scale, row.size_R_arcsec, bounds_px(row, scale))
        if m["vis_snr"] < MIN_VIS_SNR:
            reason = "noise: peak < 10 sigma"
        elif m["comp_flux"] >= MAX_COMP_FLUX:
            reason = "interacting: bright companion inside the crop"
        elif row.source == "atlas" and t_type.get(row.name, np.nan) < MIN_T_TYPE:
            reason = "S0/S0a: smooth in NUV (T < 1)"
        else:
            reason = ""
        rows.append({"name": row.name, **m, "rule_reason": reason})
    m = pd.DataFrame(rows)
    m.to_csv(config.DATA / "visibility.csv", index=False)
    q = q.merge(m[["name", "rule_reason"]], on="name", how="left")
    hit = q["keep"] & (q["rule_reason"].fillna("") != "")
    q.loc[hit, "drop_reason"] = q.loc[hit, "rule_reason"]
    q["keep"] = q["keep"] & ~hit
    q.drop(columns="rule_reason").to_csv(quality.QUALITY_CSV, index=False)
    print(q[hit].groupby(["source", "drop_reason"]).size().to_string())


def resplit():
    """80/20 split made after all cleaning, stratified by survey + bar class (seed 42), so train and test keep
    the same class balance (the rules remove classes unevenly, e.g. most S0/S0a are catalogue-unbarred)."""
    from sklearn.model_selection import train_test_split
    q = pd.read_csv(quality.QUALITY_CSV)
    k = q[q["keep"]]
    strat = k["source"] + "|" + k["family"]
    _, te = train_test_split(k.index, test_size=config.TEST_FRACTION, stratify=strat, random_state=config.SEED)
    q.loc[k.index, "split"] = "train"
    q.loc[te, "split"] = "test"
    q.to_csv(quality.QUALITY_CSV, index=False)
    k = q[q["keep"]]
    print(pd.crosstab([k["source"], k["split"]], k["family"], margins=True).to_string())


def embed_all():
    from . import embed
    keep = set(pd.read_csv(quality.QUALITY_CSV).query("keep")["name"])
    c = np.load(config.CUTOUTS_NPZ, allow_pickle=True)
    names, all_imgs = c["names"], c["images"]  # read each array from the npz once
    sel = [i for i, n in enumerate(names) if n in keep]
    imgs = [all_imgs[i] for i in sel]
    for norm, tag in ((True, ""), (False, "_raw")):
        X = embed.embed(imgs, "zoobot", imagenet_norm=norm)
        np.savez_compressed(config.DATA / f"embeddings_zoobot{tag}.npz", names=names[sel], X=X)
        print("embedded", tag or "imagenet", X.shape, flush=True)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    {"embed": embed_all, "resplit": resplit, "rules": apply_image_rules}.get(step, run)()
