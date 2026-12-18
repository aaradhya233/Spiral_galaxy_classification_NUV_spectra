"""v3 preprocessing for Atlas + Galaxy Zoo: selection rules, size-bounded centred crops, features.

1. quality.build(): catalogue rules (edge-on by catalogue b/a, interacting/merging, irregular/dwarf)
2. galaxies larger than the default 7.5' field get a wider hips2fits field (300 px, fov = 3.4 x R)
3. cutout_v3 with the crop radius bounded by the catalogue size:
     Atlas: 0.5-1.2 x R25 (RC3)   |   Galaxy Zoo: 2-5 x optical half-light radius
   (galaxies without a catalogue size: detection only), re-centred on the light (shift <= 0.25 r)
4. image rules: aperture S/N < 20, > 40% of the crop without data, or disc axis ratio measured on the NUV image
   < 0.39 when no catalogue b/a exists -> dropped
Writes features_v3.csv, cutouts_v3.npz (asinh, for Zoobot) in GALAXYBARS_DATA and data/catalog/quality_v3.csv
(every galaxy with its drop reason).
Usage: python -m galaxybars.prepare_v3 [embed]
"""
import sys

import numpy as np
import pandas as pd

from . import config, features, features_v1, gz, hips, quality
from .catalog import file_stem
from .preprocess import cutout_v3, load_raw, make_cutout

WIDE_DIR = config.DATA / "hips_nuv_atlas_wide"


def wide_fov_arcsec(size_r):
    return 3.4 * size_r


def fetch_wide(q):
    big = q[(q["source"] == "atlas") & q["needs_wide_field"] & (q["drop_reason"].fillna("") == "")]
    from astropy.coordinates import SkyCoord
    from .catalog import load_galaxies
    a = load_galaxies().set_index("name")
    rows = []
    for n, R in zip(big["name"], big["size_R_arcsec"]):
        c = SkyCoord(a.loc[n, "ra"], a.loc[n, "dec"], unit=("hourangle", "deg"))
        rows.append((file_stem(n), c.ra.deg, c.dec.deg, wide_fov_arcsec(R)))
    for stem, ra, dec, fov in rows:  # each has its own field size
        hips.fetch(ra, dec, WIDE_DIR / f"{stem}.fits", pixel_deg=fov / 300 / 3600)
    print(f"wide fields: {len(rows)}")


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
            lin, ash, r, crop, snr = cutout_v3(raw, r_bounds=bounds_px(row, scale))
            if lin.sum() <= 0:
                reasons[row.name] = "poor NUV image (no detection)"
                continue
            h = crop // 2
            cy, cx = raw.shape[0] // 2, raw.shape[1] // 2
            box = raw[max(cy - h, 0):cy + h, max(cx - h, 0):cx + h]
            empty = float(np.mean(~np.isfinite(box) | (box == 0)))
            v2 = {f"v2_{k}": float(v) for k, v in features.extract(lin).items()}
            old, _, _ = make_cutout(raw)  # original stretch + crop, for the original (v1) features = baseline
            v1 = {f"v1_{k}": float(v) for k, v in features_v1.extract_from_array(old).items()}
        except Exception as e:
            reasons[row.name] = f"crop failed: {e}"
            continue
        if snr < quality.MIN_SNR:
            reasons[row.name] = "poor NUV image (S/N < 20)"
        elif empty > quality.MAX_EMPTY:
            reasons[row.name] = "poor NUV image (crop > 40% without data)"
        elif not np.isfinite(row.ba) and v2["v2_outer_q"] < quality.MIN_BA:
            reasons[row.name] = "edge-on (NUV disc axis ratio < 0.39)"
        if reasons[row.name]:
            continue
        rows.append({"name": row.name, "source": row.source, "pixel_arcsec": scale, "radius_px": float(r),
                     "crop_px": int(crop), "snr": snr, "empty_frac": empty, **v1, **v2})
        imgs.append(ash)
    q["drop_reason"] = q["name"].map(reasons)
    q["keep"] = q["drop_reason"] == ""
    q.to_csv(quality.QUALITY_CSV, index=False)
    f = pd.DataFrame(rows)
    f.to_csv(config.DATA / "features_v3.csv", index=False)
    np.savez_compressed(config.DATA / "cutouts_v3.npz", names=f["name"].to_numpy(dtype=object),
                        images=np.stack(imgs).astype(np.float32))
    print(q.groupby(["source", "split", "keep"]).size().unstack().to_string())
    print(q[~q["keep"]].groupby(["source", "drop_reason"]).size().to_string())


# Measured image rules (replace the visual check, which was subjective). Thresholds are fixed from GALEX's
# resolution (FWHM 5.3") and noise statistics, never tuned on model results.
MIN_VIS_SNR = 10.0      # galaxy peak >= 10 sigma after smoothing to GALEX resolution (no area/size cut)
MAX_COMP_FLUX = 0.5     # no other source inside the crop with >= 50% of the galaxy's NUV flux
# (no "light spills past 2.5x catalogue radius" rule: GALEX blur inflates small galaxies -> a size cut in
#  disguise, and a companion that has merged in is a merging system, which is kept)
MIN_T_TYPE = 1.0        # drop S0/S0a (T < 1): old-star bars barely show in NUV, the disc is a smooth haze


def apply_measured_rules():
    """Drop noise, bright-neighbour/pair cases and smooth early types with the rules above (no size cut).
    Uses galaxybars.visibility measurements on the same raw image, centre and crop as prepare_v3."""
    from .catalog import load_galaxies
    from .visibility import FWHM_ARCSEC, measure
    q = pd.read_csv(quality.QUALITY_CSV)
    for c in ("eye_keep", "eye_reason"):
        q = q.drop(columns=c) if c in q else q
    redo = ("eye check", "unresolved:", "noise:", "bright neighbour", "interacting:", "S0/S0a")  # re-apply these rules from scratch
    q.loc[q["drop_reason"].fillna("").str.startswith(redo), "drop_reason"] = ""
    q["keep"] = q["drop_reason"].fillna("") == ""
    t_type = pd.to_numeric(load_galaxies().set_index("name")["t_type"], errors="coerce")
    rows = []
    for row in q[q["keep"]].itertuples(index=False):
        path, scale = image_path_and_scale(row)
        m = measure(load_raw(path), scale, row.size_R_arcsec, bounds_px(row, scale))
        r_fwhm = row.size_R_arcsec / FWHM_ARCSEC
        # no size cut (user, 2026-12-18): small galaxies stay in; only noise / neighbour / S0 rules apply
        if m["vis_snr"] < MIN_VIS_SNR:
            reason = "noise: peak < 10 sigma"
        elif m["comp_flux"] >= MAX_COMP_FLUX:
            reason = "interacting: bright companion inside the crop"
        elif row.source == "atlas" and t_type.get(row.name, np.nan) < MIN_T_TYPE:
            reason = "S0/S0a: smooth in NUV (T < 1)"
        else:
            reason = ""
        rows.append({"name": row.name, "r_fwhm": r_fwhm, **m, "rule_reason": reason})
    m = pd.DataFrame(rows)
    m.to_csv(config.DATA / "visibility_v3.csv", index=False)
    q = q.merge(m[["name", "rule_reason"]], on="name", how="left")
    hit = q["keep"] & (q["rule_reason"].fillna("") != "")
    q.loc[hit, "drop_reason"] = q.loc[hit, "rule_reason"]
    q["keep"] = q["keep"] & ~hit
    q.drop(columns="rule_reason").to_csv(quality.QUALITY_CSV, index=False)
    print(q[q["keep"]].groupby(["source", "split", "family"]).size().unstack().to_string())
    print(q[hit].groupby(["source", "drop_reason"]).size().to_string())
    return q


def resplit():
    """Re-split AFTER all cleaning: 80/20 stratified by source + family, seed 42. The original splits were
    stratified before cleaning, and the label-blind rules removed classes unevenly (e.g. S0/S0a are mostly
    catalogue-unbarred), leaving the Atlas test with 15% unbarred vs 24% in train. Old split kept as split_v2."""
    from sklearn.model_selection import train_test_split
    q = pd.read_csv(quality.QUALITY_CSV)
    if "split_v2" not in q:
        q["split_v2"] = q["split"]
    k = q[q["keep"]]
    strat = k["source"] + "|" + k["family"]
    _, te = train_test_split(k.index, test_size=config.TEST_FRACTION, stratify=strat, random_state=config.SEED)
    q.loc[k.index, "split"] = "train"
    q.loc[te, "split"] = "test"
    q.to_csv(quality.QUALITY_CSV, index=False)
    k = q[q["keep"]]
    print(pd.crosstab([k["source"], k["split"]], k["family"], normalize="index").round(2).to_string())
    print(k.groupby(["source", "split"]).size().to_string())


def embed_all():
    from . import embed
    keep = set(pd.read_csv(quality.QUALITY_CSV).query("keep")["name"])
    c = np.load(config.DATA / "cutouts_v3.npz", allow_pickle=True)
    names, all_imgs = c["names"], c["images"]  # read each array from the npz once
    sel = [i for i, n in enumerate(names) if n in keep]
    imgs = [all_imgs[i] for i in sel]
    del all_imgs
    c = {"names": names[sel]}
    for norm, tag in ((True, ""), (False, "_raw")):
        X = embed.embed(imgs, "zoobot", imagenet_norm=norm)
        np.savez_compressed(config.DATA / f"embeddings_zoobot{tag}_v3.npz", names=c["names"], X=X)
        print("embedded", tag or "imagenet", X.shape, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "embed":
        embed_all()
    elif len(sys.argv) > 1 and sys.argv[1] == "resplit":
        resplit()
    elif len(sys.argv) > 1 and sys.argv[1] == "rules":
        apply_measured_rules()
    else:
        run()
