"""v3 NUV track: a bigger training set labelled by Galaxy Zoo DESI volunteers (GZD-8 votes).

Labels come from REAL volunteer votes (Walmsley et al. 2023, Zenodo 8360385, core + extended
GZD-8 catalogues), never from Zoobot predictions. Selection:
  - >= MIN_BAR_VOTES answers to the bar question, not flagged as artefact
  - face-on disc: disk-edge-on "no" fraction >= 0.8
  - confident label: strong bar fraction >= 0.5 -> strong; weak >= 0.5 -> weak; no bar >= 0.8 -> none
    (everything in between is left out)
  - large enough for GALEX (~5" FWHM): SIZE_COL >= MIN_SIZE_ARCSEC
  - not within ATLAS_EXCLUDE_ARCSEC of any GALEX Atlas galaxy (the Atlas set stays an independent exam)
  - GALEX NUV coverage (decided when fetching: hips2fits returns an empty image otherwise)
Split: 80/20 stratified by family (strong/weak/none), seed 42.

Usage:
  python -m galaxybars.gz select    -> data/catalog/gz_galaxies.csv
  python -m galaxybars.gz fetch     -> GALAXYBARS_DATA/hips_nuv_gz/*.fits
  python -m galaxybars.gz prepare   -> cutouts + features for GZ and for the Atlas set (hips images)
"""
import sys

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from sklearn.model_selection import train_test_split

from . import config, features, features_v1, hips
from .catalog import load_galaxies
from .preprocess import cutout_v3, load_raw, make_cutout

GZ_DIR = config.DATA / "gz_desi"
GZ_CSV = config.ROOT / "data" / "catalog" / "gz_galaxies.csv"
HIPS_GZ = config.DATA / "hips_nuv_gz"
HIPS_ATLAS = config.DATA / "hips_nuv_atlas"

MIN_BAR_VOTES = 10
SIZE_COL = "est_petro_th50"  # half-light radius, arcsec (available for every galaxy)
MIN_SIZE_ARCSEC = 3.0  # GZ DESI galaxies are small: median 2.5", GALEX FWHM ~5"
ATLAS_EXCLUDE_ARCSEC = 60.0
MAX_PER_CLASS = None  # cap to keep download time bounded


def family(row) -> str:
    if row["bar_strong_fraction"] >= 0.5:
        return "strong"
    if row["bar_weak_fraction"] >= 0.5:
        return "weak"
    if row["bar_no_fraction"] >= 0.8:
        return "none"
    return ""


def select() -> pd.DataFrame:
    votes = pd.concat([pd.read_parquet(GZ_DIR / "gzd8_core.parquet"), pd.read_parquet(GZ_DIR / "gzd8_ext.parquet")])
    votes = votes.drop_duplicates("dr8_id")
    votes = votes[~votes["flag_possible_artifact"].astype(bool)]
    votes = votes[(votes["bar_total-votes"] >= MIN_BAR_VOTES) & (votes["disk-edge-on_no_fraction"] >= 0.8)].copy()
    votes["family"] = votes.apply(family, axis=1)
    votes = votes[votes["family"] != ""]
    # vote IDs carry the release prefix ("8000_<brick>_<obj>"), the external catalogue does not ("<brick>_<obj>");
    # join on brick_obj and keep only pairs whose positions agree within 1" (north/south releases can reuse IDs)
    votes["key"] = votes["dr8_id"].str.split("_", n=1).str[1]
    ext = pd.read_parquet(GZ_DIR / "external_catalog.parquet", columns=["dr8_id", "ra", "dec", SIZE_COL, "redshift"])
    ext = ext.rename(columns={"dr8_id": "key", "ra": "ra_ext", "dec": "dec_ext"})
    d = votes.merge(ext, on="key", how="inner")
    sep = np.hypot((d["ra"] - d["ra_ext"]) * np.cos(np.radians(d["dec"])), d["dec"] - d["dec_ext"]) * 3600
    d = d[sep < 1.0].drop_duplicates("dr8_id")
    n0 = len(d)
    d = d[d[SIZE_COL] >= MIN_SIZE_ARCSEC]
    print(f"confident face-on labels: {n0}; size >= {MIN_SIZE_ARCSEC}\": {len(d)}")

    atlas = load_galaxies()
    ac = SkyCoord(atlas["ra"].values, atlas["dec"].values, unit=("hourangle", "deg"))
    gc = SkyCoord(d["ra"].values * u.deg, d["dec"].values * u.deg)
    _, sep, _ = gc.match_to_catalog_sky(ac)
    d = d[sep.arcsec > ATLAS_EXCLUDE_ARCSEC]
    print(f"after removing Atlas overlaps: {len(d)}")

    if MAX_PER_CLASS:
        d = d.sort_values(SIZE_COL, ascending=False).groupby("family").head(MAX_PER_CLASS)
    d = d.copy()
    d["label"] = (d["family"] != "none").astype(int)
    tr, te = train_test_split(d.index, test_size=config.TEST_FRACTION, stratify=d["family"], random_state=config.SEED)
    d["split"] = "train"
    d.loc[te, "split"] = "test"
    d["name"] = "gz_" + d["dr8_id"].astype(str)
    cols = ["name", "dr8_id", "ra", "dec", "redshift", SIZE_COL, "bar_total-votes", "bar_strong_fraction",
            "bar_weak_fraction", "bar_no_fraction", "family", "label", "split"]
    d = d[cols]
    d.to_csv(GZ_CSV, index=False)
    print(d.groupby(["split", "family"]).size().unstack())
    return d


def fetch():
    d = pd.read_csv(GZ_CSV)
    status = hips.fetch_many(zip(d["name"], d["ra"], d["dec"]), HIPS_GZ, workers=8)
    counts = pd.Series(status).value_counts()
    print(counts.to_string())
    return status


def radius_bounds(th50_arcsec):
    """Crop-radius limits in pixels from the optical half-light radius: 2-5x, at least 8 px."""
    th = th50_arcsec / 1.5
    lo = max(8, int(round(2 * th)))
    return lo, max(lo, int(round(5 * th)))


def _cutouts_and_features(names, paths, out_stem, sizes=None):
    """v1 (original features) on the original 1-99% stretch + crop = baseline; v2 bar features on the
    fixed v3 cutout (unclipped, re-centred, size-bounded); asinh cutouts saved for Zoobot."""
    rows, imgs, keep = [], [], []
    sizes = [None] * len(names) if sizes is None else list(sizes)
    for n, p, size in zip(names, paths, sizes):
        if not p.exists():
            continue
        try:
            raw = load_raw(p)
            old, _, _ = make_cutout(raw)
            bounds = radius_bounds(size) if size is not None and np.isfinite(size) else None
            lin, ash, r, c, snr = cutout_v3(raw, r_bounds=bounds)
            if (lin > 0).sum() < 50:  # nothing above background: galaxy not detected in NUV
                print("blank cutout (no NUV detection)", n)
                continue
            v1 = {f"v1_{k}": float(v) for k, v in features_v1.extract_from_array(old).items()}
            v2 = {f"v2_{k}": float(v) for k, v in features.extract(lin).items()}
        except Exception as e:  # failed centre detection etc.: flag, don't crash
            print("crop/feature failed", n, e)
            continue
        rows.append({"name": n, "radius_px": float(r), "crop_px": int(c), "snr": snr, **v1, **v2})
        imgs.append(ash)
        keep.append(n)
    df = pd.DataFrame(rows)
    df.to_csv(config.DATA / f"features_{out_stem}.csv", index=False)
    np.savez_compressed(config.DATA / f"cutouts_{out_stem}.npz", names=np.array(keep, dtype=object),
                        images=np.stack(imgs).astype(np.float32))
    print(f"{out_stem}: {len(df)} galaxies -> features_{out_stem}.csv")
    return df


def prepare():
    from .catalog import file_stem
    d = pd.read_csv(GZ_CSV)
    _cutouts_and_features(d["name"], [HIPS_GZ / f"{n}.fits" for n in d["name"]], "hips_gz", d[SIZE_COL])
    a = load_galaxies()
    _cutouts_and_features(a["name"], [HIPS_ATLAS / f"{file_stem(n)}.fits" for n in a["name"]], "hips_atlas_clean")


if __name__ == "__main__":
    {"select": select, "fetch": fetch, "prepare": prepare}[sys.argv[1]]()
