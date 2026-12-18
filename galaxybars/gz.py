"""Galaxy Zoo DESI sample (volunteer bar votes) and GALEX NUV image fetching for both samples.

Labels come from real volunteer votes (Walmsley et al. 2023, Zenodo 8360385, core + extended GZD-8 catalogues),
never from Zoobot predictions. Selection:
  - >= MIN_BAR_VOTES answers to the bar question, not flagged as artefact
  - face-on disc: disk-edge-on "no" fraction >= 0.8
  - confident label: strong bar fraction >= 0.5 -> strong; weak >= 0.5 -> weak; no bar >= 0.8 -> none
    (everything in between is left out)
  - half-light radius >= MIN_SIZE_ARCSEC
  - not within ATLAS_EXCLUDE_ARCSEC of any GALEX Atlas galaxy (the two samples stay independent)
  - GALEX NUV coverage (decided when fetching: hips2fits returns an empty image otherwise)

Usage:
  python -m galaxybars.gz select       -> data/catalog/gz_galaxies.csv
  python -m galaxybars.gz fetch        -> GALAXYBARS_DATA/hips_nuv_gz/*.fits
  python -m galaxybars.gz fetch_atlas  -> GALAXYBARS_DATA/hips_nuv_atlas/*.fits
"""
import sys

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from sklearn.model_selection import train_test_split

from . import config, hips
from .catalog import file_stem, load_galaxies

GZ_DIR = config.DATA / "gz_desi"
GZ_CSV = config.ROOT / "data" / "catalog" / "gz_galaxies.csv"
HIPS_GZ = config.DATA / "hips_nuv_gz"
HIPS_ATLAS = config.DATA / "hips_nuv_atlas"

MIN_BAR_VOTES = 10
SIZE_COL = "est_petro_th50"  # half-light radius, arcsec (available for every galaxy)
MIN_SIZE_ARCSEC = 3.0  # Galaxy Zoo DESI galaxies are small: median 2.5", GALEX FWHM 5.3"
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


def fetch_atlas():
    """GALEX NUV cutouts (300 x 300, 1.5"/px) of every Atlas galaxy at its catalogue position."""
    a = load_galaxies()
    c = SkyCoord(a["ra"].values, a["dec"].values, unit=("hourangle", "deg"))
    rows = [(file_stem(n), ra, dec) for n, ra, dec in zip(a["name"], c.ra.deg, c.dec.deg)]
    print(pd.Series(hips.fetch_many(rows, HIPS_ATLAS, workers=8)).value_counts().to_string())


if __name__ == "__main__":
    {"select": select, "fetch": fetch, "fetch_atlas": fetch_atlas}[sys.argv[1]]()
