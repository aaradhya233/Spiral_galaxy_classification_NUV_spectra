"""Sample selection + catalogue sizes for v3, applied the same way to Atlas and Galaxy Zoo, train and test.

Selection rules from the original ISRO report (section 4.2), now applied automatically:
  * no edge-on discs: inclination > 70 deg  <=>  optical axis ratio b/a < 0.39
    (thick-disc relation cos^2 i = (q^2 - 0.2^2) / (1 - 0.2^2)). Catalogue b/a where it exists (RC3 for Atlas,
    NSA for 81 GZ galaxies); otherwise the disc axis ratio measured on the NUV image (prepare_v3). GZ galaxies
    also passed the volunteers' "not edge-on" vote (>= 80%).
  * no interacting pairs (galaxy + separate companion); merging systems are kept
  * no irregular or dwarf galaxies
  * no poor-quality NUV images: aperture S/N < 20, or > 40% of the crop without data
None of the rules looks at the bar label.

Sizes (the report's "Method 2", NED/RC3 D25) bound the crop radius so the detector cannot pick a neighbour
or a noise blob; galaxies bigger than the 7.5' SkyView-style field are fetched with a wider field.

Atlas: RC3 (de Vaucouleurs et al. 1991, VizieR VII/155) D25 and R25 = log(a/b), nearest match within 60".
Galaxy Zoo: optical half-light radius and axis ratio from the GZ DESI external catalogue, merger votes.
Writes data/catalog/quality_v3.csv: one row per galaxy with size, b/a, keep flag and drop reason.
"""
import re

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord

from . import config, gz
from .catalog import load_galaxies

QUALITY_CSV = config.ROOT / "data" / "catalog" / "quality_v3.csv"
RC3_TSV = config.DATA / "rc3.tsv"
MIN_BA = 0.39  # inclination <= 70 deg
MIN_SNR = 20.0  # S/N 10-20 cutouts were still mostly noise on visual check
MAX_EMPTY = 0.4
FIELD_ARCSEC = 300 * 1.5  # default cutout field: 300 px x 1.5"


def read_rc3(path=RC3_TSV) -> pd.DataFrame:
    lines = [ln for ln in open(path, encoding="latin-1") if not ln.startswith("#") and ln.strip()]
    rows = [ln.rstrip("\n").split("\t") for ln in lines[3:]]  # header, units, dashes
    df = pd.DataFrame(rows, columns=[c.strip() for c in lines[0].rstrip("\n").split("\t")])
    df = df.apply(lambda s: s.str.strip())
    c = SkyCoord(df["RA2000"].values, df["DE2000"].values, unit=("hourangle", "deg"))
    df["ra_deg"], df["dec_deg"] = c.ra.deg, c.dec.deg
    df["D25_arcmin"] = 0.1 * 10 ** pd.to_numeric(df["D25"], errors="coerce")
    df["ba"] = 10 ** (-pd.to_numeric(df["R25"], errors="coerce"))
    return df


def atlas_table() -> pd.DataFrame:
    a = load_galaxies()
    a = a[a["family"].isin(["strong", "weak", "none"])].copy()
    ac = SkyCoord(a["ra"].values, a["dec"].values, unit=("hourangle", "deg"))
    rc3 = read_rc3()
    idx, sep, _ = ac.match_to_catalog_sky(SkyCoord(rc3["ra_deg"].values * u.deg, rc3["dec_deg"].values * u.deg))
    m = rc3.iloc[idx].reset_index(drop=True)
    ok = sep.arcsec < 60
    a["rc3_name"] = np.where(ok, m["name"].values, "")
    a["size_R_arcsec"] = np.where(ok, m["D25_arcmin"].values * 30.0, np.nan)  # R25 = D25/2, arcmin -> arcsec
    a["ba"] = np.where(ok, m["ba"].values, np.nan)
    t = pd.to_numeric(a["t_type"], errors="coerce")
    mt = a["morph_type"].fillna("")
    # interacting = a galaxy with a separate companion (ARP pairs, NED01/NED02 components of a pair).
    # Merging / disturbed single systems ("pec") are KEPT (user, 2026-12-18); companions inside the cutout are
    # also caught by the bright-neighbour rule in prepare_v3.
    a["interacting"] = a["name"].str.match(r"^ARP\b", case=False) | a["name"].str.contains("NED0", case=False)
    a["irregular_dwarf"] = (t >= 9) | mt.str.match(r"^\s*d", case=False) | mt.str.contains(r"\bI[mB]?\b")
    a["source"] = "atlas"
    return a[["name", "source", "family", "split", "size_R_arcsec", "ba", "interacting", "irregular_dwarf", "rc3_name"]]


def gz_table() -> pd.DataFrame:
    g = pd.read_csv(gz.GZ_CSV)
    mcols = ["dr8_id", "merging_merger_fraction", "merging_major-disturbance_fraction"]
    votes = pd.concat([pd.read_parquet(gz.GZ_DIR / "gzd8_core.parquet", columns=mcols),
                       pd.read_parquet(gz.GZ_DIR / "gzd8_ext.parquet", columns=mcols)])
    g = g.merge(votes.drop_duplicates("dr8_id"), on="dr8_id", how="left")
    ext = pd.read_parquet(gz.GZ_DIR / "external_catalog.parquet", columns=["dr8_id", "ra", "dec", "petro_ba90", "sersic_ba"])
    ext = ext.rename(columns={"dr8_id": "key", "ra": "ra_e", "dec": "dec_e"})
    g["key"] = g["dr8_id"].str.split("_", n=1).str[1]
    g = g.merge(ext, on="key", how="left")
    sep = np.hypot((g["ra"] - g["ra_e"]) * np.cos(np.radians(g["dec"])), g["dec"] - g["dec_e"]) * 3600
    g = g[sep < 1.0].drop_duplicates("name")
    g["ba"] = g["petro_ba90"].where(g["petro_ba90"] > 0, g["sersic_ba"])
    # half-light radius -> radius comparable to R25 for an exponential disc (R25 ~ 2.5 x r50 is typical);
    # only used to bound the crop, never as a feature
    g["size_R_arcsec"] = 2.5 * g[gz.SIZE_COL]
    # merging galaxies are kept (user, 2026-12-18); side-by-side companions are dropped by the neighbour rule
    g["interacting"] = False
    g["irregular_dwarf"] = False
    g["rc3_name"] = ""
    g["source"] = "gz"
    return g[["name", "source", "family", "split", "size_R_arcsec", "ba", "interacting", "irregular_dwarf", "rc3_name"]]


def build() -> pd.DataFrame:
    q = pd.concat([atlas_table(), gz_table()], ignore_index=True)
    reason = np.where(q["ba"] < MIN_BA, "edge-on (b/a < 0.39, i > 70 deg)", "")
    reason = np.where((reason == "") & q["interacting"], "interacting pair (separate companion)", reason)
    reason = np.where((reason == "") & q["irregular_dwarf"], "irregular / dwarf", reason)
    q["drop_reason"] = reason  # image-quality reasons (S/N, empty crop) are added in prepare_v3
    q["needs_wide_field"] = 3.4 * q["size_R_arcsec"] > FIELD_ARCSEC
    q.to_csv(QUALITY_CSV, index=False)
    return q


if __name__ == "__main__":
    q = build()
    print(q.groupby(["source", "drop_reason"]).size().to_string())
    print("missing b/a:", q.groupby("source")["ba"].apply(lambda s: s.isna().sum()).to_dict())
    print("needs wide field:", q.groupby("source")["needs_wide_field"].sum().to_dict())
