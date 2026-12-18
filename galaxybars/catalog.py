"""GALEX Atlas galaxy list and bar class.

The bar class comes from the RC3 "family" code in the GALEX Atlas morphological type
(Gil de Paz et al. 2007, ApJS 173, 185):

    SB...  -> strong bar
    SAB... -> weak bar
    SA...  -> no bar
    anything else (Sb, Scd, S0, Im ...) -> no bar information: not used
"""
import csv
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def read_atlas(path=config.CATALOG_RAW) -> pd.DataFrame:
    """Read the MAST CSV export. MAST leaves types like 'dE7,N' unquoted, so rejoin them."""
    rows = list(csv.reader(open(path, encoding="utf-8")))
    header, body = rows[0], rows[2:]  # row 1 holds column data types
    body = [r[:5] + [",".join(r[5:7])] + r[7:] if len(r) == len(header) + 1 else r for r in body]
    df = pd.DataFrame(body, columns=header)
    df = df.apply(lambda s: s.str.strip())
    return df.rename(columns={"Target Name": "name", "Morphological Type": "morph_type",
                              "RC3 T type": "t_type", "Data ID": "atlas_id",
                              "RA (J2000)": "ra", "Dec (J2000)": "dec", "Distance": "distance_mpc"})


def bar_family(morph_type: str) -> str:
    """'strong', 'weak', 'none' or 'unknown' from an RC3-style type string."""
    core = re.sub(r"^\([^)]*\)\s*", "", morph_type or "")  # drop outer-ring prefix such as (R') or (R)
    if core.startswith("SAB"):
        return "weak"
    if core.startswith("SB"):
        return "strong"
    if core.startswith("SA"):
        return "none"
    return "unknown"


def build_galaxy_table() -> pd.DataFrame:
    """Atlas galaxies with an explicit bar family and a first stratified split (replaced after cleaning)."""
    df = read_atlas()
    df["family"] = df["morph_type"].map(bar_family)
    df = df[df["family"] != "unknown"].copy()
    df["label"] = (df["family"] != "none").astype(int)
    train, test = train_test_split(df.index, test_size=config.TEST_FRACTION, random_state=config.SEED,
                                   stratify=df["family"])
    df.loc[train, "split"] = "train"
    df.loc[test, "split"] = "test"
    cols = ["name", "atlas_id", "ra", "dec", "distance_mpc", "morph_type", "t_type", "family", "label", "split"]
    return df[cols].sort_values("name").reset_index(drop=True)


def load_galaxies() -> pd.DataFrame:
    return pd.read_csv(config.GALAXIES_CSV)


def file_stem(name: str) -> str:
    return name.replace(" ", "_")
