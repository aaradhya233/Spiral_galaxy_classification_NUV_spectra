"""Galaxy list, labels and the fixed train/test split.

Labels come from the RC3 "family" code in the GALEX Atlas morphological type
(Gil de Paz et al. 2007, ApJS 173, 185):

    SB...  -> barred        (label 1, subclass "strong")
    SAB... -> barred        (label 1, subclass "weak")
    SA...  -> unbarred      (label 0)
    anything else (Sb, Scd, S0, Im ...) -> no bar information: NOT used

The original project labelled every type without a family code as "unbarred";
that put 154 galaxies of unknown bar status in the unbarred class.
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


def original_label(morph_type: str):
    """The original project's rule (02_testtrainlabel.ipynb), kept for comparisons."""
    m = (morph_type or "").strip()
    if not m:
        return None
    if m.startswith(("SB", "SAB")):
        return 1
    if m.startswith(("SA", "S0", "S", "E")):
        return 0
    if m.startswith("(R"):
        hit = re.search(r"\(R[^\)]*\)\s*(.+)", m)
        if hit:
            core = hit.group(1)
            if core.startswith(("SB", "SAB")):
                return 1
            if core.startswith("SA"):
                return 0
    return None


def build_galaxy_table(original_names=None) -> pd.DataFrame:
    """All atlas galaxies with an explicit bar family, plus a stratified, seeded split.

    original_names: the 583 galaxies of the original project (flagged in column `in_original`).
    """
    df = read_atlas()
    df["family"] = df["morph_type"].map(bar_family)
    df["label_original"] = df["morph_type"].map(original_label)
    df["in_original"] = df["name"].isin(set(original_names or []))
    # keep labelled galaxies, plus the original 583 so the original pipeline can still be re-run
    df = df[(df["family"] != "unknown") | df["in_original"]].copy()
    known = df["family"] != "unknown"
    df["label"] = pd.NA
    df.loc[known, "label"] = (df.loc[known, "family"] != "none").astype(int)
    train, test = train_test_split(df.index[known], test_size=config.TEST_FRACTION, random_state=config.SEED,
                                   stratify=df.loc[known, "family"])  # keeps strong/weak/none proportions
    df["split"] = "unlabelled"
    df.loc[train, "split"] = "train"
    df.loc[test, "split"] = "test"
    cols = ["name", "atlas_id", "ra", "dec", "distance_mpc", "morph_type", "t_type", "family", "label",
            "label_original", "in_original", "split"]
    return df[cols].sort_values("name").reset_index(drop=True)


def load_galaxies() -> pd.DataFrame:
    return pd.read_csv(config.GALAXIES_CSV)


def file_stem(name: str) -> str:
    return name.replace(" ", "_")
