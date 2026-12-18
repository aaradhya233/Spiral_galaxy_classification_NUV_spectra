"""Paths and constants shared by every step. Override the data folder with GALAXYBARS_DATA."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("GALAXYBARS_DATA", ROOT / "data"))  # images and pipeline outputs (not in the repo)

CATALOG_RAW = ROOT / "data" / "catalog" / "galex_atlas.csv"  # MAST GALEX Atlas table
GALAXIES_CSV = ROOT / "data" / "catalog" / "galaxies.csv"  # Atlas galaxies with an explicit bar family
FEATURES_CSV = DATA / "features.csv"  # bar measurements, one row per galaxy
CUTOUTS_NPZ = DATA / "cutouts.npz"  # 224 x 224 asinh cutouts (Zoobot input)
REPORTS_DIR = ROOT / "reports"

SEED = 42
TEST_FRACTION = 0.2
CUTOUT_SIZE = 224
