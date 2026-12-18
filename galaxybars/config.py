"""Paths and constants shared by every step. Override the data folder with GALAXYBARS_DATA."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("GALAXYBARS_DATA", ROOT / "data"))

CATALOG_RAW = ROOT / "data" / "catalog" / "galex_atlas.csv"  # MAST GALEX Atlas table (committed, 0.2 MB)
GALAXIES_CSV = ROOT / "data" / "catalog" / "galaxies.csv"  # cleaned labels + fixed split (committed)
SKYVIEW_DIR = DATA / "skyview_nuv"  # 300x300 SkyView cutouts (what the original project used)
CUTOUT_DIR = DATA / "cutouts"  # 224x224 normalised galaxy cutouts
FEATURES_CSV = DATA / "features.csv"
EMBED_NPZ = DATA / "embeddings.npz"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SEED = 42
TEST_FRACTION = 0.2
CUTOUT_SIZE = 224
