"""Turn the downloaded SkyView images into model inputs for every galaxy in galaxies.csv.

Writes (in GALAXYBARS_DATA):
  cutouts.npz     224x224 normalised cutouts + radius/crop in pixels
  features.csv    original V5 features (v1_*) and new bar features (v2_*), one row per galaxy
  embeddings.npz  Zoobot embeddings (8-view averaged)
Each step skips work that is already on disk.
"""
import numpy as np
import pandas as pd

from . import config, embed, features, features_v1
from .catalog import file_stem, load_galaxies
from .preprocess import load_raw, make_cutout

CUTOUTS_NPZ = config.DATA / "cutouts.npz"


def make_cutouts(force=False):
    if CUTOUTS_NPZ.exists() and not force:
        return dict(np.load(CUTOUTS_NPZ, allow_pickle=True))
    gal = load_galaxies()
    names, imgs, radius, crop, missing = [], [], [], [], []
    for n in gal["name"]:
        path = config.SKYVIEW_DIR / f"{file_stem(n)}.fits"
        if not path.exists():
            missing.append(n)
            continue
        cut, r, c = make_cutout(load_raw(path))
        names.append(n), imgs.append(cut), radius.append(r), crop.append(c)
    if missing:
        print(f"no image for {len(missing)} galaxies: {missing[:5]}")
    out = dict(names=np.array(names, dtype=object), images=np.stack(imgs).astype(np.float32),
               radius=np.array(radius), crop=np.array(crop))
    np.savez_compressed(CUTOUTS_NPZ, **out)
    print(f"{len(names)} cutouts -> {CUTOUTS_NPZ}")
    return out


def make_features(cut, force=False):
    if config.FEATURES_CSV.exists() and not force:
        return pd.read_csv(config.FEATURES_CSV)
    rows = []
    for n, img in zip(cut["names"], cut["images"]):
        v1 = {f"v1_{k}": float(v) for k, v in features_v1.extract_from_array(img).items()}
        v2 = {f"v2_{k}": float(v) for k, v in features.extract(img).items()}
        rows.append({"name": n, **v1, **v2})
    df = pd.DataFrame(rows)
    df.to_csv(config.FEATURES_CSV, index=False)
    print(f"features {df.shape} -> {config.FEATURES_CSV}")
    return df


def make_embeddings(cut, model="zoobot", force=False):
    path = config.DATA / f"embeddings_{model}.npz"
    if path.exists() and not force:
        return dict(np.load(path, allow_pickle=True))
    vecs = embed.embed(list(cut["images"]), model)
    out = dict(names=cut["names"], X=vecs)
    np.savez_compressed(path, **out)
    print(f"embeddings {vecs.shape} -> {path}")
    return out


def prepare_all(force=False):
    cut = make_cutouts(force)
    make_features(cut, force)
    make_embeddings(cut, "zoobot", force)


if __name__ == "__main__":
    prepare_all()
