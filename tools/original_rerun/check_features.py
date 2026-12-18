"""Which 06b cell produced the committed test_galaxy_features_improved.csv? Compare both on our re-made images."""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NB = r"D:\ai-video-tools\tmp\gh-fix\Spiral_galaxy_classification_NUV_spectra\notebooks\06b_centre_focused_features.ipynb"
REF = r"D:\ai-video-tools\tmp\gh-fix\Spiral_galaxy_classification_NUV_spectra\results\test_galaxy_features_improved (1).csv"
files = sorted(glob.glob(r"D:\ai-video-tools\tmp\isro_data\repro\test\*.fits"))
ref = pd.read_csv(REF).set_index("filename")
cells = ["".join(c["source"]) for c in json.load(open(NB, encoding="utf-8"))["cells"]]

for ci in (1, 2):
    g = {"__name__": "nb"}
    exec(cells[ci], g)
    rows = []
    for f in files:
        fn = os.path.basename(f)
        if fn not in ref.index:
            continue
        feats = g["extract_galaxy_features"](f)
        if feats is None:
            continue
        rows.append({"filename": fn, **{k: v for k, v in feats.items() if k != "filename"}})
    ours = pd.DataFrame(rows).set_index("filename")
    common = [c for c in ref.columns if c in ours.columns]
    r = ref.loc[ours.index, common]
    rel = (ours[common] - r).abs() / (r.abs() + 1e-9)
    print(f"cell {ci}: {len(ours)} galaxies, {len(common)}/{len(ref.columns)} columns shared")
    print("  median relative difference per feature:")
    print(rel.median().round(4).to_string())
    print("  share of values within 1%:", round(float((rel < 0.01).values.mean()), 3))
