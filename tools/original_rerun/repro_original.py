"""Re-run the ORIGINAL notebook code (unchanged cell source) end to end, to check the published V5 result.

Stages (each executes the notebook's own cell source; only folder names are pointed at our data):
  crop   : 04_cropped cells 1-7       skyview_nuv/*.fits -> work/recreate/resized_*.fits
  norm   : 03_preprocess minmax rule  -> work/train|test/norm_resized_*.fits  (split = original label CSVs)
  feat   : 06b cell 2 (centre-focused) run in work/ -> train/test_galaxy_features_improved.csv
  v5     : 07 cell 1 (V5)             -> work/improved_predictions.csv
"""
import json
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from astropy.io import fits  # noqa: E402

NB = r"D:\ai-video-tools\tmp\gh-fix\Spiral_galaxy_classification_NUV_spectra\notebooks"
RES = r"D:\ai-video-tools\tmp\gh-fix\Spiral_galaxy_classification_NUV_spectra\results"
DATA = r"D:\ai-video-tools\tmp\isro_data"
WORK = os.path.join(DATA, "repro")
plt.show = lambda *a, **k: None


def cells(nb):
    j = json.load(open(os.path.join(NB, nb), encoding="utf-8"))
    return ["".join(c["source"]) for c in j["cells"]]


def run(src, g=None):
    g = g if g is not None else {"__name__": "__main__"}
    exec(compile(src, "<nb>", "exec"), g)
    plt.close("all")
    return g


def stage_crop():
    c = cells("04_cropped.ipynb")
    g = run(c[1])
    g["input_folder"] = os.path.join(DATA, "skyview_nuv")
    g["output_folder"] = os.path.join(WORK, "recreate")
    os.makedirs(g["output_folder"], exist_ok=True)
    for i in range(2, 8):
        run(c[i], g)


def stage_norm():
    # 03_preprocess normalize_data(method="minmax"), copied verbatim from the notebook
    def normalize_data(data):
        data = np.nan_to_num(data, 0)
        vmin, vmax = np.percentile(data, [1, 99])
        return np.clip((data - vmin) / (vmax - vmin + 1e-10), 0, 1)

    split = {}
    for part, f in (("train", "trainlabel (1).csv"), ("test", "testlabel (1).csv")):
        for n in pd.read_csv(os.path.join(RES, f))["Target Name"]:
            split[n.strip().replace(" ", "_")] = part
        shutil.copy(os.path.join(RES, f), os.path.join(WORK, f.split(" ")[0] + ".csv"))
    for part in ("train", "test"):
        os.makedirs(os.path.join(WORK, part), exist_ok=True)
    rec = os.path.join(WORK, "recreate")
    n = 0
    for fn in sorted(os.listdir(rec)):
        if not fn.startswith("resized_"):
            continue
        base = fn[len("resized_"):-len(".fits")]
        if base not in split:  # galaxy added by the new pipeline, not part of the original 583
            continue
        with fits.open(os.path.join(rec, fn)) as h:
            out = normalize_data(h[0].data).astype(np.float32)
            hdr = h[0].header.copy()
        fits.PrimaryHDU(out, hdr).writeto(os.path.join(WORK, split[base], f"norm_{fn}"), overwrite=True)
        n += 1
    print("normalised", n)


def stage_feat():
    os.chdir(WORK)
    # cell 1 (simple centre) is the one whose output matches the committed test_galaxy_features_improved.csv
    run(cells("06b_centre_focused_features.ipynb")[1])


def stage_v5():
    os.chdir(WORK)
    run(cells("07_ForestClassify.ipynb")[1])


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    for s in sys.argv[1:]:
        print(f"===== {s} =====", flush=True)
        globals()[f"stage_{s}"]()
