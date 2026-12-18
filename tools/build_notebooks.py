"""Write (and optionally run) the four v3 notebooks in notebooks/v3/.

The notebooks call the galaxybars package and read the files the pipeline saved in GALAXYBARS_DATA,
so they show every step without recomputing hours of work. Each runs top to bottom.
Usage: python tools/build_notebooks.py [--run]
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "v3"

SETUP = r'''import os, sys, json
from pathlib import Path
ROOT = Path.cwd().resolve().parents[1]          # notebooks/v3 -> repository root
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GALAXYBARS_DATA", str(ROOT / "data"))   # folder with images and pipeline outputs
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from galaxybars import config
UV = LinearSegmentedColormap.from_list("uv", ["#000000", "#140a3a", "#3b1f8f", "#7b5cff", "#c9bbff", "#ffffff"])  # false colour
pd.set_option("display.width", 160); plt.rcParams["figure.dpi"] = 90
print("data folder set:", config.DATA.name)'''


def md(t):
    return nbf.v4.new_markdown_cell(t.strip())


def code(t):
    return nbf.v4.new_code_cell(t.strip())


NB1 = [
    md("""
# v3 · 1. Data: two catalogues, one instrument

Every image in this project is a **GALEX near-UV** image (177–283 nm). Bar labels come from two independent sources:

* **GALEX Ultraviolet Atlas of Nearby Galaxies** (Gil de Paz et al. 2007): large, nearby galaxies; bar class from the RC3 type (SB = strong bar, SAB = weak bar, SA = no bar).
* **Galaxy Zoo DESI** (Walmsley et al. 2023): volunteer answers to "is there a bar?" (strong / weak / no), from the GZD-8 volunteer catalogues (Zenodo 8360385). Real votes, not model predictions.

This notebook shows both samples, the image source and the check that the fast image source matches NASA SkyView.
To rebuild the data from scratch run `python -m galaxybars.gz select`, `python -m galaxybars.gz fetch` and `python tools/check_hips.py`.
"""),
    code(SETUP),
    md("## The GALEX Atlas sample"),
    code(r'''from galaxybars.catalog import load_galaxies
atlas = load_galaxies()
print(len(atlas), "Atlas galaxies;", "bar class from the morphological type:")
display(atlas["family"].value_counts().rename({"strong": "SB (strong bar)", "weak": "SAB (weak bar)", "none": "SA (no bar)", "unknown": "no bar code (e.g. Sb, Scd)"}).to_frame("galaxies"))
atlas[["name", "morph_type", "t_type", "family", "distance_mpc"]].head()'''),
    md("""
Only galaxies with an explicit **SA / SAB / SB** type have a known bar class (534). The original 2025 version also counted the
types without a bar code as "unbarred"; that mixed galaxy type into the label (see the README).
"""),
    md("## The Galaxy Zoo DESI sample"),
    code(r'''from galaxybars import gz
g = pd.read_csv(gz.GZ_CSV)
print(len(g), "Galaxy Zoo galaxies: >= 10 bar votes, face-on vote >= 0.8, confident answer, half-light radius >= 3 arcsec")
display(g["family"].value_counts().to_frame("galaxies"))
fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(g[gz.SIZE_COL], bins=40, color="#7b5cff")
ax.axvline(5.3 / 2, color="crimson", ls="--", label="half of GALEX resolution (FWHM 5.3\")")
ax.set_xlabel("optical half-light radius (arcsec)"); ax.set_ylabel("galaxies"); ax.legend(); ax.set_title("Galaxy Zoo galaxies are small for GALEX")
plt.show()'''),
    md("## Image source: hips2fits instead of SkyView"),
    md("""
NASA SkyView needs about a minute per image; the CDS **hips2fits** service gives the same 300 × 300 grid at 1.5″/pixel from the
GALEX GR6/7 HiPS in about 2 s. Before using it, all 690 Atlas galaxies were fetched both ways and compared.
"""),
    code(r'''chk = json.loads((config.REPORTS_DIR / "check_hips.json").read_text())
rho = pd.Series({k: v["spearman"] for k, v in chk["features"].items()}).dropna().sort_values()
print(f"{chk['n']} galaxies; crop radius within 10%: {chk['radius_within_10pct']:.0%}; feature agreement (Spearman): median {rho.median():.2f}, lowest {rho.min():.2f}")
from astropy.io import fits
name = "NGC_4303"
sv = fits.getdata(config.DATA / "skyview_nuv" / f"{name}.fits").astype(float)
hp = fits.getdata(config.DATA / "hips_nuv_atlas" / f"{name}.fits").astype(float)
fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
for ax, im, t in zip(axes, [sv, hp], ["NASA SkyView (~60 s)", "CDS hips2fits (~2 s)"]):
    st = np.arcsinh(np.clip(im - np.median(im), 0, None) / 0.002)
    ax.imshow(st / st.max(), cmap=UV, origin="lower"); ax.set_title(f"{name}: {t}"); ax.axis("off")
plt.show()
m = (sv > 0) & (hp > 0)
print(f"flux ratio hips / SkyView (median over pixels): {np.median(hp[m] / sv[m]):.3f}")'''),
    md("""
Same flux and nearly the same features, but not pixel-identical (different resampling). So in v3 **all** galaxies, Atlas and
Galaxy Zoo, training and test, come from hips2fits and go through one pipeline.
"""),
]

NB2 = [
    md("""
# v3 · 2. Preprocessing and sample selection

From a raw GALEX image to a centred 224 × 224 cutout, then the rules that decide which galaxies stay.
Code: `galaxybars/preprocess.py`, `galaxybars/quality.py`, `galaxybars/prepare_v3.py`, `galaxybars/visibility.py`.
To recompute: `python -m galaxybars.prepare_v3`, then `... prepare_v3 rules` and `... prepare_v3 resplit`.
"""),
    code(SETUP),
    md("## One galaxy, step by step"),
    code(r'''from galaxybars import quality, prepare_v3
from galaxybars.preprocess import load_raw, background, galaxy_radius, recentre, cutout_v3, make_cutout
from matplotlib.patches import Rectangle
q = pd.read_csv(quality.QUALITY_CSV)
row = next(q[q["name"] == "NGC 3089"].itertuples(index=False))
path, scale = prepare_v3.image_path_and_scale(row)
raw = np.nan_to_num(load_raw(path))
bg, noise = background(raw)                                   # sigma-clipped corners
b = prepare_v3.bounds_px(row, scale)                          # crop radius limits from the RC3 diameter
r = int(np.clip(galaxy_radius(raw, bg, noise, min_r=8), *b))
cy, cx = recentre(raw, bg, r, raw.shape[0] / 2 - 0.5, raw.shape[1] / 2 - 0.5)
lin, ash, r2, crop, snr = cutout_v3(raw, r_bounds=b)
print(f"background {bg:.4f}, noise {noise:.4f}, radius {r} px ({r * scale:.0f}\"), bounds {b}, S/N {snr:.0f}")
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
st = np.arcsinh(np.clip(raw - bg, 0, None) / (3 * noise))
axes[0].imshow(st / st.max(), cmap=UV, origin="lower"); axes[0].add_patch(Rectangle((cx - 1.4 * r, cy - 1.4 * r), 2.8 * r, 2.8 * r, fill=False, ec="gold", lw=1.5))
axes[0].set_title("raw 300 x 300 field + crop")
axes[1].imshow(lin, cmap=UV); axes[1].set_title("linear cutout (bar measurements)")
axes[2].imshow(ash, cmap=UV); axes[2].set_title("asinh cutout (Zoobot)")
for a in axes: a.axis("off")
plt.show()'''),
    md("""
## Why the stretch changed

The 2025 pipeline stretched every image between its 1st and 99th percentile and **cut off the brightest 1% of pixels**.
In a galaxy that is the bar core. The v3 linear cutout keeps it.
"""),
    code(r'''old, _, _ = make_cutout(raw)
yy, xx = np.mgrid[:224, :224]; inner = np.hypot(yy - 112, xx - 112) < 224 * 0.18
print(f"central bar zone flattened: old stretch {np.mean(old[inner] >= 0.999):.1%}, v3 linear {np.mean(lin[inner] >= 0.999):.1%}")
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(old, cmap=UV); axes[0].set_title("2025: 1-99% stretch (core flattened)")
axes[1].imshow(lin ** 0.5, cmap=UV); axes[1].set_title("v3: no top clip (shown with sqrt)")
for a in axes: a.axis("off")
plt.show()'''),
    md("""
## Selection rules

From the original internship report (section 4.2), applied automatically, blind to the bar label, the same for training and test:
edge-on (i > 70°), interacting pairs (merging systems are kept), irregular/dwarf, S0/S0a, poor UV image, galaxy not clearly
detected. There is no size cut. Every dropped galaxy keeps its reason in `data/catalog/quality_v3.csv`.
"""),
    code(r'''drop = q[~q["keep"]].copy()
drop["rule"] = drop["drop_reason"].str.replace(r"\s*\(.*", "", regex=True)
table = pd.crosstab(drop["rule"], drop["source"])
table.loc["KEPT"] = q[q["keep"]]["source"].value_counts()
table'''),
    code(r'''from IPython.display import Image
Image(filename=str(config.ROOT / "figures" / "dropped_examples.png"), width=900)'''),
    md("""
## Split after cleaning

The rules remove classes unevenly (most S0/S0a are catalogue-unbarred), so the 80/20 split is made **after** cleaning,
stratified by survey and class (seed 42). Train and test keep the same class balance.
"""),
    code(r'''k = q[q["keep"]]
display(pd.crosstab([k["source"], k["split"]], k["family"], margins=True))
pd.crosstab([k["source"], k["split"]], k["family"], normalize="index").round(2)'''),
]

NB3 = [
    md("""
# v3 · 3. What the models see: bar measurements and Zoobot embeddings

Two kinds of input for the same 1,085 cutouts:
* **22 bar measurements** (`galaxybars/features.py`): the disc is deprojected, then Fourier amplitudes A1–A4 and the m = 2 phase
  are measured ring by ring, plus the ellipticity / position-angle profile and light concentration. All rotation-invariant.
* **Zoobot embeddings** (`galaxybars/embed.py`): the 640 numbers a ConvNeXt network pretrained on Galaxy Zoo produces for each image,
  averaged over 8 rotations and flips.

To recompute: `python -m galaxybars.prepare_v3` (measurements) and `python -m galaxybars.prepare_v3 embed` (embeddings).
"""),
    code(SETUP),
    md("## A bar in the Fourier profile"),
    code(r'''from galaxybars import features
c = np.load(config.DATA / "cutouts_v3.npz", allow_pickle=True)
names, imgs = list(c["names"]), c["images"]
f = pd.read_csv(config.DATA / "features_v3.csv")
q = pd.read_csv(config.ROOT / "data" / "catalog" / "quality_v3.csv").set_index("name")
from galaxybars.preprocess import load_raw, cutout_v3
from galaxybars import prepare_v3
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
LABEL = {"strong": "strong bar (SB)", "weak": "weak bar (SAB)", "none": "no bar (SA)"}
for (ax_img, ax_prof), gname in zip(axes, ["CGCG 377-039", "NGC 0628"]):   # one barred, one unbarred galaxy of the final sample
    row = next(q.reset_index()[lambda d: d["name"] == gname].itertuples(index=False))
    path, scale = prepare_v3.image_path_and_scale(row)
    lin, ash, *_ = cutout_v3(load_raw(path), r_bounds=prepare_v3.bounds_px(row, scale))
    prof = features.fourier_profile(lin, r_max=100)
    ax_img.imshow(ash, cmap=UV); ax_img.set_title(f"{gname}: {LABEL[q.loc[gname, 'family']]}"); ax_img.axis("off")
    ax_prof.plot(prof[:, 0], prof[:, 2], "o-", color="#7b5cff", label="A2 (bar / oval strength)")
    ax2 = ax_prof.twinx(); ax2.plot(prof[:, 0], np.degrees(prof[:, 5]), ".", color="gray", label="m=2 phase")
    ax_prof.set_xlabel("radius (px of the 224 cutout)"); ax_prof.set_ylabel("A2"); ax2.set_ylabel("phase (deg)")
    ax_prof.legend(loc="upper right")
plt.tight_layout(); plt.show()'''),
    md("""
A bar shows as a peak in A2 with a phase that stays constant over a range of radii. In the UV this signal is weak, because bars
are old stars, and the UV mostly shows young star-forming regions.
"""),
    md("## Do the measurements differ between barred and unbarred galaxies?"),
    code(r'''d = f.merge(q[["family", "split"]], left_on="name", right_index=True)
d = d[d["family"].isin(["strong", "weak", "none"])]
cols = ["v2_A2_max", "v2_e_max_inner", "v2_e_drop", "v2_phase_const_len"]
fig, axes = plt.subplots(1, len(cols), figsize=(15, 3.3))
for ax, col in zip(axes, cols):
    for fam, colr in [("strong", "#ff8c42"), ("weak", "#ffd166"), ("none", "#5ec8ff")]:
        x = d.loc[d["family"] == fam, col].dropna()
        ax.hist(x, bins=30, histtype="step", lw=1.8, color=colr, density=True, label=fam)
    ax.set_title(col.replace("v2_", "")); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()'''),
    md("The distributions overlap almost completely, which is why the measurement-based models stay near chance in the UV."),
    md("## Zoobot embeddings"),
    code(r'''from sklearn.decomposition import PCA
e = np.load(config.DATA / "embeddings_zoobot_v3.npz", allow_pickle=True)
emb = pd.DataFrame(e["X"]); emb["name"] = e["names"]
emb = emb.merge(q[["family", "source"]], left_on="name", right_index=True)
X = emb.drop(columns=["name", "family", "source"]).to_numpy()
pc = PCA(2).fit_transform((X - X.mean(0)) / (X.std(0) + 1e-9))
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for src, colr in [("atlas", "#7b5cff"), ("gz", "#5ec8ff")]:
    m = (emb["source"] == src).to_numpy(); axes[0].scatter(pc[m, 0], pc[m, 1], s=6, alpha=0.6, color=colr, label=src)
for fam, colr in [("strong", "#ff8c42"), ("weak", "#ffd166"), ("none", "#5ec8ff")]:
    m = (emb["family"] == fam).to_numpy(); axes[1].scatter(pc[m, 0], pc[m, 1], s=6, alpha=0.6, color=colr, label=fam)
axes[0].set_title("coloured by survey"); axes[1].set_title("coloured by bar class")
for a in axes: a.legend(); a.set_xlabel("PC 1"); a.set_ylabel("PC 2")
plt.show()'''),
    md("""
The two surveys sit in different parts of the embedding space (Atlas galaxies are large and deep, Galaxy Zoo galaxies small and
shallow), and the surveys have different class mixes (Atlas 78% barred, Galaxy Zoo 56%). A model could learn "which survey" instead of
"which bar class". The evaluation therefore weights every (survey, class) group equally, so that shortcut earns nothing.
"""),
]

NB4 = [
    md("""
# v3 · 4. Evaluation

Training choices use the training set only (cross-validation, thresholds, Zoobot input variant); the two test sets were scored once.
The full grid (4 models × 3 training sets × 2 tasks) is in `reports/eval_v3_clean.md`; recompute with `python -m galaxybars.evaluate_v3`.
This notebook refits the final model (about a minute) and shows its ROC curves, the galaxy-type check and the gallery.
"""),
    code(SETUP),
    md("## The results table"),
    code(r'''rep = json.loads((config.REPORTS_DIR / "eval_v3_clean.json").read_text())
rows = []
for key, r in rep.items():
    task, train, model = key.split("|")
    rows.append(dict(task=task, train=train, model=model, cv_auc=round(r["cv_auc"][0], 3),
                     atlas_auc=round(r["atlas_test"]["auc"], 3), atlas_ci=f"{r['atlas_test']['auc_ci95'][0]:.2f}-{r['atlas_test']['auc_ci95'][1]:.2f}",
                     gz_auc=round(r["gz_test"]["auc"], 3)))
res = pd.DataFrame(rows)
res[res["train"] == "atlas+gz"]'''),
    md("## Refit the final model and draw ROC curves"),
    code(r'''from sklearn.base import clone
from sklearn.metrics import roc_curve, roc_auc_score
from galaxybars import evaluate_v3 as E
df = E.load()
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, (task, mname) in zip(axes, [("bar", "zoobot_lr"), ("strong_vs_none", "zoobot_raw_lr")]):
    d = df[df["family"].isin(E.TASKS[task])].copy(); d["y"] = (d["family"] != "none").astype(int)
    tr = d[d["split"] == "train"]
    pre, model = E.models()[mname]
    cols = [c for c in d.columns if c.startswith(pre) and c[1:].isdigit()]
    fit = E.fit_w(clone(model), tr[cols].to_numpy(float), tr["y"].to_numpy(), E.weights(tr))
    for src, colr in [("atlas", "#7b5cff"), ("gz", "#5ec8ff")]:
        te = d[(d["split"] == "test") & (d["source"] == src)]
        p = fit.predict_proba(te[cols].to_numpy(float))[:, 1]
        fpr, tpr, _ = roc_curve(te["y"], p)
        ax.plot(fpr, tpr, color=colr, lw=2, label=f"{src} test (n={len(te)}): AUC {roc_auc_score(te['y'], p):.2f}")
    ax.plot([0, 1], [0, 1], "--", color="gray"); ax.set_title(f"{task}: Zoobot + logistic regression")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate"); ax.legend(loc="lower right")
plt.tight_layout(); plt.show()'''),
    md("""
## Is it just galaxy type?

The 2025 classifier mostly learned galaxy type. Here: how well does the catalogue type (T) alone predict "barred" on the same test set,
and how well does Zoobot do within galaxies of similar type?
"""),
    code(r'''from sklearn.linear_model import LogisticRegression
from galaxybars.catalog import load_galaxies
t = pd.to_numeric(load_galaxies().set_index("name")["t_type"], errors="coerce")
d = df[df["family"].isin(E.TASKS["bar"])].copy(); d["y"] = (d["family"] != "none").astype(int); d["T"] = d["name"].map(t)
a = d[(d["source"] == "atlas") & d["T"].notna()]
tr, te = a[a["split"] == "train"], a[a["split"] == "test"]
lr = LogisticRegression().fit(np.c_[tr["T"], tr["T"] ** 2], tr["y"])
print(f"T-type alone, Atlas test: AUC {roc_auc_score(te['y'], lr.predict_proba(np.c_[te['T'], te['T'] ** 2])[:, 1]):.2f}")
pre, model = E.models()["zoobot_lr"]
cols = [c for c in d.columns if c.startswith(pre) and c[1:].isdigit()]
trall = d[d["split"] == "train"]
fit = E.fit_w(clone(model), trall[cols].to_numpy(float), trall["y"].to_numpy(), E.weights(trall))
te = te.assign(p=fit.predict_proba(te[cols].to_numpy(float))[:, 1])
for lo, hi in [(1, 3.5), (3.5, 10)]:
    x = te[(te["T"] >= lo) & (te["T"] < hi)]
    print(f"Zoobot within T {lo}-{hi}: AUC {roc_auc_score(x['y'], x['p']):.2f} (n={len(x)}, unbarred {(x['y'] == 0).sum()})")'''),
    md("Part of the score can come from galaxy type, but within similar types Zoobot still separates barred from unbarred."),
    md("## The final sample"),
    code(r'''from IPython.display import Image
display(Image(filename=str(config.ROOT / "figures" / "results_auc.png"), width=800))
Image(filename=str(config.ROOT / "figures" / "gallery_final_sample.png"), width=950)'''),
    md("""
**Summary.** On 1,085 rule-selected galaxies imaged only in GALEX near-UV, Zoobot embeddings detect bars with AUC 0.70 (barred vs
unbarred) and 0.86 (strong bar vs no bar) on the Atlas test set, and a model trained only on Galaxy Zoo labels transfers to the Atlas
catalogue labels. Hand-made bar measurements stay near chance in the UV. Limits: a small Atlas test set (62), small Galaxy Zoo galaxies
close to GALEX's resolution, and Zoobot's pretraining on Galaxy Zoo.
"""),
]

NOTEBOOKS = {"v3_01_data.ipynb": NB1, "v3_02_preprocessing.ipynb": NB2,
             "v3_03_features_embeddings.ipynb": NB3, "v3_04_evaluation.ipynb": NB4}


def write():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook(cells=cells)
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, OUT / name)
    print("written:", ", ".join(NOTEBOOKS))


def run(kernel="python3"):
    from nbclient import NotebookClient
    for name in NOTEBOOKS:
        nb = nbf.read(OUT / name, as_version=4)
        NotebookClient(nb, timeout=1800, kernel_name=kernel, resources={"metadata": {"path": str(OUT)}}).execute()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, OUT / name)
        print("ran", name, flush=True)


if __name__ == "__main__":
    write()
    if "--run" in sys.argv:
        run(sys.argv[sys.argv.index("--kernel") + 1] if "--kernel" in sys.argv else "python3")
