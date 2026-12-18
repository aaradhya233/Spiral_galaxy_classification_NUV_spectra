"""README figures for v3: sample gallery, pipeline steps, dropped examples, results chart.
Galaxies are picked at random with a fixed seed (not hand-picked), so the figures show the data as it is.
Usage: python tools/make_figures.py   -> figures/*.png
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from galaxybars import config, prepare_v3, quality  # noqa: E402
from galaxybars.preprocess import background, galaxy_radius, load_raw, recentre  # noqa: E402

OUT = config.ROOT / "figures"
UV = LinearSegmentedColormap.from_list("uv", ["#000000", "#140a3a", "#3b1f8f", "#7b5cff", "#c9bbff", "#ffffff"])
BG = "#0b0b12"
FAMILY = {"strong": ("Strong bar (SB)", "#ff8c42"), "weak": ("Weak bar (SAB)", "#ffd166"), "none": ("No bar (SA)", "#5ec8ff")}
SEED = 7


def cutouts():
    c = np.load(config.DATA / "cutouts_v3.npz", allow_pickle=True)
    names, imgs = c["names"], c["images"]
    return {n: imgs[i] for i, n in enumerate(names)}


def short(name):
    return name.replace("gz_8000_", "GZ ").replace("gz_8001_", "GZ ")


def gallery(q, imgs):
    a = q[q["keep"] & (q["source"] == "atlas")]
    ncol, nrow = 8, 2
    fig = plt.figure(figsize=(16, 13.2), facecolor=BG)
    for k, fam in enumerate(["strong", "weak", "none"]):
        title, colour = FAMILY[fam]
        pick = a[a["family"] == fam].sample(ncol * nrow, random_state=SEED)
        top = 1 - k * 0.325
        fig.text(0.012, top - 0.018, title, color=colour, fontsize=17, fontweight="bold", va="top")
        fig.text(0.985, top - 0.02, f"{(a['family'] == fam).sum()} galaxies in the final Atlas sample",
                 color="#9a9ab0", fontsize=11, va="top", ha="right")
        for i, n in enumerate(pick["name"]):
            r, c = divmod(i, ncol)
            ax = fig.add_axes([0.012 + c * 0.1225, top - 0.05 - (r + 1) * 0.135, 0.118, 0.13])
            ax.imshow(imgs[n], cmap=UV, vmin=0, vmax=1, interpolation="lanczos")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(colour), s.set_linewidth(1.6)
            ax.text(0.04, 0.95, n, transform=ax.transAxes, color="white", fontsize=8.5, va="top",
                    bbox=dict(facecolor="black", alpha=0.45, pad=1.5, lw=0))
    fig.text(0.5, 0.004, "GALEX near-UV in false colour (one brightness channel), asinh stretch. 16 galaxies per class drawn at random (seed 7) from the "
             "1,085-galaxy v3 sample; bar class from the RC3 catalogue.", color="#9a9ab0", fontsize=10, ha="center")
    fig.savefig(OUT / "gallery_final_sample.png", dpi=110, facecolor=BG)
    plt.close(fig)


def pipeline(q, imgs):
    a = q[q["keep"] & (q["source"] == "atlas") & ~q["needs_wide_field"]].sample(3, random_state=SEED)
    g = q[q["keep"] & (q["source"] == "gz")].sample(1, random_state=SEED)
    rows = pd.concat([a, g])
    fig, axes = plt.subplots(len(rows), 2, figsize=(8.6, 4.15 * len(rows)), facecolor=BG,
                             gridspec_kw=dict(width_ratios=[1, 1], wspace=0.05, hspace=0.18))
    for (row, (ax1, ax2)) in zip(rows.itertuples(index=False), axes):
        path, scale = prepare_v3.image_path_and_scale(row)
        raw = np.nan_to_num(load_raw(path))
        bgv, noise = background(raw)
        b = prepare_v3.bounds_px(row, scale)
        r = galaxy_radius(raw, bgv, noise, min_r=8)
        r = int(np.clip(r, *b)) if b else r
        cy, cx = recentre(raw, bgv, r, raw.shape[0] / 2 - 0.5, raw.shape[1] / 2 - 0.5)
        st = np.arcsinh(np.clip(raw - bgv, 0, None) / (3 * noise))
        ax1.imshow(st / st.max(), cmap=UV, origin="lower")
        h = 1.4 * r
        ax1.add_patch(Rectangle((cx - h, cy - h), 2 * h, 2 * h, fill=False, ec="#ffd166", lw=1.6))
        ax1.set_title(f"{short(row.name)}: GALEX field {raw.shape[0] * scale / 60:.1f}' (300 px)", color="white", fontsize=10)
        ax2.imshow(imgs[row.name], cmap=UV, vmin=0, vmax=1, interpolation="lanczos")
        ax2.set_title("centred cutout, 224 x 224, ready for the model", color="white", fontsize=10)
        for ax in (ax1, ax2):
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#333344")
    fig.suptitle("From raw GALEX image to model input (false colour)", color="white", fontsize=15, y=0.915)
    fig.savefig(OUT / "pipeline_steps.png", dpi=100, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def dropped(q):
    """Examples of each drop rule (raw image around the catalogue position, same stretch)."""
    groups = [("edge-on", "Edge-on (i > 70 deg)"), ("interacting", "Interacting: separate companion"),
              ("S0/S0a", "S0/S0a: smooth in UV"), ("noise", "Noise: peak < 10 sigma"),
              ("poor NUV image (S/N", "Poor UV image (S/N < 20)")]
    ncol = 6
    fig, axes = plt.subplots(len(groups), ncol, figsize=(13, 2.35 * len(groups)), facecolor=BG,
                             gridspec_kw=dict(wspace=0.04, hspace=0.3))
    for (key, title), row_axes in zip(groups, axes):
        sel = q[q["drop_reason"].fillna("").str.startswith(key)]
        has_img = np.array([prepare_v3.image_path_and_scale(r)[0].exists() for r in sel.itertuples(index=False)])
        pick = sel[has_img].sample(min(ncol, int(has_img.sum())), random_state=SEED)
        row_axes[0].set_title(f"{title}   ({len(sel)} dropped)", color="#ff8c8c", fontsize=11, loc="left", x=0)
        for ax, row in zip(row_axes, pick.itertuples(index=False)):
            path, scale = prepare_v3.image_path_and_scale(row)
            if path.exists():
                raw = np.nan_to_num(load_raw(path))
                bgv, noise = background(raw)
                R = row.size_R_arcsec / scale if np.isfinite(row.size_R_arcsec) else 60
                h = int(np.clip(1.6 * R, 20, 150))
                c = raw.shape[0] // 2
                sub = np.clip(raw[c - h:c + h, c - h:c + h] - bgv, 0, None)
                st = np.arcsinh(sub / (3 * max(noise, 1e-9)))
                ax.imshow(st / (st.max() + 1e-9), cmap=UV, origin="lower")
            ax.text(0.04, 0.95, short(row.name), transform=ax.transAxes, color="white", fontsize=7.5, va="top")
        for ax in row_axes:
            ax.set_facecolor("black")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#552233")
    fig.suptitle("What the selection rules removed (random examples, false colour, same stretch)", color="white", fontsize=14, y=0.93)
    fig.savefig(OUT / "dropped_examples.png", dpi=100, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def results():
    v3 = json.loads((config.REPORTS_DIR / "eval_v3_clean.json").read_text())
    old = json.loads((config.REPORTS_DIR / "eval_bar_first_run.json").read_text())
    rows = [
        ("Original V5 forest, as published\n(unknown types counted as unbarred;\nbest of 5 versions picked on the test set)", 0.77, None, "#888899"),
        ("Original V5 features, honest rerun\n(clean SA/SAB/SB labels, 107-galaxy test)", old["v5_rf"]["test"]["auc"], old["v5_rf"]["test_ci95"]["auc"], "#b0b0c0"),
        ("v3: bar-physics features\n(1,085 galaxies)", v3["bar|atlas+gz|v2_rf"]["atlas_test"]["auc"], v3["bar|atlas+gz|v2_rf"]["atlas_test"]["auc_ci95"], "#5ec8ff"),
        ("v3 final: Zoobot embeddings\nbarred vs unbarred", v3["bar|atlas+gz|zoobot_lr"]["atlas_test"]["auc"], v3["bar|atlas+gz|zoobot_lr"]["atlas_test"]["auc_ci95"], "#7b5cff"),
        ("v3 final: Zoobot embeddings\nstrong bar vs no bar", v3["strong_vs_none|atlas+gz|zoobot_raw_lr"]["atlas_test"]["auc"], v3["strong_vs_none|atlas+gz|zoobot_raw_lr"]["atlas_test"]["auc_ci95"], "#c9bbff"),
    ]
    fig, ax = plt.subplots(figsize=(11, 5.4), facecolor="white")
    for i, (lab, auc, ci, col) in enumerate(rows):
        y = len(rows) - 1 - i
        if ci:
            ax.plot(ci, [y, y], color=col, lw=6, alpha=0.45, solid_capstyle="round")
        ax.plot(auc, y, "o", color=col, ms=11, mec="black", mew=0.8)
        ax.text(auc, y + 0.28, f"{auc:.2f}", ha="center", fontsize=10)
    ax.axvline(0.5, color="#cc3333", ls="--", lw=1)
    ax.text(0.505, -0.6, "coin flip", color="#cc3333", fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9.5)
    ax.set_xlim(0.25, 1.0)
    ax.set_ylim(-0.8, len(rows) - 0.4)
    ax.set_xlabel("AUC on the held-out Atlas test set (bars = 95% bootstrap interval)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("How well can a bar be seen in GALEX near-UV?", fontsize=13, loc="left")
    fig.subplots_adjust(left=0.33, right=0.97, top=0.9, bottom=0.12)
    fig.savefig(OUT / "results_auc.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    q = pd.read_csv(quality.QUALITY_CSV)
    imgs = cutouts()
    gallery(q, imgs)
    pipeline(q, imgs)
    dropped(q)
    results()
    print("figures ->", OUT)
