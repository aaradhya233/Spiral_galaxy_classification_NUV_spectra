# Galaxy Bar Classification from GALEX NUV Images — ISRO Space Astronomy Group

Research project completed during an internship at the Space Astronomy Group (SAG), URSC-ISRO (Oct–Nov 2025).

**Task:** decide whether a spiral galaxy is **barred** or **unbarred** from its GALEX near-ultraviolet (NUV) image, using automatic galaxy detection, morphological feature extraction and classical machine-learning classifiers.

---

## In one minute

- **Data:** 584 spiral galaxies imaged by NASA's GALEX satellite in the near-ultraviolet. Labels (barred / unbarred) come from the NED / HyperLEDA morphological types.
- **Pipeline:** download images → find and crop each galaxy automatically (works on 96.4% of images) → measure 22 numbers describing its shape and light → train classifiers.
- **Best result:** Random Forest V5, **70.1% accuracy, AUC ≈ 0.77** on 117 held-out test galaxies.
- **Main finding:** features measured only in the **centre** of the galaxy, where bars live, matter more than whole-galaxy measures. They raised the recall for unbarred galaxies from 43.8% to 68.8% (+25 percentage points).

### What the classifier gets right and wrong (best model, V5)

Each grid shows four real test galaxies with the true label, the prediction and the model's confidence.

| Correct: unbarred (true negative) | Correct: barred (true positive) |
|---|---|
| ![V5 true negatives](results/RF_version5_results/rf_v5_true_negative.png) | ![V5 true positives](results/RF_version5_results/rf_v5_true_positive.png) |
| **Mistake: unbarred called barred (false positive)** | **Mistake: barred called unbarred (false negative)** |
| ![V5 false positives](results/RF_version5_results/rf_v5_false_positive.png) | ![V5 false negatives](results/RF_version5_results/rf_v5_false_negative.png) |

Several mistakes are edge-on or very compact galaxies, where a bar is hard to see even by eye.

---

## Repository Structure

```
├── notebooks/
│   ├── 00_download_galex_images.ipynb     — download GALEX NUV FITS images from NASA SkyView
│   ├── 01_testtrainsplit.ipynb            — stratified 80/20 split of 584 FITS files
│   ├── 02_testtrainlabel.ipynb            — morphological type string → binary label
│   ├── 03_preprocess.ipynb                — normalisation + 8× augmentation
│   ├── 04_cropped.ipynb                   — adaptive galaxy cutout + resize to 224×224
│   ├── 05_FeatureExtraction.ipynb         — 22 morphological features (train + test)
│   ├── 06_SVM.ipynb                       — RBF-SVM classifier (Track A)
│   ├── 06b_centre_focused_features.ipynb  — centre-focused bar features (Track B, V5 only)
│   ├── 07_ForestClassify.ipynb            — Random Forest V1–V5
│   └── 08_confusionmatriximages.ipynb     — visual TP/TN/FP/FN galaxy grids
│
├── results/
│   ├── automatic_galaxy_detection_&_cropping/   — examples of automatic cropping
│   ├── normalization_techniques_comparison/     — normalisation methods compared
│   ├── RF_version1_results/ … RF_version5_results/
│   │     rf_vN_true_positive.png, rf_vN_true_negative.png,
│   │     rf_vN_false_positive.png, rf_vN_false_negative.png, predictions CSV
│   └── SVM_results/
│
├── README.md
├── requirements.txt
└── LICENSE
```

The label and feature CSV files (`trainlabel.csv`, `testlabel.csv`, `galaxy_features_*.csv`, `*_galaxy_features_improved.csv`) are **generated** by the notebooks; they are not stored in the repository. The FITS images are not included because of their size (see *Data* below).

Every notebook starts with a short note saying what it does, what it reads and what it writes.

---

## How to Run

> Steps 0–4 are shared. After that the pipeline splits into two tracks. Run **Track A** for RF V1–V4 and SVM, **Track B** for RF V5 (best model).

### Shared Steps (run first, always)

| Step | Notebook | What it does |
|------|----------|-------------|
| 0 | `00_download_galex_images` | Automates GALEX NUV FITS downloads from NASA SkyView using a coordinates CSV. Requires ChromeDriver. Produces a `fits/` folder. |
| 1 | `01_testtrainsplit` | Splits 584 FITS files 80/20 stratified (random_state=42). Produces `train/`, `test/`, `train.csv`, `test.csv`. |
| 2 | `02_testtrainlabel` | Parses NED morphological type strings (SB/SAB → 1, SA → 0). Produces `trainlabel.csv`, `testlabel.csv`. |
| 3 | `03_preprocess` | Min-max normalisation (1–99th percentile clip), then 8× augmentation per image (4 rotations × horizontal flip). |
| 4 | `04_cropped` | Detects galaxy extent via radial flux profile + background sigma-clipping, cuts out the galaxy and resizes to 224×224 with OpenCV. 96.4% success rate on the full dataset. |

### Track A — RF V1 to V4 and SVM

| Step | Notebook | What it does |
|------|----------|-------------|
| 5 | `05_FeatureExtraction` | Extracts 22 morphological features per galaxy. **Cell 1** on `train/` → `galaxy_features_train.csv`; **Cell 2** on `test/` → `galaxy_features_test.csv`. |
| 6 | `06_SVM` | RBF-SVM with GridSearchCV over C and gamma, plus permutation feature importance. |
| 7 | `07_ForestClassify` | Random Forest V1–V4, one per cell: **Cell 1** = V1 (baseline), **Cell 2** = V2 (reweighted features), **Cell 3** = V3 (enhanced RF), **Cell 4** = V4 (32 features including engineered combinations, tuned hyperparameters). |

### Track B — RF V5 ★ Best Model

| Step | Notebook | What it does |
|------|----------|-------------|
| 5 | `05_FeatureExtraction` | Same as Track A, if not already done. |
| 6 | `06b_centre_focused_features` | Extracts centre-focused bar features from the inner 30–40% of the galactic radius, where bars actually exist. **Run Cell 2 only** (Cell 1 is an earlier, superseded attempt). |
| 7 | `07_ForestClassify` | **Run Cell 0 only** ("CENTER-FOCUSED BAR DETECTION"). |

### After either track

| Step | Notebook | What it does |
|------|----------|-------------|
| 8 | `08_confusionmatriximages` | Loads the FITS files for each prediction category (TP/TN/FP/FN) and makes the 2×2 galaxy grids shown above. Point it at the predictions CSV from the model you ran. |

---

## Features Extracted (22 base features)

**Standard morphology:** DA, DV, Asymmetry (90°/180°), Clumpiness, Concentration, R50, R90, Gini, Ellipticity, Petrosian Radius

**Bar-specific:** Bar-Bulge Ratio (central elongation), Bar Fourier Strength (m=2 azimuthal mode), Central Concentration, Spiral Arm Strength, Angular Momentum Proxy

**Unbarred-specific:** Nuclear Concentration Ratio, Spiral Symmetry Score, Bar Ansae Test, Edge-On Indicator

**Derived:** Radial Profile Ratio (R90/R50), Effective Radius

RF V4 adds engineered combinations of these (32 features in total). RF V5 uses the centre-focused features from `06b`.

---

## Results Summary

| Model | Accuracy | Unbarred Recall | Barred Recall | AUC-ROC |
|-------|----------|-----------------|---------------|---------|
| SVM (RBF) | 56.41% | 39.58% | 68.12% | 0.583 |
| RF Version 1 — Baseline | 60.68% | 43.75% | 72.46% | ~0.648 |
| RF Version 2 — Reweighted features | 64.96% | 45.83% | 78.26% | ~0.677 |
| RF Version 3 — Enhanced RF | 64.10% | 47.92% | 75.36% | ~0.663 |
| RF Version 4 — 32 engineered features | 68.38% | 54.17% | 78.26% | ~0.681 |
| **RF Version 5 — Centre-focused ★** | **70.09%** | **68.75%** | **71.01%** | **~0.77** |

**Key finding:** adding unbarred-specific features (Nuclear Concentration Ratio, Bar Ansae Test, Spiral Symmetry Score) that target the central region improved minority-class (unbarred) recall by **25 percentage points** from baseline to final model, while barred recall stayed similar.

**Top 3 discriminative features (permutation importance, V5):**
1. Nuclear Concentration Ratio — 9.32%
2. Gini Coefficient — 8.88%
3. Bar Ansae Test — 8.59%

**How the models were evaluated:** hyperparameters were tuned with stratified k-fold cross-validation on the training set only. All scores above are on the same held-out test set of 117 galaxies. Because the five Random Forest versions were developed one after another and compared on that test set, the V5 score may be slightly optimistic; a fresh test sample would confirm it.

---

## Data

- **Images:** 584 GALEX NUV FITS images from NASA SkyView / MAST (not included due to file size)
- **Download:** use `00_download_galex_images.ipynb` with your own `coordinates.csv`, or fetch directly from [mast.stsci.edu](https://mast.stsci.edu)
- **Labels:** derived from NED / HyperLEDA morphological type strings
- **Split:** 467 training / 117 test (stratified, random_state=42)
- **Class distribution:** Barred 53.9% / Unbarred 45.7% / Unknown type string 0.4%

---

## Stack

Python 3.11, Astropy, Scikit-learn, Scikit-image, OpenCV, SciPy, NumPy, Matplotlib, Seaborn, Pandas, Selenium

---

## Author

**Aaradhya Sahu**
Internship: Space Astronomy Group, URSC-ISRO
GitHub: [github.com/aaradhya233](https://github.com/aaradhya233)
