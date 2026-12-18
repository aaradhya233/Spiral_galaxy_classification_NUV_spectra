# Can a galactic bar be seen in ultraviolet light?

Barred vs unbarred spiral galaxies from GALEX near-UV images. The project started during an internship at the Space Astronomy Group, URSC-ISRO (Oct–Nov 2025) and was rebuilt in December 2026 with a cleaner sample, a bigger training set and an honest evaluation.

It compares two independent sources of bar labels, **GALEX Atlas** (catalogue types from RC3) **versus Galaxy Zoo DESI** (volunteer votes), on the same kind of image: every galaxy, from both sources, is seen only through its **GALEX near-UV** image, cut out and processed by one pipeline.

![Final sample: strong bar, weak bar and no bar galaxies in GALEX near-UV](figures/gallery_final_sample.png)

*GALEX near-UV images have a single brightness channel; the violet is false colour for display. The models see only brightness.*

## In one minute

- **Question:** bars are made of old stars, which are faint in the ultraviolet. Can a model still tell barred from unbarred spirals using GALEX near-UV images alone?
- **Data:** 1,085 galaxies: 308 from the GALEX Ultraviolet Atlas of Nearby Galaxies (bar class from the RC3 catalogue: SB / SAB / SA) and 777 from Galaxy Zoo DESI (bar class from volunteer votes). Every image is GALEX NUV.
- **Answer:** yes, partly. Pretrained galaxy-morphology embeddings (Zoobot) separate barred from unbarred Atlas galaxies with **AUC 0.70** [0.53–0.84] and strong bars from no bars with **AUC 0.86** [0.74–0.96]. Hand-made bar measurements (Fourier amplitudes, ellipticity profiles) stay close to chance in the UV.
- **The signal transfers:** a model trained only on Galaxy Zoo volunteer labels scores AUC 0.80 on the Atlas test set, whose labels come from a different catalogue.
- **Limit:** most Galaxy Zoo galaxies are only a few arcseconds across, close to GALEX's 5″ resolution. Their bars are hard to detect in the UV (AUC 0.54 on the Galaxy Zoo test set).

![Results](figures/results_auc.png)

## What changed since the 2025 version

The original pipeline reproduces from the public images (70.9% test accuracy vs 70.1% published). Re-checking it showed that the 70% was optimistic:

1. **Labels.** 154 of the 261 "unbarred" galaxies had no bar information in their catalogue type at all (types like Sb, Scd). The classifier mostly learned galaxy type: on galaxies with explicit SA / SAB / SB types its features score AUC 0.51.
2. **Test set used for choices.** Five model versions and the decision threshold were compared on the same 117 test galaxies.
3. **Image stretch.** The 1st–99th percentile normalisation flattened the brightest 1% of pixels, which is about 8% of the central bar region.

The rebuild fixes these and adds a second, independent label source.

## Pipeline

![From raw GALEX image to model input](figures/pipeline_steps.png)

1. **Images:** GALEX GR6/7 NUV cutouts from the CDS hips2fits service, 300 × 300 pixels at 1.5″ (the same grid NASA SkyView gives, about 2 s per galaxy instead of 1 min). Checked against SkyView on all 690 Atlas galaxies: same flux (ratio 0.99–1.04), feature agreement Spearman 0.85–0.97. Galaxies larger than the 7.5′ field get a wider field.
2. **Crop:** background from sigma-clipped image corners, galaxy found by the original detection method, crop radius bounded by the catalogue size (RC3 D25 for Atlas, optical half-light radius for Galaxy Zoo), re-centred on the galaxy's light, resized to 224 × 224.
3. **Stretch:** background-subtracted with no top clip for the bar measurements; asinh stretch for Zoobot.
4. **Model inputs:** Zoobot ConvNeXt-nano embeddings (averaged over 8 rotations and flips) and 22 deprojected bar measurements (Fourier A2 and phase ring by ring, ellipticity and position-angle profile).
5. **Classifier:** logistic regression on the embeddings, random forest on the measurements. Training galaxies are weighted so each survey contributes equal barred and unbarred weight, so the model gains nothing from recognising which survey an image came from.

## Sample selection

Every rule is fixed in advance, ignores the bar label, and treats training and test galaxies the same. Each dropped galaxy is listed with its reason in [`data/catalog/quality_v3.csv`](data/catalog/quality_v3.csv). The rules follow the original internship report (section 4.2):

| Rule | Atlas | Galaxy Zoo |
|---|---|---|
| Start: explicit SA / SAB / SB type; confident volunteer bar vote (≥ 10 votes), half-light radius ≥ 3″ | 534 | 1,215 |
| No GALEX NUV image | – | −117 |
| Edge-on, inclination > 70° (axis ratio < 0.39) | −96 | −21 |
| Interacting pair: a separate companion galaxy (merging systems are kept) | −30 | −41 |
| Irregular or dwarf | −24 | – |
| Poor UV image: S/N < 20, no detection or empty crop | – | −175 |
| Galaxy not clearly there: smoothed peak < 10σ | −1 | −84 |
| S0 / S0a: old-star discs appear as a smooth haze in the UV | −75 | – |
| **Final sample** | **308** | **777** |

There is no size cut: small galaxies stay in.

![What the selection rules removed](figures/dropped_examples.png)

## Evaluation

- **Split:** 80 / 20, stratified by survey and bar class (seed 42), made after cleaning so both sets keep the same class balance. Atlas: 246 train / 62 test. Galaxy Zoo: 622 / 155.
- **Two exams:** the Atlas test set (catalogue labels) and the Galaxy Zoo test set (volunteer labels). No choice was made on either.
- **Choices made on training data only:** cross-validation (5-fold × 2), decision thresholds from out-of-fold predictions of the same survey, Zoobot input variant chosen by cross-validation.
- **Scores:** AUC with 95% bootstrap intervals. Plain accuracy is not used as a headline, because the classes are unbalanced: on the Atlas test set, "always barred" would already score 77%.

Full table: [`reports/eval_v3_clean.md`](reports/eval_v3_clean.md). Main rows (AUC on the Atlas test set; Galaxy Zoo test in brackets):

| Model | Barred vs unbarred | Strong bar vs no bar |
|---|---|---|
| Original V5 features + random forest | 0.56 (0.54) | 0.68 (0.57) |
| Deprojected bar measurements + random forest | 0.52 (0.50) | 0.73 (0.61) |
| **Zoobot embeddings + logistic regression** | **0.70 (0.54)** | **0.86 (0.67)** |

**Galaxy type check.** Catalogue galaxy type alone predicts "barred" with AUC 0.62 on the Atlas test set, so part of any score can come from type. Within galaxies of similar type, Zoobot still scores 0.66–0.89, so it picks up more than type.

## Limitations

- **Small Atlas test set:** 62 galaxies, 14 unbarred. The intervals are wide; cross-validation on the 246 training galaxies (Zoobot AUC 0.74–0.76) is the steadier number.
- **Zoobot was pretrained on Galaxy Zoo DESI volunteer answers** for optical images, so its Galaxy Zoo test score may be slightly optimistic. The Atlas test set is the fair exam.
- **Galaxy Zoo galaxies are small** (median half-light radius 2.5″ vs GALEX's 5.3″ resolution) and mostly have shallow all-sky exposures.
- **The S0 / S0a rule also removes a few early types that do show a ring in the UV,** and one galaxy with a touching neighbour (UGC 00910) passes the companion rule.

## Notebooks: the whole work, step by step

Four notebooks in [`notebooks/v3/`](notebooks/v3) walk through v3 with all outputs saved. Each runs top to bottom, calls the
`galaxybars` package and reads the files the pipeline saved, so nothing is recomputed for hours:

| Notebook | What it shows |
|---|---|
| [`v3_01_data`](notebooks/v3/v3_01_data.ipynb) | the two catalogues, galaxy sizes vs GALEX resolution, the image source and its check against SkyView |
| [`v3_02_preprocessing`](notebooks/v3/v3_02_preprocessing.ipynb) | one galaxy from raw image to cutout, why the stretch changed, the selection rules, the split |
| [`v3_03_features_embeddings`](notebooks/v3/v3_03_features_embeddings.ipynb) | a bar in the Fourier profile, bar measurements per class, the Zoobot embedding map |
| [`v3_04_evaluation`](notebooks/v3/v3_04_evaluation.ipynb) | results table, ROC curves of the final model, the galaxy-type check, the gallery |

## How to run

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
$env:GALAXYBARS_DATA = "D:\galaxybars_data"   # where images and intermediate files go

python -m galaxybars.gz select           # Galaxy Zoo DESI sample (needs the GZD-8 catalogues from Zenodo 8360385)
python -m galaxybars.gz fetch            # GALEX NUV cutouts for Galaxy Zoo galaxies
python tools\check_hips.py               # Atlas cutouts + check against SkyView
python -m galaxybars.prepare_v3          # selection rules, crops, features
python -m galaxybars.prepare_v3 rules    # image-based rules (noise, companions, S0)
python -m galaxybars.prepare_v3 resplit  # stratified 80/20 split after cleaning
python -m galaxybars.prepare_v3 embed    # Zoobot embeddings
python -m galaxybars.evaluate_v3         # results -> reports/eval_v3_clean.md
python tools\make_figures.py             # figures in this README
python tools\build_notebooks.py --run    # the four v3 notebooks
```

The RC3 catalogue (VizieR VII/155) is read from `GALAXYBARS_DATA/rc3.tsv`. A full run takes about an hour on a laptop CPU.

## Repository structure

```
├── galaxybars/                        the v3 pipeline as a Python package
│   ├── config.py                      paths and constants (data folder from GALAXYBARS_DATA)
│   ├── catalog.py                     GALEX Atlas table, bar class from the morphological type, split
│   ├── gz.py                          Galaxy Zoo DESI sample: volunteer votes, sizes, fetching
│   ├── hips.py                        GALEX NUV cutouts from the CDS hips2fits service
│   ├── download.py, images.py         SkyView download and SkyView-identical resampling (used for the checks)
│   ├── preprocess.py                  background, galaxy detection, crop, re-centring, linear and asinh stretch
│   ├── quality.py                     catalogue selection rules (edge-on, interacting pairs, irregular, S0)
│   ├── visibility.py                  image measurements for the noise and companion rules
│   ├── prepare_v3.py                  v3 preprocessing: rules, crops, features, re-split, Zoobot embeddings
│   ├── features.py                    22 deprojected bar measurements (Fourier A1–A4, phase, ellipticity profile)
│   ├── features_v1.py                 the original 2025 features (baseline)
│   ├── embed.py                       Zoobot ConvNeXt-nano embeddings, 8 rotations and flips averaged
│   ├── evaluate_v3.py                 v3 evaluation: weights, thresholds, cross-validation, bootstrap intervals
│   └── prepare.py, evaluate.py, select_features.py   v2 steps on the SkyView images (kept for the record)
│
├── notebooks/
│   ├── v3/                            the v3 walk-through, outputs saved
│   │   ├── v3_01_data.ipynb           catalogues, image source, check against SkyView
│   │   ├── v3_02_preprocessing.ipynb  raw image to cutout, stretch, selection rules, split
│   │   ├── v3_03_features_embeddings.ipynb   bar measurements and Zoobot embeddings
│   │   └── v3_04_evaluation.ipynb     results, ROC curves, galaxy-type check, gallery
│   ├── 00_download_galex_images.ipynb … 08_confusionmatriximages.ipynb
│   │                                  the original 2025 internship notebooks (baseline, unchanged)
│
├── data/catalog/
│   ├── galex_atlas.csv                GALEX Atlas table from MAST (1,034 galaxies)
│   ├── galaxies.csv                   Atlas galaxies with bar class and the v2 split
│   ├── gz_galaxies.csv                Galaxy Zoo DESI sample (1,215 galaxies) with vote fractions
│   └── quality_v3.csv                 every galaxy: kept or dropped, the reason, final split
│
├── reports/
│   ├── eval_v3_clean.md / .json       final v3 results (all models, training sets and tasks)
│   ├── check_hips.json                hips2fits vs SkyView comparison
│   └── eval_*, features_*             earlier v2 / v3 runs and feature-selection reports
│
├── figures/                           README figures (gallery, pipeline, dropped examples, results)
├── tools/
│   ├── check_hips.py                  fetch Atlas images from hips2fits and compare with SkyView
│   ├── make_figures.py                README figures
│   ├── build_notebooks.py             writes and runs the four v3 notebooks
│   └── original_rerun/                rerun of the original 2025 pipeline and the label audit
│
├── results/                           the original 2025 results: RF V1–V5 and SVM galaxy grids, cropping examples
├── PROGRESS_v2.md                     working notes: every check, finding and decision
├── requirements.txt
└── LICENSE
```

Images, cutouts and embeddings are not stored in the repository (size). They are rebuilt by the commands above into the
folder given by `GALAXYBARS_DATA`.

## The original 2025 version (baseline)

The internship pipeline is kept unchanged in `notebooks/` (download, split, labels, preprocessing, cropping, 22 features, SVM and random forest V1–V5, confusion-matrix galaxy grids). Results as published on its 117-galaxy test set:

| Model | Accuracy | Unbarred recall | Barred recall | AUC |
|---|---|---|---|---|
| SVM (RBF) | 56.4% | 39.6% | 68.1% | 0.58 |
| Random forest V1 | 60.7% | 43.8% | 72.5% | ~0.65 |
| Random forest V5, centre-focused features | 70.1% | 68.8% | 71.0% | ~0.77 |

See *What changed since the 2025 version* for why these numbers are optimistic.

## Data and credits

GALEX data from NASA MAST and the CDS hips2fits service. GALEX Ultraviolet Atlas of Nearby Galaxies (Gil de Paz et al. 2007). RC3 (de Vaucouleurs et al. 1991) via VizieR. Galaxy Zoo DESI (Walmsley et al. 2023). Zoobot (Walmsley et al. 2023).

## Author

**Aaradhya Sahu** · internship at the Space Astronomy Group, URSC-ISRO · [github.com/aaradhya233](https://github.com/aaradhya233)
