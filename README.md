# Can a galactic bar be seen in ultraviolet light?

Barred vs unbarred spiral galaxies from GALEX near-UV images. Bars are made of old stars, which are faint in the ultraviolet: can a model still find them?

*Updated in 2026: GALEX Atlas (catalogue labels) versus Galaxy Zoo DESI (volunteer labels), every galaxy seen only through its GALEX near-UV image.*

![Final sample: strong bar, weak bar and no bar galaxies in GALEX near-UV](figures/gallery_final_sample.png)

*GALEX near-UV images have a single brightness channel; the violet is false colour for display. The models see only brightness.*

## Repository structure

```
├── galaxybars/                       the pipeline as a Python package
│   ├── config.py                     paths and constants (data folder from GALAXYBARS_DATA)
│   ├── catalog.py                    GALEX Atlas table and bar class from the RC3 morphological type
│   ├── gz.py                         Galaxy Zoo DESI sample (volunteer votes); GALEX image fetching for both samples
│   ├── hips.py                       GALEX NUV cutouts from the CDS hips2fits service
│   ├── quality.py                    catalogue selection rules (edge-on, interacting pairs, irregular) and sizes
│   ├── preprocess.py                 background, galaxy detection, crop, re-centring, linear and asinh stretch
│   ├── visibility.py                 image measurements for the noise and companion rules
│   ├── features.py                   22 deprojected bar measurements (Fourier A1–A4, phase, ellipticity profile)
│   ├── embed.py                      Zoobot ConvNeXt-nano embeddings, averaged over 8 rotations and flips
│   ├── prepare.py                    selection, cutouts, measurements, split, embeddings
│   └── evaluate.py                   training and evaluation: weights, thresholds, cross-validation, bootstrap intervals
│
├── data/catalog/
│   ├── galex_atlas.csv               GALEX Atlas table from MAST (1,034 galaxies)
│   ├── galaxies.csv                  Atlas galaxies with an explicit bar class (534)
│   ├── gz_galaxies.csv               Galaxy Zoo DESI sample with vote fractions (1,215)
│   └── quality.csv                   every galaxy: kept or dropped, the reason, train/test split
│
├── reports/
│   ├── results.md, results.json      all results (models, training sets, tasks)
│   └── check_hips.json               hips2fits vs NASA SkyView comparison
│
├── figures/                          README figures
├── tools/
│   ├── make_figures.py               README figures
│   └── size_terciles.py              Galaxy Zoo score by galaxy size
├── requirements.txt
└── LICENSE
```

Images, cutouts and embeddings are not stored in the repository (size); the commands under *How to run* rebuild them.

## In one minute

- **Data:** 1,085 galaxies: 308 from the GALEX Ultraviolet Atlas of Nearby Galaxies (bar class from the RC3 catalogue: SB / SAB / SA) and 777 from Galaxy Zoo DESI (bar class from volunteer votes). Every image is GALEX NUV.
- **Answer:** yes, partly. Pretrained galaxy-morphology embeddings (Zoobot) separate barred from unbarred Atlas galaxies with **AUC 0.70** [0.53–0.84], and strong bars from no bars with **AUC 0.86** [0.74–0.96]. Hand-made bar measurements (Fourier amplitudes, ellipticity profiles) stay close to chance in the UV.
- **The signal transfers:** a model trained only on Galaxy Zoo volunteer labels scores AUC 0.80 on the Atlas test set, whose labels come from a different catalogue.
- **Limit:** most Galaxy Zoo galaxies are only a few arcseconds across, close to GALEX's 5″ resolution. Their bars are hard to detect in the UV (AUC 0.54 on the Galaxy Zoo test set).

![Results](figures/results_auc.png)

## Pipeline

![From raw GALEX image to model input](figures/pipeline_steps.png)

1. **Images:** GALEX GR6/7 NUV cutouts from the CDS hips2fits service, 300 × 300 pixels at 1.5″. Checked against NASA SkyView on 690 Atlas galaxies: same flux (ratio 0.99–1.04), feature agreement Spearman 0.85–0.97. Galaxies larger than the 7.5′ field get a wider field.
2. **Crop:** background from sigma-clipped image corners, the galaxy found as the bright connected region nearest the centre, crop radius bounded by the catalogue size (RC3 D25 for Atlas, optical half-light radius for Galaxy Zoo), re-centred on the galaxy's light, resized to 224 × 224.
3. **Stretch:** background-subtracted with no top clip for the bar measurements; asinh stretch for Zoobot.
4. **Model inputs:** Zoobot ConvNeXt-nano embeddings (averaged over 8 rotations and flips) and 22 deprojected bar measurements (Fourier A2 and phase ring by ring, ellipticity and position-angle profile).
5. **Classifier:** logistic regression on the embeddings, random forest on the measurements. Training galaxies are weighted so each survey contributes equal barred and unbarred weight, so the model gains nothing from recognising which survey an image came from.

## Sample selection

Every rule is fixed in advance, ignores the bar label, and treats training and test galaxies the same. Each dropped galaxy is listed with its reason in [`data/catalog/quality.csv`](data/catalog/quality.csv).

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
- **Two test sets:** Atlas (catalogue labels) and Galaxy Zoo (volunteer labels). No choice was made on either.
- **Choices made on training data only:** cross-validation (5-fold × 2), decision thresholds from out-of-fold predictions of the same survey, Zoobot input variant chosen by cross-validation.
- **Scores:** AUC with 95% bootstrap intervals. Plain accuracy is not used as a headline, because the classes are unbalanced: on the Atlas test set, "always barred" would already score 77%.

Main rows (trained on Atlas + Galaxy Zoo; AUC on the Atlas test set, Galaxy Zoo test set in brackets). Full table: [`reports/results.md`](reports/results.md).

| Model | Barred vs unbarred | Strong bar vs no bar |
|---|---|---|
| Bar measurements + random forest | 0.52 (0.50) | 0.73 (0.61) |
| **Zoobot embeddings + logistic regression** | **0.70 (0.54)** | **0.86 (0.67)** |

**Galaxy type check.** Catalogue galaxy type alone predicts "barred" with AUC 0.62 on the Atlas test set, so part of any score can come from type. Within galaxies of similar type, Zoobot still scores 0.66–0.89, so it picks up more than type.

## Why the two test sets give different results

The same model scores AUC 0.70 on the Atlas test set and 0.54 on the Galaxy Zoo test set. The two samples differ in what GALEX can actually resolve:

| | Atlas | Galaxy Zoo |
|---|---|---|
| Galaxy radius R, in GALEX resolution elements (5.3″), median | 11.4 | 1.7 |
| Typical bar half-length (≈ 0.4 R), in resolution elements | 4.6 | 0.7 |
| Median aperture S/N in the NUV image | 1,463 | 78 |
| Barred share | 78% | 55% |
| Bar labels | RC3 experts | Galaxy Zoo volunteers, on optical DESI images |

A typical Atlas bar spans several resolution elements; a typical Galaxy Zoo bar is smaller than the GALEX blur, and its image is much noisier. The Galaxy Zoo labels also describe the optical picture, where the bar is clear, not the UV one.

**Size test inside Galaxy Zoo.** Every Galaxy Zoo galaxy got an out-of-fold prediction (Zoobot + logistic regression, trained on Atlas training galaxies plus the other Galaxy Zoo folds), and AUC was measured per third of galaxy size ([`tools/size_terciles.py`](tools/size_terciles.py)):

| Size third (R in resolution elements) | Barred vs unbarred AUC [95% CI] | Strong bar vs no bar AUC [95% CI] |
|---|---|---|
| Small (≈ 1.5) | 0.55 [0.48–0.62] | 0.54 [0.42–0.66] |
| Middle (1.5–2.0) | 0.57 [0.50–0.64] | 0.60 [0.50–0.68] |
| Large (2.0–7.8, median 2.5) | 0.60 [0.53–0.67] | 0.68 [0.59–0.75] |

The score rises with size, most clearly for strong bars. The intervals overlap and the barred share also changes between the thirds, so this supports the resolution explanation without proving it on its own.

**Conclusion:** bars can be found in GALEX near-UV images when the galaxy spans many resolution elements (the Atlas galaxies). For galaxies only one or two resolution elements across, the bar is below what GALEX can resolve.

## Limitations

- **Small Atlas test set:** 62 galaxies, 14 unbarred. The intervals are wide; cross-validation on the 246 training galaxies (Zoobot AUC 0.74–0.76) is the steadier number.
- **Zoobot was pretrained on Galaxy Zoo DESI volunteer answers** for optical images, so its Galaxy Zoo test score may be slightly optimistic. The Atlas test set is the fair test.
- **Galaxy Zoo galaxies are small** (median half-light radius 2.5″ vs GALEX's 5.3″ resolution) and mostly have shallow all-sky exposures.
- **The S0 / S0a rule also removes a few early types that do show a ring in the UV,** and one galaxy with a touching neighbour (UGC 00910) passes the companion rule.

## How to run

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
$env:GALAXYBARS_DATA = "D:\galaxybars_data"   # where images and intermediate files go

python -m galaxybars.gz select           # Galaxy Zoo DESI sample (needs the GZD-8 catalogues from Zenodo 8360385)
python -m galaxybars.gz fetch            # GALEX NUV cutouts of the Galaxy Zoo galaxies
python -m galaxybars.gz fetch_atlas      # GALEX NUV cutouts of the Atlas galaxies
python -m galaxybars.prepare             # selection rules, cutouts, bar measurements
python -m galaxybars.prepare rules       # image rules (noise, companions, S0)
python -m galaxybars.prepare resplit     # stratified 80/20 split after cleaning
python -m galaxybars.prepare embed       # Zoobot embeddings
python -m galaxybars.evaluate            # results -> reports/results.md
python tools\make_figures.py             # figures in this README
```

The RC3 catalogue (VizieR VII/155) is read from `GALAXYBARS_DATA/rc3.tsv`. A full run takes about an hour on a laptop CPU.

## Data and credits

GALEX data from NASA MAST and the CDS hips2fits service. GALEX Ultraviolet Atlas of Nearby Galaxies (Gil de Paz et al. 2007). RC3 (de Vaucouleurs et al. 1991) via VizieR. Galaxy Zoo DESI (Walmsley et al. 2023). Zoobot (Walmsley et al. 2023).

## Author

**Aaradhya Sahu** · [github.com/aaradhya233](https://github.com/aaradhya233)
