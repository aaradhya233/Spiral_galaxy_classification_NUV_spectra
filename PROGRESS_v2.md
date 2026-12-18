# v2 clean pipeline: work in progress (branch v2-clean-pipeline, not pushed)

## Findings on the original code (verified)
1. V5 picks its decision threshold ON THE TEST SET (07 cell 1: tries 0.45-0.80, keeps the one with best
   unbarred recall subject to test accuracy >= 0.70). The published 70.1% is built into that rule. AUC 0.77 is threshold-free.
2. Labels: 154 of 261 "unbarred" galaxies have no bar code in the catalogue (Sb, Scd, S0...) -> really "unknown".
   Clean set (explicit SA / SAB / SB from the GALEX Atlas): 534 galaxies (138 none, 131 weak, 265 strong), incl. extras not used before.
3. Split was not stratified (README said it was). New split: data/catalog/galaxies.csv, stratified by family, seed 42 (427 train / 107 test).
4. Augmentation files (aug_*) never reach the model (name filter norm_resized_ only).
5. V4/V5 "feature weighting" is cancelled by StandardScaler (no effect).
6. Notebook 05: the test-set cell is an older ~13-feature version; the train cell has 22.
7. Committed test_galaxy_features_improved.csv was made by 06b CELL 1 (simple centre), not cell 2. Re-running cell 1
   on re-downloaded SkyView images reproduces it (median diff 0, 97% of values within 1%).
8. Bar_Ansae_Test only samples horizontal/vertical directions; m=2 Fourier mixes bar with disc inclination.

## Results 2026-12-18
User decisions (MCQ): stratified split + test locked; clean labels only (SA/SAB/SB, 534); test Zoobot embeddings
and new v2 bar features (not combined); one package + CLI, notebooks kept as baseline in legacy/.

Original pipeline rerun end to end (tools/original_rerun/repro_original.py crop norm feat v5; needs seaborn):
test acc 70.9% (published 70.1%) with the test-tuned threshold 0.46; its own 7-fold CV on train: 65.3%, AUC 0.709.

Honest evaluation, clean labels, same split (galaxybars/evaluate.py -> reports/eval_clean_labels.json).
Test is 74% barred, so "always barred" scores 74% accuracy: read balanced accuracy and AUC.
| model | CV AUC (train, 5x5) | test AUC | test acc | test bal. acc |
| v5_rf (original features + V5 forest, thr 0.5) | 0.533 +/- 0.061 | 0.514 | 0.626 | 0.505 |
| v2_rf (new deprojected bar features) | 0.642 +/- 0.063 | 0.532 | 0.654 | 0.547 |
| zoobot_lr (Zoobot embeddings + logistic reg.) | 0.645 +/- 0.078 | 0.697 | 0.636 | 0.649 |

KEY FINDING: the original score comes from galaxy TYPE, not bars. With V5 features (CV AUC, 300-tree forest):
original labels on the original 583: 0.694; barred vs the 154 no-bar-code galaxies (Scd, Sb, S0, Sab...): 0.791;
barred vs catalogue-unbarred SA galaxies: 0.551 (near chance). In NUV, bar vs no-bar is genuinely hard
(literature: bars are hard to see in UV; Gil de Paz: GALEX images show no bars in nearby galaxies).

Feature pruning (galaxybars/select_features.py, train only: |rho|>0.9 duplicates, then permutation AUC drop > 0.005
in >= 60% of 25 CV folds; reports/features_v1.json, features_v2.json):
- v1 (original 19): only Central_Asymmetry_90 passes; slim set is worse (0.509 vs 0.532) -> no real bar signal in V5 features.
- v2 (new 22 -> 8): e_drop, e_max_inner, A3_mean, A2_contrast, phase_spread, A1_mean, phase_const_len, A4_at_bar
  (all bar-physics features). CV AUC 0.640 -> 0.669. BUT test once: AUC 0.505 (95% CI 0.37-0.63), bal.acc 0.54.
  Test has only 28 unbarred galaxies, so test CIs are very wide; CV on 427 is the steadier number.

## Plan v3: bigger label set + optical track (user decisions 2026-12-18, MCQ)
Original version (notebooks, V5) stays untouched as the baseline.
- Labels: Galaxy Zoo DESI GZD-8 REAL volunteer votes (~96k, Zenodo record 8360385, _core catalogue), not
  Zoobot-predicted fractions (would be circular with Zoobot embeddings). Cuts: confident bar votes, nearby/large
  (bar must be > ~2x GALEX blur, ~5" FWHM), face-on discs (not edge-on), GALEX NUV coverage.
- Two tracks, SAME galaxies:
  * NUV track = current pipeline (same SkyView-style 300x300 1.5"/px cutout -> crop -> 224 -> normalise), bigger train set.
    Check: cutout source must match SkyView pixels on the Atlas galaxies before use (hips2fits GALEX GR6/7 NUV is fast;
    verify vs skyview_nuv). Same QC as the Atlas images (centre detection, radius, failed crops flagged).
  * Optical track = DESI Legacy Surveys g,r,z cutouts of the same field, optical-only model.
    Optical features (all chosen): isophote ellipse-fit profile (e peak >= 0.25, PA stable, e drop + PA twist at bar end,
    bar length; Aguerri 2009 / Menendez-Delmestre 2007 criteria), Fourier A2 + phase, g-r colour bar region vs disc,
    bulge-to-disc light + bar length / PSF ratio.
- Exams (both tracks, same galaxies): (1) the locked 107-galaxy Atlas test set, (2) held-out 20% of the GZ set,
  stratified strong/weak/none. GZ galaxies within 10" of any Atlas test galaxy are removed from training.
- Strong-vs-none run (select_features/evaluate strong_vs_none) was STOPPED when C: hit 0 MB; rerun it.
- Blocker: C: full (0 MB; pagefile only 4 GB). User chose: restart Claude Code with CLAUDE_CODE_TMPDIR on D:.
  Also set TMP/TEMP and JOBLIB_TEMP_FOLDER to D:\ai-video-tools\tmp for python runs.

## Strong-bar vs no-bar rerun (2026-12-18, SkyView images, reports/eval_strong_vs_none.json)
train 322 / test 81. CV AUC | test AUC [95% CI]: v5_rf 0.58 | 0.51 [0.38-0.63]; v2_rf 0.72 | 0.54 [0.40-0.67];
v2_slim_rf 0.73 | 0.47 [0.33-0.61]; zoobot_lr 0.72 | 0.69 [0.57-0.80]. Same picture as the bar task.

## v3 done (2026-12-18): NUV only, Galaxy Zoo labels (optical track postponed by the user)
Scope set by the user: UV track only, stop if > 2-3 h. Took ~1.25 h.
- Image source: hips2fits CDS/P/GALEXGR6_7/NUV, same 300x300 1.5"/px TAN grid, ~2 s/image (SkyView ~60 s).
  Check on all 690 Atlas galaxies (tools/check_hips.py, reports/check_hips.json): flux ratio 0.99-1.04, most features
  Spearman 0.85-0.97 vs SkyView, crop radius within 10% for 72% -> NOT pixel-identical, so in v3 the Atlas galaxies are
  ALSO taken from hips2fits: train and test go through one source and one pipeline.
- Normalisation fix (preprocess.make_cutout_v3): the original 1-99% stretch flattened the brightest 1% of pixels =
  median 8% (p90 10%) of the central bar zone. v3: background-subtracted, divided by peak, no top clip (v2 features);
  asinh stretch for Zoobot; linear (not cubic) upsampling. v1 features stay on the original stretch as the baseline.
- Labels (galaxybars/gz.py, data/catalog/gz_galaxies.csv): GZD-8 volunteer votes (core + extended, 105k), >= 10 bar votes,
  face-on (edge-on "no" >= 0.8), strong >= 0.5 / weak >= 0.5 / none >= 0.8 -> 4239 confident. Vote IDs carry the
  "8000_" release prefix; joined to external_catalog on brick_obj + position < 1".
  GZ DESI galaxies are SMALL: median est_petro_th50 2.5" vs GALEX FWHM ~5" (Atlas galaxies are arcminutes).
  Size >= 3" leaves 1215 (245 strong / 392 weak / 578 none); 0 within 1' of an Atlas galaxy; 117 have no GALEX NUV,
  1 blank -> 1097 used (train 880 at >=3", 279 at >=4").
- Evaluation (galaxybars/evaluate_v3.py -> reports/eval_v3.md/json): 5x2 CV on train for threshold, RF 500 trees,
  two fixed exams: Atlas test (107 / 81) and GZ hold-out (~217 / ~133). AUC [95% bootstrap CI]:

| task | train set | v5_rf Atlas | v2_rf Atlas | zoobot_lr Atlas | zoobot_lr GZ test |
|---|---|---|---|---|---|
| bar | atlas (427) | 0.59 [0.46-0.73] | 0.57 [0.45-0.69] | 0.65 [0.55-0.75] | 0.59 |
| bar | gz3 (880) | 0.45 | 0.53 | 0.67 [0.54-0.76] | 0.57 |
| bar | atlas+gz3 (1307) | 0.55 | 0.62 [0.50-0.74] | 0.68 [0.58-0.77] | 0.61 |
| strong_vs_none | atlas (322) | 0.57 | 0.53 | 0.66 [0.53-0.78] | 0.61 |
| strong_vs_none | gz3 (594) | 0.58 | 0.44 | 0.70 [0.58-0.80] | 0.59 |
| strong_vs_none | atlas+gz3 (916) | 0.51 | 0.55 | 0.67 [0.55-0.79] | 0.66 |

  Findings:
  1. Hand-made features (original V5 and new bar physics) carry no reliable bar signal in NUV: trained on GZ their CV AUC
     is ~0.50, and every Atlas test AUC has a CI that includes 0.5.
  2. Zoobot embeddings give a modest but CONSISTENT signal: Atlas test AUC 0.62-0.70 for every training set, including a
     model trained ONLY on Galaxy Zoo volunteer labels (different label source, much smaller galaxies) -> it transfers.
  3. More data did not clearly raise the Atlas score (CIs overlap); the bottleneck is GALEX resolution, not sample size.
  4. Thresholds picked on mixed Atlas+GZ training do not transfer (bal.acc 0.46 on Atlas for bar): class balance differs
     between the sets; read AUC.
  5. Caveat: Zoobot was pretrained on GZ DESI volunteer answers (optical), so its GZ-test number may be optimistic;
     the Atlas test is the fair exam.

## v3 pipeline audit + fixes (2026-12-18, reports/eval_v3.md now holds the FIXED run)
Checked every step for silent signal loss:
- OK: image resolution (GALEX HiPS stored at 0.8"/px, finer than native 1.5"); labels; split; no Atlas/GZ overlap;
  thresholds from training OOF only; NaN fill from train medians.
- OK (data limit, not a bug): GZ galaxies mostly have shallow AIS exposures (~100 s) -> many zero-count pixels;
  median aperture S/N 64 (p10 17), stored as `snr`.
- FIXED crop floor: radius minimum 30 px made small galaxies a dot (GZ crop radius = median 14x optical half-light
  radius, 53% at the floor). Now min 8 px.
- FIXED crop cap: 20% of GZ crops hit the 140 px maximum (detector grabbed a neighbour). GZ radius now bounded to
  2-5x the catalogue half-light radius (galaxybars.gz.radius_bounds). Result: median 4.9x.
- FIXED centring: 26% Atlas / 43% GZ had light centroid > 10% of the radius off the cutout centre (fakes m=1/m=2).
  Now re-centred on the light centroid (preprocess.recentre), sub-pixel crop.
- TESTED Zoobot input: ImageNet mean/std (timm default; the hub config is the timm template) vs raw 0-1.
  Rule set BEFORE the test run: pick by training CV.
- Atlas test without edge-on discs (outer q >= 0.35, label-blind): only 7 of 107 dropped; no change.
1071 GZ galaxies after fixes (26 more undetected in NUV with tight crops).

Effect (bar task; before -> after fixes). Training CV (the stable measure) improved for the bar-feature model:
v2_rf CV 0.584->0.624 (atlas), 0.506->0.537 (gz3), 0.610->0.629 (atlas+gz3); Zoobot CV +0.0-0.02.
Atlas test moved within noise (CI +/-0.1): zoobot atlas 0.653->0.654, gz3 0.665->0.695, gz4 0.618->0.736,
atlas+gz3 0.677->0.686; strong_vs_none atlas+gz3 0.672->0.599 (GZ test 0.655->0.715).
Zoobot input by the pre-set CV rule: raw wins CV in 6 of 8 configs (atlas+gz3 bar: 0.661 vs 0.656, a tie), but the
ImageNet version scores higher on the Atlas test in most rows. Not switched on the test result.

FINAL (fixed before looking: all training data = atlas+gz3, Zoobot + logistic regression, input by CV = raw):
  bar: Atlas test AUC 0.636 [0.53-0.74], GZ test 0.614 [0.54-0.68]
  (ImageNet-normalised twin: 0.686 [0.58-0.78] / 0.629, reported, not selected).
Across all 16 Zoobot rows Atlas test AUC is 0.55-0.74 (most 0.60-0.70); hand-made features 0.37-0.61.
Honest headline: a real but modest bar signal in GALEX NUV, AUC ~0.65 +/- 0.1, limited by resolution and test size.
Stopped here: ~2.5 h used of the user's 2-3 h v3 budget.

## v3 FINAL sample + evaluation (2026-12-18, reports/eval_v3_clean.md) -- supersedes the v3 numbers above
Selection (galaxybars/quality.py + prepare_v3.py, every drop logged in data/catalog/quality_v3.csv, all label-blind,
same for train and test). Rules from the original ISRO report (sec. 4.2) + user decisions:
- edge-on i > 70 deg (RC3 b/a < 0.39; NUV-measured disc q when no catalogue b/a); interacting PAIRS dropped
  (ARP / NED0x components, or a companion inside the crop with >= 50% of the galaxy's NUV flux); MERGING systems kept
  (user); irregular/dwarf (T >= 9); S0/S0a (T < 1, smooth in NUV); no NUV image; aperture S/N < 20; smoothed peak
  < 10 sigma; crop > 40% empty. NO size cut (user rejected radius and area cuts; also removed an "overflow" rule that
  was a size cut in disguise). An AI eye check of picture sheets was tried and REJECTED by the user (subjective).
- Crops: catalogue size bounds (RC3 D25 for Atlas, report's "Method 2"; 2-5 x r50 for GZ), re-centred on the light,
  wider field for 62 Atlas galaxies bigger than 7.5'.
- Result: 1085 galaxies = Atlas 308 + Galaxy Zoo 777.
Audit fixes before evaluating: (1) RE-SPLIT after cleaning, 80/20 stratified by source+family, seed 42 (old split
kept as split_v2; cleaning had left the Atlas test 15% unbarred vs 24% train); (2) per-(source,class) sample weights
so the model gains nothing from recognising the survey (Atlas 78% barred, GZ 56%); (3) decision threshold per exam
from out-of-fold training predictions of the SAME source; (4) checked: no duplicate galaxies within 30".

AUC [95% CI] on the two exams (Atlas test 62, GZ test 155):
| task | train | model | CV AUC | Atlas test | GZ test |
|---|---|---|---|---|---|
| bar | atlas (246) | zoobot_lr | 0.756 | 0.625 [0.47-0.77] | 0.511 |
| bar | atlas (246) | zoobot_raw_lr | 0.735 | 0.765 [0.64-0.89] | 0.561 |
| bar | gz (622) | zoobot_raw_lr | 0.603 | 0.804 [0.68-0.91] | 0.544 |
| bar | atlas+gz (868) | zoobot_lr | 0.660 | 0.702 [0.53-0.84] | 0.537 |
| bar | atlas+gz (868) | zoobot_raw_lr | 0.658 | 0.759 [0.63-0.88] | 0.546 |
| strong_vs_none | atlas+gz (584) | zoobot_raw_lr | 0.743 | 0.859 [0.74-0.96] | 0.671 |
Hand-made features (v5_rf, v2_rf): 0.46-0.73 on Atlas, CIs include 0.5 for the bar task.
FINAL by the rule fixed earlier (all training data, Zoobot, input chosen by CV): bar = zoobot_lr (CV 0.660 vs 0.658):
Atlas test AUC 0.70 [0.53-0.84], GZ test 0.54; strong_vs_none = zoobot_raw_lr: Atlas 0.86 [0.74-0.96], GZ 0.67.
Type check: catalogue T-type alone gives Atlas test AUC 0.62 (bar) / 0.67 (strong vs none); Zoobot within T bins
1-3.5 and 3.5-10 still 0.66-0.89 (small bins) -> Zoobot sees more than galaxy type, but part of the score is type.
Findings: cleaning raised Atlas CV AUC for Zoobot from ~0.65 to 0.74-0.76; Galaxy Zoo galaxies (median r50 2.5" vs
GALEX 5" FWHM) give near-chance bar detection in NUV (GZ test 0.51-0.58 for bar), yet a model trained ONLY on GZ
labels scores 0.80 on the Atlas test -> the signal transfers across label sources. Caveat: Zoobot pretrained on GZ.

## Final degradation check (2026-12-18): nothing to fix
Followed 240 galaxies through every pixel step. Fine: float32 throughout (no 8-bit step), resize to 224 keeps the
bar features (Spearman native crop vs final 1.00 Atlas / 0.96 GZ median), Zoobot input 0% saturated.
Two possible losses tested on actual classifications (final Zoobot model, out-of-fold train + test):
1. Wide-field Atlas galaxies (fetched at up to 9.8"/px instead of 1.5"): AUC 0.705 (n=56) vs 0.702 normal (n=252)
   -> no effect on separation; their higher error rate (29% vs 18%) is the class mix (39% vs 19% unbarred).
2. Clipping negative noise to 0 (adds 5.8% false light to faint GZ galaxies): bar-feature model AUC 0.545 faintest
   third vs 0.541 brightest third -> no effect; Zoobot does not use these features.
Decision: no change, no rerun. GZ bar-angle features (phase_spread, phase_const_len, A4_at_bar) are unreliable on
16-30 px galaxies either way (Spearman -0.27 to 0.15 native vs resized).

## Next steps (after v3)
1. README with honest numbers (V5 test-set threshold, galaxy-type finding, NUV bar limit, Zoobot transfer); CLI;
   move notebooks to legacy/.
2. App (Tufte paper style): galaxy -> raw UV image, crop, ring profile, Zoobot verdict + confidence, catalogue type.
3. Optical (DESI) track later, if the user wants it.
4. Ask the user before pushing v2-clean-pipeline to GitHub.

## Data
- Catalogue: MAST GALEX Atlas export -> data/catalog/galex_atlas.csv (1034 galaxies). Types like "dE7,N" are unquoted; catalog.read_atlas fixes it.
- Images: SkyView "GALEX Near UV" 300x300 (same as original; pixels identical to the original downloads).
  Local copy D:\ai-video-tools\tmp\isro_data\skyview_nuv (python -c "from galaxybars.download import download_all; download_all()").
  Rebuilding from Atlas tiles does NOT match SkyView for most galaxies (SkyView mosaics other GALEX tiles), so SkyView stays the source.
- Python env: D:\ai-video-tools\venvs\isro (torch CPU, timm, astropy, sklearn, opencv). Set GALAXYBARS_DATA=D:\ai-video-tools\tmp\isro_data,
  HF_HOME=D:\ai-video-tools\models\hf.

## Package galaxybars/ (done)
config, catalog (labels + split), download (SkyView), preprocess (original crop/normalise), features_v1 (original V5 features verbatim
+ extract_from_array), features (new deprojected rotation-invariant bar features, tested on synthetic galaxies), embed (Zoobot
ConvNeXt-nano / ResNet50 embeddings, 8-view averaged; Zoobot loads fine on CPU).

## Next steps
1. Finish download; run tools/original_rerun/repro_original.py crop norm feat v5 -> reproduce the published V5 numbers.
2. Write galaxybars/evaluate.py: repeated stratified 5-fold CV on train + one final test, bootstrap 95% CI.
   Compare on the SAME clean split: (a) original V5 features+RF honest threshold 0.5, (b) new features, (c) Zoobot embeddings + logistic
   regression, (d) combined. Also report with the original labels.
3. CLI (python -m galaxybars download|prepare|train|evaluate|app), move notebooks to legacy/, new README.
4. App: FastAPI + one static page in the Tufte paper style used for the LeMMINGs app: pick a galaxy -> raw UV image, crop,
   ring-by-ring bar profile (A2 and phase), model verdict + confidence, catalogue type.
