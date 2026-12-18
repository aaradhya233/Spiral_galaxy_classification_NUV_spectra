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
