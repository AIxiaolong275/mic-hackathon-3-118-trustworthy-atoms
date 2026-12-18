# Notice and attribution — submission_v3 (Challenge 1.18 "Can we trust the atoms?")

Prepared by **Team MoteForge — Peter Zhou (Team Lead), Houxi Zhou** for Microscopy Hackathon 3.

## 1. External training data (declared)

The heatmap detector ensemble uses the **ParticleLocSeg training archive** as optional external
training data, as permitted by the challenge data statement:

- Eliasson & Erni, *ParticleLocSeg* (npj Comput. Mater. 2024, doi:10.1038/s41524-024-01360-0),
  Zenodo record **10887716**, DOI 10.5281/zenodo.10887716, license **CC BY 4.0**.
- File used: `dataset.pkl` (training archive), 5,981,153,392 bytes,
  **MD5 `475a89a994b175cf422228c4970fd1f2`**, 10,000 synthetic training images with
  Gaussian ground-truth maps / reference coordinates.
- How used: exported once to a local memmap cache (images + targets + xy), split 9,500 train /
  500 hold-out images, and used to train `arch_unet8d2_a` (TinyUNet base 8, depth 2, 29,481
  parameters, 6,000 steps). On the 500-image archive hold-out the best checkpoint (`best.pt`,
  step 4501, threshold 0.45, no TTA) reaches F1 0.997594 / 0.205739 px / 0 failures. No archive
  image is redistributed in this repository.
- Fine-tuning model `ft_unet8d2_a` was initialised from that archive checkpoint and trained on
  80 ladder-500 validation scenes (960 images); `unet8d2_a` was trained on the same validation-80
  scenes only. Ladder-500 test (4,848 images) and the 10 experimental images were never used
  for training, model selection, threshold selection or calibration.

No other external datasets, pre-trained networks or benchmark data were used.

## 2. Starter code (MIT License)

Adapted from the challenge starter repository **DL4EM/michack3-trustworthy-atoms** (MIT License):

- the local-maxima + centroid classical detector family and its feature conventions;
- `match_coordinates` (maximum-cardinality one-to-one matching within tolerance), copied into
  `features_v4.py` from `atoms_challenge.metrics` so that the reliability feature extractor has no
  dependency on the starter package being importable;
- the prediction CSV contract (`image_id,x,y,confidence,image_confidence`).

## 3. Components written for this submission

- `model.py`: TinyFCN / TinyUNet architectures (GroupNorm + SiLU, 29,481 parameters for
  base 8 depth 2). `decode.py`: disk NMS + iterated weighted-centroid sub-pixel refinement,
  4-rotation TTA. `detector_hm.py`: single-image ensemble inference and peak-height statistics.
- `features_v4.py`: 116 pixel-only, label-free reliability features from our v4 reliability study.
- `method.py`: frozen v3 method (ensemble detector + v5 reliability model).
- `classical_v3_fallback.py`: NumPy/SciPy-only label-free fallback detector (no PyTorch, scikit-learn or
  joblib at inference; ~0.03–0.1 s/image; test F1 0.9800 / 0.374 px / 48 failures; experimental F1
  0.9553 / 0.234 px); used only if torch is unavailable.
- `models/*.pt`: the three TinyUNet checkpoints trained by us. MD5:
  - `arch_unet8d2_a_latest_step6000.pt` — `5816e580681a0008bd1665e01b1dc303`
  - `ft_unet8d2_a_best_step601.pt` — `c4bac4247fee76ac4ecbb0774aa5465c`
  - `unet8d2_a_best_step1738.pt` — `33b3b759c716bcca54a15cba5c84d941`
- `models/reliability_v5.joblib`: ExtraTreesRegressor fitted on the 1,152 ladder-500 validation
  images only (no test/experimental data), predicting the heatmap detector's per-image F1.
- `models/v5_config.json`: feature list, indices and frozen configuration.
- `requirements.txt`, `README.md`, `NOTICE_ATTRIBUTION.md`.

## 4. Data (challenge-provided)

ParticleLocSeg ladder-500 (500 procedural synthetic scenes × 12 noise/quantisation variants;
deterministic scene-grouped split: 96 validation scenes / 1,152 images, 404 test scenes / 4,848
images) and 10 experimental STEM images with approximate reference columns (Zenodo 10887716,
CC BY 4.0). Synthetic images are procedural Gaussian lattices, not a physical electron-dose
simulation; experimental references are approximate and omit part of the border columns.

## 5. Notes on this public copy

For the public release, working-directory names were removed from comments and docstrings, the
fallback's command-line interface was adapted to the public data layout, and the `files` hash table in
`submission_outputs_v3/results_v3.json` was refreshed to match the shipped files. Detector, decoder,
feature and model code is unchanged; all reported numbers are identical to the frozen run.
