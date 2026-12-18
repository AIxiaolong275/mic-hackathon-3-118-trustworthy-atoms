# submission_v3 — heatmap-CNN ensemble detector + reliability v5

Frozen, deterministic, full-image method for Challenge 1.18, *"Can we trust the atoms?"*.
No ground truth, reference coordinates, scan IDs, file-number heuristics or metadata are used at
inference. All model/feature selection was done on the **ladder-500 validation split only**
(96 scenes / 1,152 images, scene-grouped); ladder-500 test (4,848 images) and the 10 experimental
images were each evaluated once with the frozen configuration.

## Results (official `atoms_challenge.cli evaluate`, 2 px matching, failure = F1 < 0.8)

| Split | Method | F1 | Precision | Recall | Mean err (px) | Failures |
|---|---|---:|---:|---:|---:|---:|
| val 1,152 | v2 baseline (Gaussian σ 1.5, md 2, th 0.15) | 0.979224 | 0.989366 | 0.969288 | 0.399584 | 14 |
| val 1,152 | classical_v3 fallback (NumPy/SciPy only) | 0.981261 | 0.987114 | 0.975476 | 0.360840 | 12 |
| val 1,152 | **heatmap v3 ensemble (this package)** | **0.991931** | **0.992094** | **0.991768** | **0.274070** | **7** |
| test 4,848 | v2 baseline | 0.978258 | 0.988196 | 0.968519 | 0.407826 | 47 |
| test 4,848 | classical_v3 fallback | 0.980005 | 0.985456 | 0.974614 | 0.373641 | 48 |
| test 4,848 | **heatmap v3 ensemble (this package)** | **0.992117** | **0.991811** | **0.992424** | **0.278338** | **26** |
| experimental 10 | v2 baseline | 0.950207 | 0.923387 | 0.978632 | 0.260404 | 0 |
| experimental 10 | classical_v3 fallback | 0.955326 | 0.922975 | 0.990028 | 0.233912 | 0 |
| experimental 10 | **heatmap v3 ensemble (this package)** | **0.973574** | **0.951087** | **0.997151** | **0.165577** | **0** |

Reliability (v5, delivered as `image_confidence`; isotonic-calibrated predicted per-image F1):
validation OOF5 Spearman 0.5933 raw / 0.6059 calibrated, AUROC(failure) 0.9996, 0 high-confidence
failures; **test Spearman 0.6378 / AUROC 0.9996 / AP 0.9484 / MAE 0.0042 / 0 high-confidence
failures** (raw uncalibrated v5: Spearman 0.6311 / AP 0.9505 / MAE 0.0041 / 1 high-confidence
failure, `00301-noise-11`, raw 0.9017 → calibrated 0.8996; high-confidence = score ≥ 0.9 & F1 < 0.8);
selective failure rate 0 % at 25/50/75/90/95 % coverage, reliable yield 0.9946 at 100 %.
Experimental n = 10: Spearman +0.253 calibrated (p = 0.48, not significant); all 10 pass. No transfer
of the reliability ranking to real data is claimed.

Full numbers, per-noise tables, selective curves, calibration, provenance and verification:
[`../submission_outputs_v3/results_v3.json`](../submission_outputs_v3/results_v3.json),
[`../docs/DETAILED_RESULTS.md`](../docs/DETAILED_RESULTS.md),
[`../docs/AUDITS.md`](../docs/AUDITS.md).

Dependencies at inference: the heatmap detector requires **PyTorch**; the reliability score requires
**scikit-learn** and **joblib**; feature extraction uses NumPy and SciPy; the `classical_v3` fallback is
**NumPy/SciPy-only** (no PyTorch, scikit-learn or joblib).

## Environment (CPU only; no GPU required)

Tested with Python 3.12.10 on Windows 11, 2 CPU threads, under shared load:
numpy 2.3.5, scipy 1.18.1, scikit-learn 1.9.1, torch 2.15.0+cpu, joblib 1.5.3, pandas 3.1.1 (optional).

```bash
pip install -r submission_v3/requirements.txt
```

`OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` / `NUMEXPR_NUM_THREADS` default to 2
inside the code; `torch.set_num_threads(2)` is called when loading checkpoints.

## Exact commands

Run from the repository root, after preparing the public data (see `../data/README.md`). The
`atoms_challenge.cli` commands need `pip install -e .` once, or a `PYTHONPATH=src` prefix.

```bash
# 1. run the frozen method on ladder-500 test (4,848 images) and experimental (10 images)
python submission_v3/method.py --data-dir data/prepared/ladder-500 --split test \
    --out outputs/predictions_ladder_test_v3.csv
python submission_v3/method.py --data-dir data/prepared/experimental --split test \
    --out outputs/predictions_experimental_v3.csv

# 2. official evaluation (starter harness in ./src)
python -m atoms_challenge.cli evaluate --data data/prepared/ladder-500 --split test \
    --predictions outputs/predictions_ladder_test_v3.csv --out outputs/eval_ladder_test
python -m atoms_challenge.cli evaluate --data data/prepared/experimental --split test \
    --predictions outputs/predictions_experimental_v3.csv --out outputs/eval_experimental

# 3. NumPy/SciPy-only fallback (no PyTorch, scikit-learn or joblib)
python submission_v3/classical_v3_fallback.py --data-dir data/prepared/ladder-500 --split test \
    --out outputs/classical_v3_test.csv

# 4. fast subset check (4 test images, deterministic; ~15 s including startup)
python submission_v3/method.py --data-dir data/prepared/ladder-500 --split test \
    --image-ids particlelocseg-ladder-00000-noise-00,particlelocseg-ladder-00301-noise-11 \
    --out outputs/check.csv
```

The delivered `submission_outputs_v3/predictions_*_v3.csv` files contain the frozen heatmap detections
with `image_confidence` replaced by the v5 isotonic-calibrated score. `method.py` reproduces those
detections and calibrated scores exactly on the tested images (0.0 max coordinate difference; 0.0 max
`image_confidence` difference; see `results_v3.json → verification`).

Measured runtime: first call ≈ 3.2 s (library import + 3 checkpoint loads); ≈ 0.27–0.41 s per image
thereafter on 2 CPU threads under shared load (3-model × 4-rotation TTA + 140 reliability features).
Full 4,848-image test inference took 1,023 s (17.1 min) in the frozen run under shared load.

## Method

1. **Detector** (`detector_hm.py`, `model.py`, `decode.py`): equal-weight mean of three TinyUNet
   heatmap models (base 8, depth 2, 29,481 parameters each), 4× rotation TTA, input 1–99 % percentile
   scaled with span floor `0.05·(max−min)`, threshold 0.35, disk NMS radius 2.5 px, iterated
   weighted-centroid sub-pixel refinement on the mean heatmap (radius 2.5, 2 iterations, `heat`
   weights). Per-column `confidence` = heatmap peak height at the decoded integer peak (range
   (0.35, 1]); it is an uncalibrated detection-strength signal (on validation 1,152 images the matched
   fraction rises from 0.449 for peaks in [0.35, 0.45) to 1.000 for ≥ 0.85; AUROC matched vs unmatched
   0.9913).
   Models: `arch_unet8d2_a` (trained on the declared 10,000-image training archive, step 6000),
   `ft_unet8d2_a` (fine-tuned from the archive model on validation-80 scenes, step 601),
   `unet8d2_a` (validation-80 only, step 1738).
2. **Reliability v5** (`method.py`, `features_v4.py`, `models/reliability_v5.joblib`,
   `models/v5_config.json`): ExtraTreesRegressor (150 trees, min_samples_leaf 2, random_state 0)
   predicting per-image heatmap F1 from 140 pixel-only, label-free features:
   116 v4 features (prominence/curvature/SNR/local-noise/background roughness, lattice/NN
   geometry, border fractions, raw-vs-Gaussian agreement, σ-stability 1.2/1.8, threshold-margin
   stability 0.12/0.18/0.22, permissive raw candidates, fitted-Gaussian residuals; all from
   image pixels and the classical Gaussian finder), 19 heatmap peak-height/count/NN/border
   statistics, 4 quantisation statistics (exact-zero fraction, log unique-value count, fraction
   at min/max), and `log((n_heatmap+1)/(n_classical+1))`. Fitted on all 1,152 validation images;
   feature set/model chosen by scene-grouped GroupKFold(5/10) OOF composite (35 fixed
   configurations); isotonic calibration (63 blocks) fitted on validation OOF5 predictions only.
   No test/experimental data used.

## Files

- `method.py` — frozen entry point: `detect(image) -> {xy, confidence, image_confidence, n_det}`,
  `reliability_score`, `reliability_features`, plus CLI.
- `detector_hm.py`, `model.py`, `decode.py` — heatmap ensemble inference, TinyUNet, decoding/NMS/TTA.
- `features_v4.py` — 116 pixel-only v4 reliability features (standalone; includes a local copy of
  max-cardinality matching from the MIT starter).
- `models/` — three `.pt` checkpoints, `reliability_v5.joblib`, `v5_config.json` (feature list,
  isotonic thresholds, provenance, MD5s).
- `classical_v3_fallback.py` — NumPy/SciPy-only fallback detector (no PyTorch, scikit-learn or joblib);
  `find_atoms(image)` is standalone and the CLI writes the challenge prediction CSV for a prepared dataset
  (score it with `atoms_challenge.cli evaluate`).
- `requirements.txt`, `README.md`, `NOTICE_ATTRIBUTION.md`.

## Determinism and environment notes

- CPU-only; no randomness at inference. Two runs of `method.py` on the same 4 test images produced
  byte-identical CSV files (same MD5).
- `torch` is required for the heatmap detector (the pinned minimal organizer runtime has only
  numpy/scipy/pillow/tifffile/cryptography). `classical_v3_fallback.py` is NumPy/SciPy-only (no PyTorch,
  scikit-learn or joblib; test 0.980005 / 0.373641 px / 48 failures; experimental 0.955326 / 0.233912 px)
  and is the runtime-safe fallback if torch is unavailable. Reliability features need NumPy + SciPy; the
  ExtraTrees model needs scikit-learn and joblib.
- Torch thread count is fixed to 2; positions are clipped to [0, 127]; `image_confidence` is
  clipped to [0, 1] and is finite by construction.
- Declared external training data and attribution: see `NOTICE_ATTRIBUTION.md`.
