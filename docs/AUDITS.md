# Verification and audits

This file records what was checked on the shipped artifacts, how determinism was confirmed, and which
checks are borderline or limited. All checks run from the repository checkout; none needs the challenge
data or network access.

## 1. Release self-check

```text
$ python scripts/verify_results.py
== A. Reported numbers (submission_outputs_v3/results_v3.json) ==   68 checks
== B. Shipped artifacts (CSV cross-checks) ==                       30 checks
== C. End-to-end model smoke test (synthetic 128x128 lattice) ==   10 checks
SUMMARY: 108 passed, 0 failed
RESULT: PASS
```

`python -m pytest tests -q` runs the starter-harness tests and the release-integrity tests
(`tests/test_release.py`): results-JSON validity and absence of local paths, headline constants, MD5 and
size of the ten files listed in `results_v3.json → files`, pooled metrics recomputed from the per-image
evaluation CSVs, prediction-file coverage and constant finite `image_confidence`, reliability key claims,
the sparsity cache, existence of the release documents and figures, determinism of `classical_v3`, and an
optional end-to-end smoke test when PyTorch, scikit-learn and joblib are installed.

Group A checks every headline and control number quoted in the README against `results_v3.json`:
the three validation/test/experimental rows for the delivered method, the earlier Gaussian baseline and
the fallback; the starter raw, starter Gaussian and retuned-raw controls; the 12-level test noise ladder;
reliability Spearman, AUROC, AP, MAE, high-confidence failures, selective failure counts and the tie
diagnostic; the experimental rank correlation; per-column confidence; the declared archive holdout; and the
MD5/size table of ten shipped files.

Group B recomputes pooled F1, precision, recall and mean error from the per-image evaluation CSVs;
cross-checks the prediction CSV contract, row counts and image sets; recomputes Spearman, AUROC,
high-confidence failures and the selective curve from `reliability_test_v3.csv`; checks the sparsity scan
cache and failure taxonomy; exercises the starter max-cardinality matcher; and runs the classical fallback on a synthetic
lattice. Group C loads the three checkpoints and the reliability model and runs one synthetic 128×128
image end to end (140 features, calibrated score). Group C prints `SKIP` lines when the optional
dependencies are absent; `--no-model` skips it explicitly.

The check script uses only the standard library and NumPy for groups A and B. It needs
`torch`, `scikit-learn` and `joblib` for group C.

## 2. Determinism and reproduction

- **Frozen predictions versus a fresh run.** `submission_v3/method.py` was run twice on four test images
  (`ladder-00000-noise-00`, `ladder-00000-noise-11`, `ladder-00250-noise-05`, `ladder-00301-noise-11`):
  the two CSV files were byte-identical (MD5 `ee707ecae47961075bb4c11698e19060`), the detections were
  identical across runs, and both matched the frozen prediction CSV exactly: max |Δxy| = 0,
  max |Δconfidence| = 1e-5 (5-decimal CSV rounding), max |Δimage_confidence| = 0.
- **Official scorer versus frozen wrapper.** A fresh `atoms_challenge.cli evaluate` run on the shipped
  prediction CSVs reproduces the frozen values exactly: test F1 0.9921171019942254, precision 0.991810761464934,
  recall 0.9924236318207463, mean error 0.2783383442344294, 26 failures; experimental F1 0.9735744089012517,
  precision 0.9510869565217391, recall 0.9971509971509972, mean error 0.16557749404644276, 0 failures.
  Maximum absolute difference versus the stored `eval_*/summary.json` values is 0.0.
- **Fallback determinism.** `classical_v3_fallback.find_atoms` is deterministic (fixed seed for a
  white-noise-gain constant, no randomness at inference), imports only the standard library, NumPy and
  SciPy, and reproduces the frozen `classical_v3` predictions with max |Δxy| = 0. With PyTorch,
  scikit-learn, pandas, joblib, OpenCV and PIL blocked from import, it still imports and runs at
  0.028–0.033 s per 128×128 image.
- **Runtime.** Measured on 2 CPU threads under shared load: `import method` ≈ 4.9 s; loading the
  reliability model ≈ 1.8 s; first image ≈ 0.6 s; subsequent images 0.28–0.29 s (overall 0.27–0.41 s per
  image reported for the frozen run). The full 4,848-image inference took 1,023 s (17.1 min) in the frozen
  run. Runtime is not part of any score or selection.

## 3. Prediction contract audit

`submission_outputs_v3/verification_predictions.json` records the contract check of the two shipped
prediction files:

| File | Rows | Images | Missing / unknown IDs | `image_confidence` range | Constant per image | Finite |
|---|---:|---:|---:|---|---|---|
| `predictions_ladder_test_v3.csv` | 297,952 | 4,848 | 0 / 0 | 0.396115–0.999949 | yes | yes |
| `predictions_experimental_v3.csv` | 736 | 10 | 0 / 0 | 0.981278–0.999426 | yes | yes |

Additional contract checks from the audit:

- Columns are exactly `image_id,x,y,confidence,image_confidence`. No NaN values; no duplicate
  `(image_id, x, y)` rows; every file is sorted by `image_id`.
- Rows equal TP + FP of the official evaluation exactly (297,952 test; 736 experimental), so no detection
  was dropped or fabricated. Test rows per image range 19–188 (median 57); experimental 63–84.
- Coordinates lie inside the frame (test x, y ∈ [0.15, 126.87]; experimental x ∈ [0.15, 126.86],
  y ∈ [20.17, 126.85]).
- x, y and per-column `confidence` are identical to the frozen predictions; `image_confidence` equals the
  calibrated `score_v5_cal` in `reliability_test_v3.csv` (maximum difference 5e-6 from 6-decimal versus
  5-decimal formatting) and equals the stored evaluation summaries exactly.
- Delivered `image_confidence` has 162 unique values on test and 6 on experimental. The isotonic map has
  63 knots; its top plateau (0.999949) covers 1,532 test images.
- `submission_outputs_v3/predictions_ladder_test_v3.csv` is stored as plain (uncompressed) CSV so the
  official evaluator and `verify_results.py` can read it directly; its MD5 and size are recorded in
  `results_v3.json → files`.

## 4. Leakage, selection and provenance audit

- **Pixels only at inference.** `method.detect(image)` takes a 2-D image array. The detector, the 140
  reliability features, the fallback and the CLI read no reference coordinates, noise level, scene ID,
  split label or file-name heuristic; the CLI uses `manifest.csv` only to select files and label output
  rows.
- **Scene-grouped splits and folds.** All 12 noise variants of a scene share one split
  (`sha256(group_id) % 5`). Reliability cross-validation uses GroupKFold on `group_id` (96 scenes) only;
  the 35-configuration feature/model grid was compared on validation out-of-fold composite
  `0.5·Spearman + 0.5·AUROC(failure)`; isotonic calibration was fitted on validation OOF5 predictions
  only. Test and experimental data were never used for fitting, selection, thresholds or calibration.
- **Detector selection.** The three checkpoints were trained on the declared 10,000-image archive
  (checkpoint 1) or on 80 validation scenes (checkpoints 2 and 3). Ensemble/TTA/threshold/refinement
  settings were selected on 16 held-out validation scenes (192 images); the chosen configuration is within
  4e-5 F1 of the best grid point. Test and experimental predictions were produced after the configuration
  was frozen.
- **Archive provenance.** `data/sources.json`, `NOTICE_ATTRIBUTION.md`, `submission_v3/NOTICE_ATTRIBUTION.md`,
  `submission_v3/models/v5_config.json` and the frozen results all agree: `dataset.pkl`, 5,981,153,392
  bytes, MD5 `475a89a994b175cf422228c4970fd1f2`, CC BY 4.0, Zenodo 10887716. The file was re-hashed and
  matched. No other external data, pretrained network or benchmark dataset was used.
- **Archive versus ladder disjointness.** Comparing all 500 ladder base scenes with all 10,000 archive
  images: 0 exact coordinate-set matches (coordinates rounded to 0.05 px) and 0 matches on a
  dihedral/translation-invariant nearest-neighbour-distance fingerprint. For the most similar candidate
  pairs, the maximum full-resolution image correlation is 0.793 (same-scene identity would be ≈ 1.0) and
  the maximum fraction of ladder references within 0.05 px of an archive reference is 3.5 % (one pair of
  coincidental matches; median 0). No archive image overlaps a ladder validation or test scene.
- **Model provenance.** Checkpoint MD5s match `submission_v3/NOTICE_ATTRIBUTION.md` and
  `results_v3.json → archive_provenance.checkpoints`; the shipped reliability joblib and
  `v5_config.json` match the frozen model selection record (`reliability_v5_model_selection.json`).

## 5. Evidence audits

- **Per-noise aggregation.** Per-noise F1, precision, recall and failure counts reproduce from
  `eval_ladder_test/per_image.csv` for all three methods. Per-noise mean error in the detailed table is the
  unweighted mean of per-image matched errors; the headline error is the pooled sum of matched distances /
  true positives (for example 0.559 vs 0.539 px at noise-11). The two estimators are labelled wherever
  they appear.
- **Reliability metrics.** Spearman, AUROC, AP, F1 MAE, high-confidence failures, the selective curve and
  the calibration bins were recomputed independently from `reliability_test_v3.csv` joined to
  `eval_ladder_test/per_image.csv`: all match section 3 of
  [`DETAILED_RESULTS.md`](DETAILED_RESULTS.md). The selective curve uses the convention
  sort by (−score, image_id), accept the top ⌈N·coverage⌉ images, and matches
  `results_v3.json → reliability.per_model_detail.v5_calibrated_delivered.selective`.
- **Tie diagnostic.** 3,849 / 4,848 test images (79.39 %) have F1 exactly 1.000. The continuous-score
  Spearman ceiling was estimated as Spearman(true F1 + 1e-6 noise, true F1) with SD < 1e-4 over 20 seeds:
  0.7068 on test and 0.6945 on validation. The capped variant (cap 0.995 chosen on validation OOF)
  reaches 0.7067 validation / 0.7404 test with one high-confidence failure and is not delivered. At the
  cap, 314 F1 = 1.000 images fall below it and 205 F1 < 1 images rise above it, so the residual gap is a
  genuine model limitation, not only the tie structure.
- **Experimental region audit.** The region table in `DETAILED_RESULTS.md` restricts both predictions and
  references to the interior (> 5 px) or border ring (≤ 5 px) before 2 px maximum-cardinality matching.
  Interior precision is 1.000 for both the earlier baseline (664/664) and the delivered detector
  (677/677); interior F1 is 0.9881 and 0.9978 respectively. All 36 delivered false positives lie at border
  distance 0.14–2.12 px. The 6 px cut analysis removes 83 predictions (TP 653, FP 0, FN 49: precision
  1.000, recall 0.9302, F1 0.9638).
- **Sparsity scan.** Exact-zero fraction and unique-value count were computed for all 4,848 test images
  (`submission_outputs_v3/figures/fig4_test_sparsity.csv`): 131 images have ≥ 85 % exact-zero pixels,
  26 of them fail (19.8 %), and 0 of the other 4,717 fail. All 26 failures have zero fraction in
  [0.8731, 0.9960] and 2–6 unique values. Among non-sparse images the minimum F1 is 0.8333. The noise
  distribution of the 131 sparse images: noise-11 83, noise-10 37, noise-09 9, noise-08 2.
- **Column-level enhancement audit.** The paired audit uses scene-level bootstrap intervals (resampling
  the 96 scenes, not individual noise variants) and compares identical finders. Contingency counts,
  weak/crowded fractions and common-column localisation were recomputed from the audit CSVs and match
  section 4 of `DETAILED_RESULTS.md`. The same-687-column experimental error is 0.4134 px weighted
  (0.4166 unweighted) for raw_same versus 0.2605 px for E, a −37 % reduction.
- **Figure consistency.** `scripts/make_figures_v3.py` asserts internal consistency when rebuilding the
  five evidence figures: per-noise aggregation against `results_v3.json`, selective curves against
  `per_model_detail.*.selective`, sparsity counts 131 / 26 / 0, region metrics against the region audit,
  36 false positives with maximum border distance < 6 px, and experimental ρ = 0.2531.

## 6. Known borderline items and disclosures

- **High-confidence boundary.** The 0-high-confidence-failure result for the delivered score depends on
  isotonic calibration moving one image (`00301-noise-11`, F1 0.7647) from raw 0.9017 to 0.8996, 0.0004
  below 0.90. Raw and calibrated values are both reported.
- **Validation sample size and overlap.** Validation has only 7 failures in 6 scenes, so validation OOF
  AUROC/AP rest on few events; test (26 failures) carries more weight. Two ensemble members saw 960 of
  the 1,152 validation images during training, and the reliability model was fitted on all 1,152
  validation images (including those scenes), so validation OOF numbers are mildly optimistic as estimates
  for a fully unseen pipeline. Test values are the clean estimates and are higher (ρ 0.6378 vs 0.6059).
- **Experimental n = 10.** All ten images pass, so the selective curve is degenerate; the reliability
  rank correlation is not significant (calibrated ρ = +0.2531, p = 0.480; Fisher 95 % CI [−0.448, 0.761]).
  No transfer of the reliability score to real experimental images is claimed.
- **Per-noise error estimator.** Per-noise error in the noise-ladder table is the mean of per-image errors,
  while the headline error is pooled sum-distance / TP. Both are reported with their definitions.
- **Earlier-baseline exploration.** The earlier Gaussian baseline (v2, kept in `legacy_v2/`) had a test
  exploration with σ = 1.2 before its σ = 1.5 configuration was selected on validation; this is documented
  in `legacy_v2/docs/SUMMARY_1.18.md`. No delivered configuration, threshold, feature, model or
  calibration used test or experimental data.
- **Unvalidated hypothesis.** The noise-dependent smoothing optimum (section 4.3 of
  `DETAILED_RESULTS.md`) suggests a label-free roughness/SNR gate; it is not part of the delivered
  detector and was not evaluated on test or experimental data.
- **Data limits.** Synthetic images are procedural Gaussian lattices, not multislice or electron-dose
  simulations; scores measure agreement with the provided references, not physical accuracy. Experimental
  references are approximate and omit part of the border columns. No pixel calibration is provided, so
  errors are in pixels. No out-of-domain benchmark was evaluated.

## 7. Reproduce the checks

```bash
python scripts/verify_results.py          # groups A, B, C; ~10-20 s; ~8 s here
python scripts/verify_results.py --no-model   # skip the torch/sklearn/joblib smoke test
python -m pytest tests -q                 # starter harness + release tests
```

For the full end-to-end reproduction (data download and preparation, detector and fallback runs, official
scoring, figure regeneration) see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).
