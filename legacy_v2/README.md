# legacy_v2 — earlier Gaussian baseline (reference only)

This directory holds the earlier classical Gaussian baseline of the Challenge 1.18 entry and its
evaluation outputs, kept so that the "earlier Gaussian baseline (v2)" rows in the comparison tables can be
traced, and because the figures plot its per-image evaluation CSVs. Nothing here is used by the delivered
heatmap ensemble, the reliability score or `scripts/verify_results.py`; the delivered method is in
[`../submission_v3/`](../submission_v3/) and [`../submission_outputs_v3/`](../submission_outputs_v3/), and
the top-level [`../README.md`](../README.md) describes the current results.

## What the earlier baseline was

A classical, hand-tuned finder on Gaussian-smoothed images plus a small learned reliability score:

- **Detector** (`submission/method.py`): 1–99 % scaled images, Gaussian σ = 1.5 px, minimum separation
  2 px, local-maximum threshold 0.15, 5 × 5 centroid refinement, selected on the ladder-500 validation
  split by pooled F1 → failed images → error.
- **Reliability**: 19 scale-invariant image features (relative contrast, log-noise/SNR, prominence and
  curvature quantiles, multi-scale agreement, confidence quantiles) and an ExtraTrees regressor predicting
  per-image F1, fitted on the 1,152 validation images (in-sample fit; no out-of-fold calibration).

## Earlier-baseline results (official scorer, 2 px matching, failure = F1 < 0.8)

| Split | F1 | Precision | Recall | Mean error (px) | Failures |
|---|---:|---:|---:|---:|---:|
| Validation, 1,152 images | 0.9792 | 0.9894 | 0.9693 | 0.400 | 14 |
| Test, 4,848 images | 0.9783 | 0.9882 | 0.9685 | 0.408 | 47 |
| Experimental, 10 images | 0.9502 | 0.9234 | 0.9786 | 0.260 | 0 |

These are the same numbers as the "earlier Gaussian baseline" rows in the headline table and in
`submission_outputs_v3/results_v3.json → headline`. The earlier baseline's own 19-feature reliability
score ranked test images with Spearman +0.419; it is not comparable to the delivered reliability v5 score
and is not part of the current claims.

## Contents

| Path | What it is |
|---|---|
| `README_v2.md` | the repository README as it stood at the earlier public commit (`77c2e34`) |
| `submission/method.py` | the earlier Gaussian detector + 19-feature reliability model (including its disclosure of a σ = 1.2 test exploration before the σ = 1.5 validation-selected configuration) |
| `docs/SUMMARY_1.18.md` | the 2-page write-up for the earlier baseline |
| `docs/VIDEO_SCRIPT_1.18.md` | the earlier baseline's video script |
| `notebooks/02_submission_walkthrough.ipynb` | the earlier walkthrough notebook (describes the earlier artifacts and paths; not maintained for this release) |
| `submission_outputs/eval_ladder_test/` | official-CLI evaluation on test (`per_image.csv`, `summary.json`, `selective.csv`) |
| `submission_outputs/eval_experimental/` | official-CLI evaluation on the 10 experimental images |
| `submission_outputs/predictions_experimental_tuned.csv` | earlier-baseline predictions on the 10 experimental images (88 KB) |

**Not included** (to keep the repository small): the 32.7 MB earlier test prediction CSV, the 2.1 MB
reliability table, the figures, the experiment scripts and their caches/JSON dumps, and the earlier
results.json. They are not needed for the delivered results and can be regenerated from the baseline
method if required. Paths inside `README_v2.md`, `docs/SUMMARY_1.18.md`, `docs/VIDEO_SCRIPT_1.18.md` and
the notebook refer to the earlier layout and are not maintained.
