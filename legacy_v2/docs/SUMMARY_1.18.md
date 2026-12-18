# Can we trust the atoms? Reliability-aware atomic-column detection in enhanced STEM images

**Team:** MoteForge — Peter Zhou, Houxi Zhou · **Code:** https://github.com/AIxiaolong275/mic-hackathon-3-118-trustworthy-atoms · **Current release:** [README.md](../../README.md)

### Problem
A cleaner-looking atomic-resolution STEM image can still give a wrong structural measurement:
enhancement may add, remove or shift apparent atomic columns. We build a workflow that (i) locates
atomic columns with one fixed atom finder on raw and enhanced images, (ii) detects where enhancement
changes column detection/positions, and (iii) estimates from image pixels alone which images are
reliable enough to measure. Data: public ParticleLocSeg (500 procedural synthetic scenes × 12 noise
variants; scene-grouped deterministic split: 96 validation scenes / 1152 images, 404 test scenes /
4848 images) plus 10 experimental STEM images with approximate reference columns. All numbers use
the shared 2-pixel matching tolerance and the F1 ≥ 0.8 image-success threshold.

### Method (frozen on validation; no test/experimental data used for fitting)
- **Detector.** Local maxima on 1–99 % intensity-scaled images after Gaussian smoothing
  (σ = 1.5 px), minimum separation 2 px, peak threshold 0.15, local-centroid sub-pixel refinement.
  Settings were selected on ladder-500 validation by a rule fixed before looking at test: maximise
  pooled validation F1, tie-break fewer failed images (F1 < 0.8), then lower matched error.
  (Disclosure: an early 30-scene validation grid also preferred σ = 1.5; a later exploration
  compared σ = 1.2 on test and used it temporarily. We removed that test-based selection; both
  configurations are reported below.)
- **Reliability model.** 19 pixel-only features per image from a fixed diagnostic detector (no
  ground truth): relative contrast (p99−p1)/(p99+p1), noise, log-SNR, detection count,
  prominence/peak/curvature quantiles, weak/low-SNR fractions, raw-vs-smoothed and multi-scale
  agreement, nearest-neighbour distance, border fraction, confidence quantiles. An
  ExtraTreesRegressor (400 trees, min leaf 4) trained on the 1152 validation images predicts the
  final detector's per-image F1. Scale-invariant contrast and log-SNR were chosen because raw
  intensity units differ by orders of magnitude between synthetic (≤100) and experimental (≈10⁴)
  images. Validation uses scene-grouped out-of-fold (OOF) prediction; in-sample fit is diagnostic
  only.

### Results

| Configuration (σ, min-dist, threshold) | val 1152: F1 / err px / fail | test 4848: F1 / err px / fail |
|---|---:|---:|
| starter raw (0, 4, 0.25) | 0.8296 / 0.737 / 307 | 0.8288 / 0.738 / 1327 |
| starter Gaussian 1.0 (1.0, 4, 0.25) | 0.9596 / 0.459 / 21 | 0.9558 / 0.461 / 126 |
| tuned **raw** control (0, 3, 0.20) | 0.6519 / 0.738 / 504 | 0.6588 / 0.740 / 2111 |
| Gaussian 1.2, md3, th0.20 (exploration) | 0.9736 / 0.427 / 17 | 0.9723 / 0.430 / 62 |
| Gaussian 1.5, md3, th0.15 | 0.9764 / 0.394 / 14 | 0.9742 / 0.401 / 63 |
| **FINAL: Gaussian 1.5, md2, th0.15** | **0.9792 / 0.400 / 14** | **0.9783 / 0.408 / 47** |

- **Experimental (10 images):** final F1 **0.9502**, mean matched error **0.260 px**, 0 failures
  (starter raw 0.9436 / 0.410; starter Gaussian 1.0 0.9274 / 0.261).
- **Attribution.** Raw→starter Gaussian 1.0 isolates pure smoothing (F1 +0.127 test); the tuned raw
  control shows lowering the threshold without smoothing is harmful (F1 0.659). The final gain over
  starter Gaussian 1.0 mixes smoothing and parameter changes; it is not attributed to denoising
  alone. On experimental images smoothing alone lowers F1 (0.944→0.927).
- **Reliability (test 4848):** learned reliability vs true F1 **Spearman +0.419** (scene-cluster
  bootstrap 95 % CI 0.367–0.469; heuristic local-prominence confidence +0.026; scene-mean +0.546;
  per-noise Spearman 0.18–0.56). Validation: in-sample +0.880 (diagnostic), scene-grouped OOF
  **+0.372 (5-fold) / +0.368 (10-fold)**. Selective failure rate at coverage 25/50/75/100 % =
  **0 / 0 / 0.0008 / 0.0097** (learned) vs 0.035 / 0.019 / 0.013 / 0.0097 (heuristic); accepted
  mean matched error rises with coverage (0.283 → 0.321 → 0.363 → 0.408 px). Calibration:
  predicted < 0.8: n = 36, true F1 0.606, failure rate 86 %; ≥ 0.99: n = 1754, true F1 0.992,
  failure 0 %; 11 of 47 failing images still have reliability ≥ 0.9.
- **Experimental reliability transfer is not significant:** 10 images, all pass F1 ≥ 0.8
  (0.901–0.974), so the selective curve carries no information; ranking Spearman **+0.285
  (p = 0.43)** (heuristic +0.103). The worst-F1 image (00007, F1 0.901, 14 extra columns) is ranked
  8/10 (reliability 0.94); synthetic-trained reliability is compressed to 0.94–0.98 on real images.

### Failure discussion and scientific interpretation
- Synthetic failures are noise-dominated: 33 of 47 failed test images are at noise-11 and 11 at
  noise-10 (noise-11 pooled F1 0.922, 2191 missing vs 1614 extra columns; noise-00 F1 0.992). The
  lowest-F1 test image (F1 0.189) is correctly flagged (reliability 0.39). Experimental failure
  00007 (14 extra columns) is not flagged — a genuine failure of confidence transfer.
- Cause: raw contrast was 9.8×10³–2.1×10⁴ on experimental images vs ≤100 synthetic, and
  near-zero noise gave SNR up to 10²⁴ in saturated synthetic images. Switching to relative
  contrast and log-SNR improved experimental ranking from ≈0.03 to +0.28 (still n = 10).
- The data show that Gaussian enhancement with frozen settings improves pooled detection and
  localization on synthetic scenes and the 10 experimental images, and that pixel-only reliability
  ranks held-out synthetic images and supports selective review. They do not show that reliability
  transfers to experimental images, that ParticleLocSeg has a physical per-image calibration, or
  that matches to approximate references establish exact atomic positions; the synthetic scenes are
  procedural Gaussian lattices, not a dose simulation.

### Reproducibility and "What to submit" mapping
`submission/method.py` (final method), `experiments/build_submission.py` (rebuilds all artifacts and
re-runs the official evaluator, ≈5 min), `docs/REPRODUCIBILITY.md`, `docs/VIDEO_SCRIPT_1.18.md`,
`notebooks/02_submission_walkthrough.ipynb` (executed), `submission_outputs/` (predictions, official
eval dirs, `results.json`, `figures/fig1–5`). Only public ParticleLocSeg (CC BY 4.0, DOI
10.5281/zenodo.10887716) is used; no external training data, pre-trained model or Wei benchmark;
starter code MIT (DL4EM).
1. Runnable method + environment: `submission/method.py`, `README.md`, `docs/REPRODUCIBILITY.md`.
2. Coordinates + image confidence CSV: `submission_outputs/predictions_*.csv`.
3. Full-coverage + reliability-vs-coverage incl. failures: `results.json`, `eval_*/`, fig1, fig2, fig5.
4. Original/enhanced/reference/prediction/**unreliable regions** figure + failure discussion:
   fig3 (per-column confidence, red rings < 0.5), fig4, and the section above.
5. Scientific interpretation: above; executable walkthrough: `notebooks/02_submission_walkthrough.ipynb`.
