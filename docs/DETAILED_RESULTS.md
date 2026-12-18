# Detailed results

Full tables behind the README summary for the delivered method (heatmap ensemble v3 + reliability v5)
and the fixed-finder enhancement audit. Every detection number uses the official scorer
(`atoms_challenge.cli evaluate`): 2 px maximum-cardinality one-to-one matching, pooled F1, mean matched
Euclidean distance over matched columns only, and failure = per-image F1 < 0.8. The frozen results object
is [`submission_outputs_v3/results_v3.json`](../submission_outputs_v3/results_v3.json); the per-image
evaluation CSVs are under [`submission_outputs_v3/eval_*/`](../submission_outputs_v3/eval_ladder_test/per_image.csv);
the figure provenance is in [`FIGURES.md`](FIGURES.md).

## 1. Splits and scoring protocol

- **Validation:** ladder-500 validation split, 96 scenes × 12 noise/quantisation variants = **1,152 images**
  (development only: detector selection, thresholds, reliability features, model and calibration).
- **Test:** ladder-500 test split, 404 scenes × 12 = **4,848 images** (404 per noise level, noise-00
  cleanest → noise-11 noisiest), evaluated once with the frozen configuration.
- **Experimental:** **10 STEM images** with approximate reference columns, evaluated once with the frozen
  configuration and never used for tuning. Reported separately from the synthetic splits.
- All 12 variants of a scene stay in one split (`sha256(group_id) % 5`).
- **F1** = 2TP / (2TP + FP + FN), pooled over images; precision and recall are pooled in the same way.
  **Mean matched error** is the mean Euclidean distance over matched pairs only (sum of matched distances /
  TP); matched-only error must be read with the detection scores because the matched set changes when a
  method abstains on hard columns. Where a per-noise table gives the mean of per-image errors, it is
  labelled as such.
- **Per-method operating points** are fixed: starter raw (σ 0, md 4, th 0.25), starter Gaussian
  (σ 1.0, md 4, th 0.25), earlier Gaussian baseline (σ 1.5, md 2, th 0.15), classical_v3 fallback (local
  shot-noise map, matched Gaussian σ 1.48, CFAR z-score, lattice-disk NMS, weighted centroid), and the
  delivered heatmap ensemble (three TinyUNet models, 4× rotation TTA, threshold 0.35, disk NMS 2.5 px,
  weighted-centroid refinement). None was tuned on test or experimental data.

## 2. Detection results

### 2.1 Pooled results on all three splits

| Split | Method | F1 | Precision | Recall | Mean error (px) | Failed images |
|---|---|---:|---:|---:|---:|---:|
| Validation, 1,152 | earlier Gaussian baseline (v2) | 0.979224 | 0.989366 | 0.969288 | 0.399584 | 14 |
| Validation, 1,152 | classical_v3 fallback | 0.981261 | 0.987114 | 0.975476 | 0.360840 | 12 |
| Validation, 1,152 | **heatmap v3 ensemble** | **0.991931** | **0.992094** | **0.991768** | **0.274070** | **7** |
| Test, 4,848 | starter raw baseline | 0.828818 | — | — | 0.738385 | 1,327 |
| Test, 4,848 | starter Gaussian σ 1.0 baseline | 0.955824 | — | — | 0.460918 | 126 |
| Test, 4,848 | earlier Gaussian baseline (v2) | 0.978258 | 0.988196 | 0.968519 | 0.407826 | 47 |
| Test, 4,848 | classical_v3 fallback | 0.980005 | 0.985456 | 0.974614 | 0.373641 | 48 |
| Test, 4,848 | **heatmap v3 ensemble** | **0.992117** | **0.991811** | **0.992424** | **0.278338** | **26** |
| Experimental, 10 | starter raw baseline | 0.943554 | — | — | 0.410285 | 0 |
| Experimental, 10 | starter Gaussian σ 1.0 baseline | 0.927350 | — | — | 0.260934 | 0 |
| Experimental, 10 | earlier Gaussian baseline (v2) | 0.950207 | 0.923387 | 0.978632 | 0.260404 | 0 |
| Experimental, 10 | classical_v3 fallback | 0.955326 | 0.922975 | 0.990028 | 0.233912 | 0 |
| Experimental, 10 | **heatmap v3 ensemble** | **0.973574** | **0.951087** | **0.997151** | **0.165577** | **0** |

Confusion counts: test heatmap v3 295,512 TP / 2,440 FP / 2,256 FN (297,952 prediction rows); experimental
heatmap v3 700 TP / 36 FP / 2 FN (738 prediction rows, 702 references); experimental earlier baseline
687 TP / 57 FP / 15 FN (744 prediction rows).

### 2.2 Test noise ladder (404 images per level)

| Noise | Earlier baseline F1 / fails | classical_v3 F1 / fails | **heatmap v3 F1 / fails** | heatmap v3 P / R | heatmap v3 mean per-image err (px) |
|---|---:|---:|---:|---:|---:|
| noise-00 (cleanest) | 0.99161 / 0 | 0.99360 / 0 | **0.99931 / 0** | 0.99923 / 0.99940 | 0.115 |
| noise-01 | 0.99117 / 0 | 0.99316 / 0 | **0.99919 / 0** | 0.99927 / 0.99911 | 0.138 |
| noise-02 | 0.99059 / 0 | 0.99263 / 0 | **0.99891 / 0** | 0.99899 / 0.99883 | 0.162 |
| noise-03 | 0.99010 / 0 | 0.99239 / 0 | **0.99889 / 0** | 0.99879 / 0.99899 | 0.188 |
| noise-04 | 0.98900 / 0 | 0.99056 / 0 | **0.99821 / 0** | 0.99799 / 0.99843 | 0.214 |
| noise-05 | 0.98733 / 0 | 0.98921 / 0 | **0.99762 / 0** | 0.99738 / 0.99786 | 0.241 |
| noise-06 | 0.98489 / 1 | 0.98649 / 0 | **0.99682 / 0** | 0.99670 / 0.99694 | 0.271 |
| noise-07 | 0.98357 / 0 | 0.98539 / 0 | **0.99571 / 0** | 0.99513 / 0.99629 | 0.305 |
| noise-08 | 0.97952 / 0 | 0.98057 / 0 | **0.99361 / 0** | 0.99335 / 0.99387 | 0.345 |
| noise-09 | 0.97129 / 2 | 0.97161 / 3 | **0.98948 / 0** | 0.98980 / 0.98916 | 0.398 |
| noise-10 | 0.95732 / 11 | 0.95816 / 10 | **0.98251 / 4** | 0.98235 / 0.98267 | 0.461 |
| noise-11 (noisiest) | 0.92243 / 33 | 0.92587 / 35 | **0.95521 / 22** | 0.95292 / 0.95752 | 0.559 |
| **Total failures** | **47** | **48** | **26** | — | pooled 0.278 |

The per-noise error is the unweighted mean of per-image matched errors (`results_v3.json → test_per_noise`);
the headline 0.278 px is the pooled sum of matched distances / true positives. The two definitions differ
by ≤ 0.02 px at noise-11. Earlier-baseline precision/recall: 0.99947 / 0.98388 at noise-00 and
0.93341 / 0.91170 at noise-11. classical_v3 precision/recall: 0.99805 / 0.98920 at noise-00 and
0.93724 / 0.91477 at noise-11. Heatmap v3 has 0 failures at noise-00 through noise-09, 4 at noise-10 and
22 at noise-11.

### 2.3 The raw controls: pooled numbers versus the per-noise crossover

The **retuned raw control** (σ 0, md 3, th 0.20; the report calls it "tuned raw") is the strongest
no-enhancement configuration at the clean end of the validation ladder (noise-00 F1 0.9932, slightly above
Gaussian E at 0.9915). With one global threshold across all 12 noise levels, however, it produces many
false positives on high-noise images and its pooled F1 is low: validation F1 0.6519 / 0.738 px / 504
failures; test F1 0.6589 / 0.740 px / 2,111 failures; experimental F1 0.9436 / 0.415 px / 0 failures.
The pooled F1 of the starter raw baseline (0.8288 on test) is higher because its stricter settings
(md 4, th 0.25) trade recall for fewer high-noise false positives. These pooled numbers are therefore not
evidence that "raw beats tuned raw" or vice versa; the controlled comparison is the paired per-noise
contrast in section 4.2, where the smoothing strength is the only variable of interest and each noise
level is compared at the same operating point.

## 3. Reliability score (v5, delivered as `image_confidence`)

The score predicts the frozen detector's per-image F1 from 140 pixel-only, label-free features. Validation
values are scene-grouped out-of-fold (GroupKFold(5)); test and experimental values use the model fitted on
all 1,152 validation images, applied once. High-confidence ("hc") failure = score ≥ 0.90 and F1 < 0.8.

### 3.1 Score quality

| Split / score | Spearman ρ | AUROC (failure) | AP (failure) | F1 MAE | HC failures |
|---|---:|---:|---:|---:|---:|
| Validation OOF5, v5 raw | 0.5933 | 0.9996 | 0.9478 | 0.0041 | 0 |
| Validation OOF5, v5 calibrated (delivered) | 0.6059 | — | — | — | 0 |
| Validation OOF10, v5 raw (robustness) | 0.5991 | 0.9996 | — | 0.0041 | 0 |
| **Test, v5 calibrated (delivered)** | **0.6378** | **0.9996** | **0.9484** | **0.0042** | **0** |
| Test, v5 raw | 0.6311 | 0.9996 | 0.9505 | 0.0041 | 1 |
| Test, v4-E frozen (classical-E target) | 0.5223 | 0.9995 | 0.9231 | 0.0154 | 0 |
| Test, v3 baseline (19 features) | 0.3749 | 0.9992 | 0.8797 | 0.0182 | 0 |
| Test, heuristic mean heatmap peak height | 0.5482 | 0.9997 | 0.9447 | 0.1376 | 0 |
| Experimental (n = 10), v5 calibrated | +0.2531 (p = 0.48) | — | — | — | 0 |

The single raw-score high-confidence failure on test is `00301-noise-11` (raw score 0.9017, F1 0.7647);
isotonic calibration moves it to 0.8996, 0.0004 below the 0.90 boundary. The delivered score has 0
high-confidence failures (4,793 images score ≥ 0.90 and contain none; all 26 failures score < 0.90, max
0.8996). The minimum non-failure score is 0.5998.

### 3.2 Selective curve (test, n = 4,848; delivered score)

| Coverage | 25 % | 50 % | 75 % | 90 % | 95 % | 100 % |
|---|---:|---:|---:|---:|---:|---:|
| Accepted images | 1,212 | 2,424 | 3,636 | 4,364 | 4,606 | 4,848 |
| Failed images accepted | **0** | **0** | **0** | **0** | **0** | 26 |
| Accepted failure rate | 0 % | 0 % | 0 % | 0 % | 0 % | 0.54 % |
| Reliable yield (accepted and passing / all) | 0.25 | 0.50 | 0.75 | 0.90 | 0.95 | 0.9946 |
| Accepted mean per-image F1 | 0.9999 | 0.9999 | 0.9995 | 0.9982 | 0.9970 | 0.9918 |
| Pooled F1 of accepted images (official CLI) | 0.99995 | 0.99987 | 0.99952 | — | — | 0.99212 |
| Mean matched error of accepted images (px) | 0.17929 | 0.20308 | 0.22667 | — | — | 0.27834 |

The first failure enters at rank 4,794 (98.89 % cumulative coverage). Images are ranked by decreasing
delivered score, with image ID breaking ties.

### 3.3 Calibration of the delivered score (test)

| Delivered `image_confidence` bin | n | Mean score | Mean true F1 | Failure rate |
|---|---:|---:|---:|---:|
| [0.00, 0.50) | 12 | 0.396 | 0.418 | 100 % |
| [0.50, 0.80) | 14 | 0.659 | 0.716 | 78.6 % |
| [0.80, 0.90) | 29 | 0.869 | 0.859 | 10.3 % |
| [0.90, 0.95) | 71 | 0.929 | 0.923 | 0 % |
| [0.95, 0.98) | 326 | 0.969 | 0.967 | 0 % |
| [0.98, 0.99) | 278 | 0.986 | 0.988 | 0 % |
| [0.99, 1.00] | 4,118 | 0.999 | 0.999 | 0 % |

All 12 images at the isotonic calibration floor (0.396) fail. The low end is coarse: only 12 test images
score below 0.50 and 14 in [0.50, 0.80). The score ranks whole images; it is not a per-column probability
or uncertainty bar.

### 3.4 Tie bound and the capped variant

79.39 % of test images (and 80.30 % of validation images) have F1 exactly 1.000, so the true F1 has only
389 distinct values on test. A continuous score that splits the F1 = 1.000 tie group cannot exceed
Spearman ρ ≈ 0.7068 on test (0.6945 on validation). The delivered score does not optimise these ties
(ρ 0.638). Capping the score at 0.995 (chosen on validation OOF only) raises test ρ to 0.7404 and
validation ρ to 0.7067, but leaves one high-confidence failure; the capped variant is **not** delivered
(`results_v3.json → reliability.tie_aware_saturation`).

### 3.5 Experimental images (n = 10): no transfer claim

All ten images pass (F1 0.9324–0.9868). Delivered scores compress to 0.98128–0.99943. The rank correlation
between delivered score and true F1 is ρ = +0.2531, asymptotic p = 0.4804, permutation p = 0.4791
(two-sided, 100,000 permutations, seed 0), Fisher 95 % CI [−0.448, 0.761]: not significant. Raw v5 ρ is
+0.2364 (p = 0.511); v4-E −0.2727; v3 baseline +0.2242; heuristic mean peak height +0.2727 — all
non-significant at n = 10. Selective coverage on experimental is degenerate because nothing fails:
30 / 50 / 80 / 100 % coverage accept 3 / 5 / 8 / 10 images with 0 failures and pooled F1
0.9803 / 0.97695 / 0.97887 / 0.97357. The reliability score is validated on synthetic data only; transfer
to real experimental images is not established.

### 3.6 Per-column confidence (diagnostic, not the image-level score)

Per-column `confidence` in the prediction CSVs is the heatmap peak height at the decoded integer peak,
range (0.35, 1]; it is an uncalibrated detection-strength signal, not used by the scorer. On validation
(1,152 images, 69,949 detections, nearest reference within 2 px; this diagnostic matching is not the
official max-cardinality F1):

| Peak-height bin | Detections | Matched within 2 px | Matched fraction | Mean matched distance (px) |
|---|---:|---:|---:|---:|
| [0.35, 0.45) | 405 | 182 | 0.449 | 1.072 |
| [0.45, 0.55) | 625 | 439 | 0.702 | 0.955 |
| [0.55, 0.65) | 1,051 | 956 | 0.910 | 0.847 |
| [0.65, 0.75) | 2,733 | 2,692 | 0.985 | 0.640 |
| [0.75, 0.85) | 18,981 | 18,976 | 0.9997 | 0.344 |
| [0.85, 0.95) | 45,329 | 45,329 | 1.000 | 0.205 |
| [0.95, 1.00] | 825 | 825 | 1.000 | 0.092 |

Overall matched fraction 69,399 / 69,949 = 0.99214; AUROC of peak height for matched versus unmatched
detections 0.9913.

## 4. Enhancement science (validation ladder; 96 scenes × 12 noise levels)

All numbers in this section come from the paired audit of the classical finder (`enhancement_science.py`).
**E** = Gaussian σ 1.5, md 2, th 0.15 (the earlier Gaussian baseline); **raw_same** = σ 0, md 2, th 0.15;
**raw_tuned** = retuned raw, σ 0, md 3, th 0.20; **starter_raw** = σ 0, md 4, th 0.25; **G10** = starter
Gaussian σ 1.0, md 4, th 0.25.

### 4.1 Pooled validation metrics (1,152 images)

| Config | F1 | Precision | Recall | FP | FN | Mean error (px) | Failed images |
|---|---:|---:|---:|---:|---:|---:|---:|
| E (σ 1.5, md 2, th 0.15) | 0.9792 | 0.9894 | 0.9693 | 729 | 2,149 | 0.400 | 14 |
| raw_same (σ 0, md 2, th 0.15) | 0.3884 | 0.2418 | 0.9866 | 216,507 | 936 | 0.698 | 822 |
| raw_tuned (σ 0, md 3, th 0.20) | 0.6519 | 0.4932 | 0.9612 | 69,113 | 2,715 | 0.738 | 504 |
| starter_raw (σ 0, md 4, th 0.25) | 0.8296 | 0.7487 | 0.9300 | 21,836 | 4,899 | 0.737 | 307 |
| G10 (σ 1.0, md 4, th 0.25) | 0.9596 | 0.9891 | 0.9318 | 716 | 4,775 | 0.459 | 21 |

### 4.2 Paired per-noise contrast: E versus the retuned raw control

ΔF1 is the mean per-image F1 difference (E − raw_tuned) over the 96 scenes at each noise level, with a
scene-bootstrap 95 % CI (resampling scenes); wins/losses count scenes. Pooled F1 differs from the mean
per-image difference because F1 is not additive.

| Noise | E pooled F1 | raw_tuned pooled F1 | ΔF1 vs raw_tuned | wins / losses | 95 % CI | vs raw_same Δ |
|---|---:|---:|---:|---:|---|---:|
| noise-00 | 0.9915 | 0.9932 | **−0.0017** | 10 / 24 | [−0.0035, 0.0] | +0.0051 |
| noise-01 | 0.9915 | 0.9908 | +0.0014 | 24 / 26 | [−0.0015, +0.0043] | +0.0483 |
| noise-02 | 0.9910 | 0.9806 | +0.0147 | 49 / 24 | [0.0088, 0.0211] | +0.1236 |
| noise-03 | 0.9909 | 0.9618 | +0.0347 | 78 / 10 | [0.0266, 0.0435] | +0.2121 |
| noise-04 | 0.9895 | 0.9313 | +0.0667 | 92 / 3 | [0.0542, 0.0817] | +0.3206 |
| noise-05 | 0.9889 | 0.8785 | +0.1260 | 96 / 0 | [0.1079, 0.1459] | +0.4382 |
| noise-06 | 0.9867 | 0.8017 | +0.1956 | 96 / 0 | [0.1719, 0.2225] | +0.5263 |
| noise-07 | 0.9847 | 0.7146 | +0.2838 | 96 / 0 | [0.2558, 0.3152] | +0.5968 |
| noise-08 | 0.9807 | 0.5830 | +0.3850 | 96 / 0 | [0.3533, 0.4203] | +0.6564 |
| noise-09 | 0.9721 | 0.4741 | +0.4594 | 96 / 0 | [0.4249, 0.4947] | +0.7299 |
| noise-10 | 0.9616 | 0.3703 | +0.5544 | 96 / 0 | [0.5175, 0.5907] | +0.7620 |
| noise-11 | 0.9209 | 0.3075 | +0.5923 | 93 / 3 | [0.5505, 0.6310] | +0.7277 |

Against **raw_same** (the same finder with smoothing off), E is better at every noise level on scene means:
0 scenes have a negative mean ΔF1; 47 of 1,152 individual images lose (32 at noise-00, 11 at noise-01,
2 at noise-11). At noise-00 raw_same has 123 FP versus 0 for E; at noise-11, 49,452 versus 355. The
apparent "raw is better at low noise" result is against the *retuned* raw control (md 3, th 0.20), not
against raw without retuning.

### 4.3 Enhancement strength: σ dose–response (validation, md 2, th 0.15)

| σ | noise-00 F1 (P / R) | noise-06 F1 (P / R) | noise-11 F1 (P / R) | mean error px (00 / 06 / 11) |
|---:|---|---|---|---|
| 0.00 | 0.9874 (0.979 / 0.996) | 0.4667 (0.305 / 0.992) | 0.1818 (0.101 / 0.948) | 0.177 / 0.779 / 0.986 |
| 0.75 | **0.9953** (0.996 / 0.994) | 0.9439 (0.901 / 0.991) | 0.6428 (0.494 / 0.919) | 0.169 / 0.580 / 0.933 |
| 1.00 | **0.9953** (0.998 / 0.992) | 0.9795 (0.971 / 0.988) | 0.7922 (0.699 / 0.915) | 0.173 / 0.485 / 0.860 |
| 1.20 | 0.9948 (1.000 / 0.990) | **0.9878** (0.991 / 0.985) | 0.8816 (0.853 / 0.912) | 0.179 / 0.433 / 0.796 |
| 1.50 | 0.9915 (1.000 / 0.983) | 0.9867 (0.997 / 0.977) | 0.9209 (0.937 / 0.905) | 0.199 / 0.391 / 0.712 |
| 1.80 | 0.9868 (1.000 / 0.974) | 0.9806 (0.998 / 0.964) | **0.9238** (0.963 / 0.888) | 0.234 / 0.385 / **0.660** |
| 2.20 | 0.9715 (0.999 / 0.946) | 0.9648 (0.998 / 0.934) | 0.9055 (0.969 / 0.850) | 0.303 / 0.419 / 0.645 |

The F1-maximising smoothing rises with noise: σ ≈ 0.75–1.0 at noise-00, σ ≈ 1.2–1.5 at noise-06,
σ ≈ 1.5–1.8 at noise-11. A fixed σ = 1.5 is over-smoothed when clean and slightly under-smoothed at the
highest noise. A label-free roughness/SNR gate (σ ≈ 1.0 clean → 1.5–1.8 rough) is a hypothesis for future
work; it was not tuned or deployed in the delivered detector.

### 4.4 Failure anatomy at the column level

Audit subset: noise-00, -03, -06, -09, -10, -11 (576 validation images, 34,986 reference columns).

- **E versus raw_same contingency:** matched by both 33,219; E-only 374; raw-only 1,092; neither 301.
  E misses 1,393 references (3.98 %) versus 301 (0.86 %) for raw_same. On the same subset, false positives:
  E 621, raw_same 143,254, raw_tuned 52,688.
- **What E erases** (the 1,092 references matched by raw_same but missed by E): **71.7 % weak columns**
  (raw scaled peak at the reference < 0.35), **22.1 % crowded or merged** (neighbour < 8 px or a prediction
  within 2–5 px shifted toward a neighbour), 2.2 % border, 4.0 % other. Among E's 1,393 misses overall:
  73.8 % weak, 19.7 % crowded/merged, 3.2 % border, 3.3 % other.
- **Crowding penalty:** for references with a neighbour within 8 px (4,866 references), E misses **14.6 %**
  versus **4.0 %** for raw_same; outside crowded regions E misses 2.3 % versus 1.6 %.
- **What E gains:** at noise-00 only 1 column is gained versus 74 lost; at noise-09 103 gained vs 188 lost;
  noise-10 99 vs 239; noise-11 126 vs 376.
- **Localisation on common columns** (matched by both, 33,219 references): E improves error on 21,189,
  worsens on 5,418, unchanged on 6,612. Mean error on common matches, E vs raw_same: 0.198 vs 0.181 px
  (noise-00), 0.280 vs 0.604 (noise-03), 0.391 vs 0.790 (noise-06), 0.549 vs 0.922 (noise-09), 0.730 vs
  0.990 (noise-11). Because E's matched set excludes the 1,092 weak/crowded references, matched-only error
  flatters E slightly; the statement that E localises common columns better from noise-03 onward and
  abstains on weak/crowded columns is the accurate reading.

### 4.5 Experimental raw versus enhanced (10 images, 702 approximate references)

| Config | F1 | Precision | Recall | TP / FP / FN | Mean error (px) |
|---|---:|---:|---:|---:|---:|
| E (σ 1.5, md 2, th 0.15) | **0.9502** | 0.9234 | 0.9786 | 687 / 57 / 15 | **0.260** |
| raw_same (σ 0, md 2, th 0.15) | 0.9151 | 0.8507 | 0.9900 | 695 / 122 / 7 | 0.417 |
| raw_tuned (σ 0, md 3, th 0.20) | 0.9436 | 0.9122 | 0.9772 | 686 / 66 / 16 | 0.415 |
| starter_raw (σ 0, md 4, th 0.25) | 0.9436 | 0.9236 | 0.9644 | 677 / 56 / 25 | 0.410 |
| G10 (σ 1.0, md 4, th 0.25) | 0.9274 | 0.9274 | 0.9274 | 651 / 51 / 51 | 0.261 |
| E12 (σ 1.2, md 3, th 0.15) | 0.9529 | 0.9272 | 0.9801 | 688 / 54 / 14 | 0.260 |
| E18 (σ 1.8, md 2, th 0.15) | 0.9464 | 0.9252 | 0.9687 | 680 / 55 / 22 | 0.275 |

E removes false positives (122 → 57) at the cost of 8 true columns (695 → 687). On the same 687 columns
matched by both E and raw_same, mean error is 0.2605 px (E) versus 0.4166 px (raw_same), a 37 % reduction
that is not a matched-set artefact. The experimental σ dose–response at md 2, th 0.15 is flat and broad:
F1 0.915 (σ 0) → 0.943 (0.75) → 0.947 (1.0) → 0.948 (1.2) → 0.950 (1.5) → 0.946 (1.8) → 0.935 (2.2);
recall falls 0.990 → 0.979 → 0.942; mean error 0.417 → 0.260 → 0.344.

## 5. Experimental per-image results (heatmap v3)

| Image | Earlier baseline F1 | **v3 F1** | v3 TP / FP / FN | v3 mean error (px) | Delivered score |
|---|---:|---:|---:|---:|---:|
| experimental-00000 | 0.9559 | 0.9851 | 66 / 2 / 0 | 0.186 | 0.99867 |
| experimental-00001 | 0.9669 | 0.9868 | 75 / 2 / 0 | 0.125 | 0.99522 |
| experimental-00002 | 0.9455 | 0.9756 | 80 / 4 / 0 | 0.190 | 0.99610 |
| experimental-00003 | 0.9452 | 0.9790 | 70 / 3 / 0 | 0.144 | 0.99943 |
| experimental-00004 | 0.9600 | 0.9677 | 60 / 3 / 1 | 0.120 | 0.99610 |
| experimental-00005 | 0.9618 | 0.9767 | 63 / 3 / 0 | 0.103 | 0.99943 |
| experimental-00006 | 0.9640 | 0.9857 | 69 / 2 / 0 | 0.234 | 0.99522 |
| experimental-00007 | 0.9007 | 0.9324 | 69 / 10 / 0 | 0.180 | 0.98128 |
| experimental-00008 | 0.9740 | 0.9740 | 75 / 3 / 1 | 0.176 | 0.99452 |
| experimental-00009 | 0.9324 | 0.9733 | 73 / 4 / 0 | 0.185 | 0.99610 |

v3 is higher on 9/10 images and ties on `00008`. Recall is 1.000 on 8/10 images; the two misses total.
Per-image FP counts are 2, 2, 4, 3, 3, 3, 2, 10, 3, 4 (= 36). Experimental delivered scores span
0.98128–0.99943; note that the worst image (`00007`, F1 0.9324) still scores 0.981, consistent with the
non-significant ranking reported in section 3.5.

### 5.1 Region analysis: interior versus border ring

Regions are assigned by position; predictions and references are both restricted to the region before 2 px
maximum-cardinality matching.

| Region | Method | Predictions | References | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| interior (> 5 px) | earlier baseline | 664 | 680 | 664 | 0 | 16 | 1.0000 | 0.9765 | **0.9881** |
| interior (> 5 px) | **heatmap v3** | 677 | 680 | 677 | 0 | 3 | **1.0000** | 0.9956 | **0.9978** |
| border ring (≤ 5 px) | earlier baseline | 80 | 22 | 22 | 58 | 0 | 0.2750 | 1.0000 | 0.4314 |
| border ring (≤ 5 px) | heatmap v3 | 59 | 22 | 22 | 37 | 0 | 0.3729 | 1.0000 | 0.5432 |

One matched pair in the full matching has a border-ring prediction matched to an interior reference, so
677 + 22 = 699 region-restricted pairs appear versus 700 full TP. The "interior F1 0.9881" often quoted for
an enhanced classical finder is the **earlier baseline**; the delivered heatmap v3 interior F1 is 0.9978.

All 36 v3 false positives lie within 2.12 px of the frame edge (minimum 0.14 px; 35 within 2 px, 36 within
3 px; none beyond 5 px). Dropping every prediction within 6 px of the frame removes 83 predictions and
leaves TP 653, FP 0, FN 49: precision 1.000, recall 0.9302, F1 0.9638. The two missed references in the
full matching are at border distances 16.50 and 17.65 px. The residual gap to F1 = 1 is therefore a
border-annotation effect of the approximate references, not an interior error of the detector.

## 6. Detector details and selection

- **Architecture:** TinyUNet, base 8 channels, depth 2, GroupNorm + SiLU, 29,481 parameters per model.
- **Ensemble:** equal-weight mean of the heatmaps of three checkpoints, each with 4× rotation TTA
  (0°, 90°, 180°, 270°). Input 1–99 % percentile scaling with span floored at 5 % of the dynamic range;
  decode threshold 0.35; disk NMS radius 2.5 px; weighted-centroid refinement (radius 2.5 px, 2 passes,
  heatmap weights).
- **Checkpoints:** `arch_unet8d2_a` (archive model, step 6000), `ft_unet8d2_a` (fine-tuned from the archive
  best checkpoint on 80 validation scenes / 960 images, best step 601), `unet8d2_a` (80 validation scenes
  only, step 1738).
- **Archive model on its own hold-out:** 500 archive images (of the 10,000-image ParticleLocSeg training
  archive, split 9,500 train / 500 hold-out), best checkpoint step 4501 at threshold 0.45, refine radius
  2.5, no TTA: F1 0.9976, precision 0.9983, recall 0.9969, 0.2057 px, 0 failures. The submitted step-6000
  checkpoint evaluated during training (threshold 0.30, refine radius 1.5, no TTA) scored 0.9969.
- **Zero-shot transfer to validation:** the archive-only model on validation holdout-192 scores 0.9903 /
  0.2987 px / 1 failure at threshold 0.40, radius 2.5 — a synthetic-to-synthetic domain gap that motivated
  the fine-tuned and validation-only ensemble members.
- **Configuration selection:** 16 held-out validation scenes (192 images), grid over model sets, TTA
  {0, 4, 8}, thresholds {0.35, 0.40, 0.45} and refine radius; chosen configuration: F1 0.99246, precision
  0.99364, recall 0.99128, 0.28397 px, 0 failures. It is within 4e-5 F1 of the best grid point.
- **All-1,152 validation caveat:** two ensemble members saw 960 of the 1,152 validation images during
  training, so the all-validation score (0.9919) is mildly optimistic; holdout-192 is the clean
  unseen-scene estimate. Test and experimental data were never used for training, selection, thresholds or
  calibration.

## 7. Figures

| File | Content |
|---|---|
| [`submission_outputs_v3/figures/fig1_example_v3.png`](../submission_outputs_v3/figures/fig1_example_v3.png) | One validation image, ensemble heatmap, references, confidence-coloured predictions and lower-trust flags |
| [`submission_outputs_v3/figures/fig2_noise_ladder_v3.png`](../submission_outputs_v3/figures/fig2_noise_ladder_v3.png) | Test noise ladder: pooled F1, precision/recall, failures and error for baseline, fallback and heatmap v3 |
| [`submission_outputs_v3/figures/fig3_reliability_v3.png`](../submission_outputs_v3/figures/fig3_reliability_v3.png) | Selective curves, calibration, score distribution and experimental ranking |
| [`submission_outputs_v3/figures/fig4_failure_gallery_v3.png`](../submission_outputs_v3/figures/fig4_failure_gallery_v3.png) | Worst failures (sparse quantised images) contrasted with a clean success |
| [`submission_outputs_v3/figures/fig5_experimental_v3.png`](../submission_outputs_v3/figures/fig5_experimental_v3.png) | Experimental per-image F1, interior/border regions, worst image and border distances of false positives |
| [`docs/figures/hero.png`](figures/hero.png) | README hero: validation image and heatmap, test noise ladder, reliability selective curve |
| [`docs/figures/architecture.png`](figures/architecture.png) | Pipeline schematic |

Captions, exact numbers and provenance for the five evidence figures are in [`FIGURES.md`](FIGURES.md).
