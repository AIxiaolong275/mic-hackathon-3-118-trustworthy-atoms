# Can we trust the atoms? — technical summary (heatmap ensemble + reliability v5)

**Team MoteForge — Peter Zhou, Houxi Zhou** · **Challenge 1.18, Microscopy Hackathon 3** · **Code:** [`submission_v3/`](../submission_v3/) +
[`submission_outputs_v3/`](../submission_outputs_v3/) · **Report:** [`Final_Report.pdf`](Final_Report.pdf) ·
**Video:** [`Final_Video.mp4`](Final_Video.mp4) · **Date:** 2026-12-18

> Detailed companion to the 2-page report. Every number uses the official scorer on the frozen v3
> artifacts; `scripts/verify_results.py` re-checks the headline numbers from the shipped files.

## Problem and data

A cleaner-looking STEM image can still give a wrong structural measurement: enhancement can add,
shift or erase atomic columns. We pair a frozen atom-column detector with an image-level
reliability score and study when Gaussian enhancement helps or harms. Data are challenge-provided
ParticleLocSeg procedural synthetic lattices (500 scenes × 12 noise/quantisation variants;
deterministic scene-grouped split: **96 validation scenes / 1,152 images**, **404 test scenes /
4,848 images**) and **10 experimental STEM images with approximate references**. All scores use
official 2 px maximum-cardinality matching, pooled F1, mean matched error, and failure F1 < 0.8.
Validation was the only development split; ladder test and experimental were each run once with
frozen configurations.

## Method (frozen on validation only)

- **Detector (heatmap v3).** Equal-weight mean of three TinyUNet heatmap models (base 8, depth 2,
  29,481 parameters), 4-rotation TTA, 1–99 % scaled inputs, threshold 0.35, disk NMS radius 2.5 px,
  iterated weighted-centroid refinement on the mean heatmap (radius 2.5, 2 iterations). Models:
  `arch_unet8d2_a` (step 6000) trained on the **allowed ParticleLocSeg training archive** (Zenodo
  10887716, CC BY 4.0, `dataset.pkl` MD5 `475a89a994b175cf422228c4970fd1f2`, 10,000 images; archive
  holdout-500 F1 **0.9976**, error **0.2057 px**, 0 fails for `best.pt` step 4501 at th 0.45;
  the submitted `latest.pt` step 6000 scores 0.9969 at th 0.30), fine-tuned `ft_unet8d2_a` (step 601)
  and validation-80-only `unet8d2_a` (step 1738). Config selected on 16 validation holdout scenes
  (192 images: F1 **0.99246**, error **0.2840 px**, 0 fails); all-1,152 validation includes 960
  images seen by the two validation-80 models, so holdout-192 is the clean unseen-scene estimate.
- **Reliability v5.** ExtraTreesRegressor (150 trees, leaf 2, rs=0) predicting the heatmap
  detector's per-image F1 from **140 pixel-only, label-free features**: 116 v4 features
  (prominence/curvature/local-SNR/background-roughness, lattice/NN geometry, border fractions,
  raw-vs-Gaussian agreement, σ-stability 1.2/1.8, threshold-margin stability 0.12/0.18/0.22,
  permissive raw candidates, fitted-Gaussian residuals from the classical Gaussian finder), 19
  heatmap peak-height/count/NN/border statistics, 4 quantisation statistics (exact-zero fraction,
  log unique-value count, fraction at min/max), and `log((n_heatmap+1)/(n_classical+1))`. Feature
  set/model chosen by scene-grouped GroupKFold(5/10) OOF composite `0.5·Spearman + 0.5·AUROC(fail)`
  over 35 fixed configurations; refit on all 1,152 validation images; isotonic calibration (63
  blocks) fitted on validation OOF5 only and delivered as `image_confidence` in [0,1].
- **Fallback.** `classical_v3` (NumPy/SciPy only: local shot-noise map, matched Gaussian σ 1.48,
  CFAR z, lattice-disk NMS, iterated weighted centroid; no PyTorch, scikit-learn or joblib) needs no torch.
- **Dependencies.** The heatmap detector requires PyTorch at inference; reliability v5 requires
  scikit-learn and joblib; feature extraction and the fixed-finder analyses use NumPy and SciPy.
- **External data declaration.** The archive above is used to pretrain `arch_unet8d2_a` (and
  `ft_unet8d2_a` is initialised from it); no other external data, pretrained networks or Wei
  benchmark were used. Starter code MIT (DL4EM).

## Detection results (official CLI; full tables in `results_v3.json`)

| Split | Method | F1 | Precision | Recall | Mean err px | Failures |
|---|---|---:|---:|---:|---:|---:|
| val 1,152 | v2 baseline (Gaussian σ1.5, md2, th0.15) | 0.979224 | 0.989366 | 0.969288 | 0.399584 | 14 |
| val 1,152 | classical_v3 fallback | 0.981261 | 0.987114 | 0.975476 | 0.360840 | 12 |
| val 1,152 | **heatmap v3 ensemble** | **0.991931** | **0.992094** | **0.991768** | **0.274070** | **7** |
| test 4,848 | v2 baseline | 0.978258 | 0.988196 | 0.968519 | 0.407826 | 47 |
| test 4,848 | classical_v3 fallback | 0.980005 | 0.985456 | 0.974614 | 0.373641 | 48 |
| test 4,848 | **heatmap v3 ensemble** | **0.992117** | **0.991811** | **0.992424** | **0.278338** | **26** |
| exp 10 | v2 baseline | 0.950207 | 0.923387 | 0.978632 | 0.260404 | 0 |
| exp 10 | classical_v3 fallback | 0.955326 | 0.922975 | 0.990028 | 0.233912 | 0 |
| exp 10 | **heatmap v3 ensemble** | **0.973574** | **0.951087** | **0.997151** | **0.165577** | **0** |

Test per-noise F1 / fails, heatmap v3 (baseline): n00 0.9993/0 (0.9915/0); n01 0.9992/0 (0.9912/0);
n02 0.9989/0 (0.9906/0); n03 0.9989/0 (0.9901/0); n04 0.9982/0 (0.9890/0); n05 0.9976/0
(0.9873/0); n06 0.9968/0 (0.9849/1); n07 0.9957/0 (0.9836/0); n08 0.9936/0 (0.9795/0); n09 0.9895/0
(0.9713/2); n10 0.9825/4 (0.9573/11); n11 0.9552/22 (0.9224/33). Mean error 0.115 px (n00) →
0.559 px (n11) vs baseline 0.210 → 0.719 px (per-noise errors are unweighted means of per-image
matched errors; headline and pooled errors are sum-distance / TP, e.g. 0.2783 px pooled on test). All 26 test failures are noise-10 (4) or noise-11 (22),
on 23 scenes; **every one is a sparse quantised image with ≥85 % exact-zero pixels** (131/4,848
test images are that sparse: failure rate 19.8 % there vs **0/4,717** elsewhere). 79.4 % of test
images have F1 = 1.000 exactly. On experimental, recall is 1.000 on 8/10 images (2 missed columns),
all 36 FPs lie within 6 px of the frame (approximate references omit border columns); dropping
predictions within 6 px of the frame gives P 1.000, R 0.930, F1 0.964.

## Reliability v5 (vs frozen v4-E and v3, all evaluated on heatmap per-image F1)

| Score | Val OOF5 ρ / AUROC / hc fails | Test ρ / AUROC / AP / MAE / hc fails | Exp ρ (n=10, p) |
|---|---|---|---:|
| v3 baseline (19 feat) | 0.3103 / 0.9986 / 0 | 0.3749 / 0.9992 / 0.8797 / 0.0182 / 0 | +0.224 (0.54) |
| v4-E frozen (trained on classical-E F1) | 0.5207 / 0.9993 / 0 | 0.5223 / 0.9995 / 0.9231 / 0.0154 / 0 | −0.273 (0.45) |
| **v5 raw (fit on heatmap F1)** | **0.5933 / 0.9996 / 0** | **0.6311 / 0.9996 / 0.9505 / 0.0041 / 1** | +0.236 (0.51) |
| **v5 isotonic-calibrated (delivered)** | 0.5933→cal 0.6059 / – / 0 | **0.6378 / 0.9996 / 0.9484 / 0.0042 / 0** | +0.253 (0.48) |
| heuristic mean peak height | 0.5154 / 0.9998 / 0 | 0.5482 / 0.9997 / 0.9447 / 0.1376 / 0 | +0.273 (0.45) |

- v5 has the highest validation OOF composite (0.7979 vs 0.7606 for v4-E) and transfers
  better on test (ρ 0.631/0.638 vs 0.522; AP 0.950 vs 0.923; F1 MAE 0.004 vs 0.015). Raw v5's single
  hc failure is `00301-noise-11` (raw 0.9017, F1 0.765 → calibrated 0.8996, below 0.9); calibrated
  hc failures = **0**. Test selective failure rate is **0 % at 25/50/75/90/95 % coverage** (reliable
  yield 0.25/0.50/0.75/0.900/0.950; 0.9946 at 100 %; accepted mean image F1 0.9999/0.9999/0.9995/
  0.9982/0.9970/0.9918; official CLI pooled F1 0.99995/0.99987/0.99952 at 25/50/75 %). Calibration
  is monotone: score <0.5 → n=12, 100 % fail; 0.5–0.8 → n=14, 78.6 %; 0.8–0.9 → n=29, 10.3 %;
  0.9–0.95 → n=71, 0 %; ≥0.99 → n=4,118, 0 % fail.
- **Spearman tie bound.** Because 79.4 % of test images have F1 exactly 1.0, any continuous
  score that splits those ties is bounded at ρ ≈ **0.7068** on test (0.6945 val). Raw/calibrated
  0.631/0.638 therefore sit below that bound by construction. Tying the top (cap 0.995
  chosen on val OOF) gives val 0.7067 / test **0.7404**; residual gap is genuine (314 F1=1 images
  below the cap, 205 F1<1 images above). The capped variant leaves one high-confidence failure and
  is not delivered.
- **Experimental (n=10, all pass F1 0.932–0.987):** ranking not significant (raw +0.236, p=0.51;
  calibrated +0.253, p=0.48; Fisher 95 % CI [−0.46, 0.75]; v4-E −0.27; heuristic +0.27); no
  transfer claim. Delivered-score selective coverage 30/50/80/100 %: 0 failures, F1
  0.980/0.977/0.979/0.974.
- **Per-column confidence** is the heatmap peak height at the decoded peak (uncalibrated, (0.35,1]).
  On validation (69,949 detections, nearest ref within 2 px, diagnostic) matched fraction rises
  0.449 in [0.35,0.45) → 0.702 → 0.910 → 0.985 → 0.9997 [0.75,0.85) → 1.000 ≥0.85; AUROC
  matched-vs-unmatched **0.9913**; mean matched distance 1.07 → <0.21 px above 0.85.

## When does enhancement help or harm? (validation science)

- **Precision–recall crossover.** Gaussian σ=1.5 (E) beats untuned raw (σ=0, same md2/th0.15) at
  every noise level (val F1 0.9792 vs 0.3884; FP 729 vs 216,507), but against the best
  no-enhancement control at the clean end (`raw_tuned`, called "tuned raw" in the report:
  σ0, md3, th0.20) it is slightly **worse at the cleanest
  level** (noise-00 ΔF1 = **−0.0017**, scene-bootstrap 95 % CI [−0.0035, 0.0]; 24 scenes lose, 10
  win), ties at noise-01 (+0.0014, CI [−0.0015, +0.0043]), is significantly better from noise-02
  (CI [0.0088, 0.0211]; +0.035 at noise-03), and wins 96/96 scenes from noise-05
  (Δ=+0.592 at noise-11). Mechanism: smoothing removes noise-driven FPs (noise-00 FP 0 vs 123;
  noise-11 355 vs 49,452) at a small recall cost (0.983 vs 0.989 at noise-00).
- **Optimal σ rises with noise.** F1 vs σ: optimum ≈0.75–1.0 at noise-00 (0.9953), ≈1.2–1.5 at
  noise-06 (0.9878 at 1.2 vs 0.9867 at 1.5), ≈1.5–1.8 at noise-11 (0.9238 at 1.8 vs 0.9209 at 1.5).
  Fixed σ=1.5 is over-smoothed when clean and slightly under-smoothed at highest noise; a
  label-free roughness/SNR gate (σ≈1.0 clean → 1.5–1.8 rough) is a next step (hypothesis,
  not tuned here).
- **What smoothing erases.** Of raw_same-matched but E-missed references (n=1,092 audit subset),
  **71.7 % are weak columns** (raw scaled peak <0.35) and **22.1 % crowded/merged** (neighbour
  <8 px); E misses 14.6 % of refs with a neighbour <8 px vs 4.0 % for raw_same (3.7×), and 2.3 % vs
  1.6 % elsewhere. The learned heatmap recovers these cases (noise-00 val F1 0.9995 vs 0.9915 baseline).
- **Experimental error is a border/annotation effect.** For baseline E, interior (>5 px) precision
  is **1.000** (664/664; interior F1 **0.9881**), all 57 FPs lie within 5 px of the frame, and
  smoothing improves matched error on the same 687 columns from 0.4134 px to 0.2605 px (−37 %
  weighted; unweighted means 0.4166 → 0.2605; overall raw mean 0.417), so the
  gain is not a matched-set artefact. Heatmap v3 reaches recall 0.997, error 0.166 px, 36 border
  FPs; its interior (>5 px) precision is **1.000** (677/677) with interior F1 **0.9978**, and all
  36 FPs lie within 2.12 px of the frame edge. The experimental ceiling (~0.963–0.974) reflects
  what the approximate references annotate.

## Limitations

1. **Archive-trained CNN / external data:** two models and the fine-tune initialisation depend on
   the declared training archive; archive holdout 0.9976 falls to 0.9903 zero-shot on validation
   holdout-192; fine-tuning + ensemble recover part of the gap.
2. **Torch dependency:** the pinned minimal runtime has no torch; `classical_v3` (test 0.9800 /
   0.374 px, exp 0.9553 / 0.234 px) is the NumPy/SciPy-only fallback (no PyTorch, scikit-learn or joblib).
3. **Synthetic ≠ physical:** ladder images are procedural Gaussian lattices with a combined
   noise+quantisation ladder, not an electron-dose simulation; scores measure agreement with
   references, not physical accuracy. Experimental references are approximate and omit border columns.
4. **Experimental n=10:** all pass, so selective curves are degenerate; reliability ranking and the
   σ-optimum shift are unvalidated on real dose-stress data.
5. **Reliability statistics:** validation has only 7 failures in 6 scenes (test 26 confirms the
   direction); v5 features use label-free probes of the classical finder; the hc boundary is
   borderline (raw 0.9017 → calibrated 0.8996).
6. **Selection sample:** threshold/TTA/ensemble/refine radius selected on 192 validation images
   (top configs within 0.0005 F1; expect ±0.002 on unseen scenes). No delivered choice used
   test or experimental data.

## Reproducibility

`submission_v3/`: `method.py` (`detect(image)` + CLI), `detector_hm.py`, `model.py`, `decode.py`,
`features_v4.py`, `classical_v3_fallback.py`, `models/` (3 checkpoints, `reliability_v5.joblib`,
`v5_config.json`), `requirements.txt`, `README.md`, `NOTICE_ATTRIBUTION.md`.
Figures: `submission_outputs_v3/figures/fig1_example_v3.png` (example image, heatmap, references,
predictions, lower-trust flags), `fig2_noise_ladder_v3.png` (test noise ladder: baseline vs
classical_v3 vs v3), `fig3_reliability_v3.png` (selective failure/F1 curves, calibration, experimental
n=10), `fig4_failure_gallery_v3.png` (worst failures vs a clean success), `fig5_experimental_v3.png`
(per-image F1, interior/border analysis); captions and exact numbers in [`FIGURES.md`](FIGURES.md).

`submission_outputs_v3/`: `predictions_ladder_test_v3.csv` (297,952 rows / 4,848 images),
`predictions_experimental_v3.csv` (736 rows / 10 images), `eval_ladder_test/`, `eval_experimental/`,
`reliability_test_v3.csv`, `results_v3.json`, `verification_predictions.json`. Verification: CSV
contract passed (all manifest IDs present, none unknown, finite per-image-constant `image_confidence`,
x/y/confidence identical to frozen predictions); official CLI reproduces frozen F1/error/failures
exactly; `method.py` ran twice on 4 test images with byte-identical output (MD5
`ee707ecae47961075bb4c11698e19060`) and matched frozen detections exactly (max |Δxy|=0, max
|Δconf|=1e-5 CSV rounding, max |Δimage_confidence|=0). Re-run the checks with `python scripts/verify_results.py`.
