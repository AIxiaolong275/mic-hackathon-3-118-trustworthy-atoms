# Can we trust the atoms?

**Team MoteForge** — Peter Zhou, Houxi Zhou

**Reliability-aware atomic-column metrology for enhanced STEM images** — Challenge 1.18, Microscopy Hackathon 3.

We compare atomic-column measurements made with the same fixed finder on raw and Gaussian-enhanced STEM images, quantify when enhancement helps or hurts, and add a pixel-only reliability score for a learned heatmap detector. This repository contains the code, model weights, frozen predictions and evaluation outputs.

**Video (2 min 42 s, English):** [docs/Final_Video.mp4](docs/Final_Video.mp4) · **Subtitles:** [docs/Final_Subtitles.srt](docs/Final_Subtitles.srt) · **Report (2 pages):** [docs/Final_Report.pdf](docs/Final_Report.pdf) · **Self-check:** `python scripts/verify_results.py`

![Hero figure: a validation STEM image and its decoded columns, the test noise ladder, and the reliability selective curve](docs/figures/hero.png)

*A validation scene image and the heatmap ensemble output (56 decoded columns); pooled F1 on the 4,848-image test noise ladder; failures accepted versus image coverage for the delivered reliability score.*

## Core results

Official scorer (`python -m atoms_challenge.cli evaluate`), 2 px maximum-cardinality one-to-one matching, pooled F1, failure = image F1 < 0.8. All rows use the same split and scorer; each method uses its own fixed parameters (see [How the numbers are measured](#how-the-numbers-are-measured)).

| Split | Method | F1 | Precision | Recall | Mean matched error (px) | Failed images |
|---|---|---:|---:|---:|---:|---:|
| **Synthetic test — 4,848 images** | **heatmap v3 ensemble + reliability v5 (delivered)** | **0.9921** | **0.9918** | **0.9924** | **0.278** | **26** |
| | classical_v3 fallback (NumPy/SciPy only) | 0.9800 | 0.9855 | 0.9746 | 0.374 | 48 |
| | earlier Gaussian baseline (v2; σ 1.5, md 2, th 0.15) | 0.9783 | 0.9882 | 0.9685 | 0.408 | 47 |
| | starter raw baseline (md 4, th 0.25) | 0.8288 | — | — | 0.738 | 1,327 |
| **Experimental — 10 STEM images** (approximate references) | **heatmap v3 ensemble + reliability v5 (delivered)** | **0.9736** | **0.9511** | **0.9972** | **0.166** | **0** |
| | classical_v3 fallback (NumPy/SciPy only) | 0.9553 | 0.9230 | 0.9900 | 0.234 | 0 |
| | earlier Gaussian baseline (v2) | 0.9502 | 0.9234 | 0.9786 | 0.260 | 0 |
| | starter raw baseline | 0.9436 | — | — | 0.410 | 0 |

- **Detector.** On the synthetic test split the heatmap ensemble reaches F1 0.9921 with 26 failed images, against 47 for the earlier Gaussian baseline and 1,327 for the starter raw baseline. On the 10 experimental images it reaches F1 0.9736; all 36 false positives lie within 2.12 px of the frame edge.
- **Reliability score (validated on synthetic data only).** On test: Spearman ρ 0.638 (calibrated), AUROC for failure 0.9996, 0 high-confidence failures (score ≥ 0.90 and F1 < 0.8), and 0 failed images accepted at 25 / 50 / 75 / 90 / 95 % coverage. The first failure enters at 98.9 % coverage.
- **Experimental images: no transfer claim.** All 10 experimental images pass (F1 0.932–0.987), but the reliability ranking is not significant (ρ = +0.25, p = 0.48, n = 10). Transfer of the score to real experimental images is not established.
- **Enhancement trade-off (validation ladder).** Gaussian smoothing (σ 1.5) removes noise-driven false columns but costs recall and erases weak and crowded columns. Against the retuned raw control (σ 0, md 3, th 0.20; called "tuned raw" in the report) it is marginally worse at the cleanest level (ΔF1 −0.0017, 95 % CI −0.0035 to 0.0), tied at noise-01, and better from noise-02 onward (+0.592 at noise-11).
- **Detector failure mode.** All 26 test failures are sparse, heavily quantised images (≥ 85 % exact-zero pixels) at noise-10/11: 26 of 131 such images fail versus 0 of the other 4,717.

## The question

A cleaner-looking STEM image can still give a wrong structural measurement. Gaussian denoising removes noise-driven false columns, but it can also move a peak, merge nearby columns, erase a weak column, or produce a clean-looking image with a wrong structure. F1 alone cannot answer when enhancement is safe: a method can raise F1 by abstaining on hard columns, and matched-only error improves when hard columns drop out of the matched set.

We therefore evaluate full-coverage detection (pooled F1, precision, recall, failed images per noise level), localisation error (mean matched distance in pixels, read with detection scores), selective reliability (failure rate among accepted images as coverage falls from 100 % to 25 %, calibration, high-confidence failures) and failure anatomy (which columns enhancement erases, where false positives lie, which images fail), always through the same fixed atom finder and the same 2 px maximum-cardinality matcher. All development (detector selection, thresholds, reliability features, model and calibration) used the ladder-500 validation split only (96 scenes × 12 = 1,152 images, scene-grouped); the 4,848-image test split and the 10 experimental images were each evaluated once with the frozen configuration.

## What we did

1. **Fixed-finder audit.** The same classical finder (local maxima plus weighted centroid) was run with Gaussian smoothing off and on, at identical settings, on the validation noise ladder. Controls: untuned raw (σ 0, md 2, th 0.15), retuned raw (σ 0, md 3, th 0.20), starter raw (σ 0, md 4, th 0.25) and starter Gaussian (σ 1.0, md 4, th 0.25).
2. **Heatmap detector (delivered).** Three TinyUNet models (base 8, depth 2, 29,481 parameters each) predict a column-centre heatmap; their equal-weight mean under 4× rotation TTA is decoded by threshold 0.35 → disk non-maximum suppression (2.5 px) → weighted-centroid refinement (radius 2.5 px, 2 passes). Checkpoint 1 is trained on the declared 10,000-image ParticleLocSeg training archive (CC BY 4.0), checkpoint 2 is fine-tuned from it on 80 validation scenes, and checkpoint 3 is trained on those 80 validation scenes only. Configuration was selected on 16 held-out validation scenes (192 images: F1 0.99246, 0.2840 px, 0 failures); no test or experimental data entered training, selection or calibration.
3. **Reliability score (`image_confidence`, delivered).** An ExtraTrees regressor predicts the frozen detector's per-image F1 from 140 pixel-only, label-free features (116 stability / geometry / noise-probe features from the classical finder, 19 heatmap peak statistics, 4 quantisation statistics, one detector-agreement ratio), with isotonic calibration fitted on validation out-of-fold predictions. No ground truth is used at inference.
4. **classical_v3 fallback.** A deterministic, label-free finder (local shot-noise map, matched Gaussian filter, CFAR z-score, lattice-disk NMS, weighted centroid) that uses only NumPy/SciPy — no PyTorch, scikit-learn or joblib. It reaches test F1 0.9800 / 0.374 px / 48 failures and experimental 0.9553 / 0.234 px, so the repository stays runnable without PyTorch.

**Dependencies.** The heatmap detector requires PyTorch at inference; the reliability score requires scikit-learn and joblib; feature extraction and the fixed-finder analyses use NumPy and SciPy; the classical_v3 fallback uses NumPy/SciPy only.

![Pipeline schematic](docs/figures/architecture.png)

## What we found

### Enhancement is a precision–recall trade, with a noise-dependent optimum (validation)

- **Mechanism.** With smoothing off (`raw_same`, same md and threshold as Gaussian E), the finder has the highest recall (0.9866 vs 0.9693 for E, σ 1.5) but many more false positives: 123 vs 0 at noise-00 and 49,452 vs 355 at noise-11. Smoothing buys precision at a recall cost of about 1 pp at the cleanest level (0.9957 → 0.9832) and about 4 pp at the noisiest (0.948 → 0.905).
- **Crossover against the retuned raw control.** E is marginally worse at noise-00 (ΔF1 −0.0017, scene-bootstrap 95 % CI [−0.0035, 0.0]; 10 scenes win, 24 lose), tied at noise-01 (+0.0014, CI [−0.0015, +0.0043]), and significantly better from noise-02 (CI [0.0088, 0.0211] > 0). It wins 96/96 scenes at noise-05 to noise-10 (93/3 at noise-11) and reaches +0.592 at noise-11.
- **Optimal smoothing rises with noise.** F1 versus σ peaks at σ ≈ 0.75–1.0 at noise-00 (0.9953), σ ≈ 1.2–1.5 at noise-06 (0.9878 at σ 1.2 vs 0.9867 at σ 1.5) and σ ≈ 1.5–1.8 at noise-11 (0.9238 at σ 1.8 vs 0.9209 at σ 1.5). A fixed σ 1.5 is over-smoothed when clean and slightly under-smoothed at the highest noise; a label-free roughness/SNR gate is a hypothesis, not tuned or deployed here.
- **What smoothing erases.** Of references matched by raw_same but missed by E (1,092 in a six-level audit), 71.7 % are weak columns (raw scaled peak < 0.35) and 22.1 % are crowded or merged (neighbour < 8 px); E misses 14.6 % of references with a neighbour within 8 px versus 4.0 % for raw_same. On columns matched by both detectors, E has lower error from noise-03 onward (0.280 vs 0.604 px) and slightly higher error at noise-00 (0.198 vs 0.181 px).
- **Experimental images.** E raises pooled experimental F1 from 0.9151 (raw_same) to 0.9502 by reducing false positives from 122 to 57 at the cost of 8 true columns (695 → 687); on the same 687 columns the mean error falls from 0.413 to 0.260 px (−37 %).

### Detector accuracy

- The heatmap ensemble is ahead of the earlier Gaussian baseline at all 12 noise levels on test: F1 0.9993 vs 0.9916 at noise-00 and 0.9552 vs 0.9224 at noise-11, with 26 vs 47 failed images. Full per-noise table: [docs/DETAILED_RESULTS.md](docs/DETAILED_RESULTS.md).
- On the 10 experimental images it is higher on 9/10 and ties on `00008` (F1 0.9740 both): pooled F1 0.9736 (700 TP, 36 FP, 2 FN), precision 0.9511, recall 0.9972, 0.166 px, 0 failures. Recall is 1.000 on 8/10 images.

### Reliability score: validated on synthetic data only

- **Test (4,848 images, 26 failures).** Spearman ρ 0.631 raw → 0.638 calibrated; AUROC for failure 0.9996; AP 0.9484; F1 MAE 0.0042; 0 high-confidence failures. All 26 failures score below 0.90 (max 0.8996), and the 4,793 images scoring ≥ 0.90 contain none. Validation out-of-fold (scene-grouped): ρ 0.593 raw → 0.606 calibrated, AUROC 0.9996, 0 high-confidence failures.
- **Selective behaviour.** No failed image is accepted at 25 / 50 / 75 / 90 / 95 % coverage; reliable yield at 100 % coverage is 0.9946. Accepted mean per-image F1 is 0.9999 / 0.9999 / 0.9995 / 0.9982 / 0.9970, and the official-CLI pooled F1 of accepted images is 0.99995 / 0.99987 / 0.99952 at 25 / 50 / 75 %.
- **Tie bound.** 79.39 % of test images have F1 exactly 1.000, so any continuous score that splits those ties is capped at Spearman ρ ≈ 0.7068; the delivered score is not tuned to ties. A capped variant reaches 0.740 but leaves one high-confidence failure and is not delivered.
- **Experimental images (n = 10).** All pass (F1 0.932–0.987), scores compress to 0.981–0.999, and the rank correlation is not significant (ρ = +0.25, p = 0.48; Fisher 95 % CI −0.45 to 0.76). Transfer of the score to real experimental images is not established.
- **Where the detector fails.** All 26 test failures are noise-10 (4) or noise-11 (22) images with ≥ 85 % exact-zero pixels and 2–6 unique intensity values: 26 of 131 such images fail (19.8 %) versus 0 of the other 4,717. Sparsity alone is not sufficient; a clean noise-06 image with 70.4 % zeros is recovered at F1 1.000. Per-column `confidence` in the prediction CSVs is the uncalibrated heatmap peak height; on validation its matched fraction rises from 0.449 in [0.35, 0.45) to 1.000 at ≥ 0.85 (AUROC 0.9913).

### Experimental error is a border effect

All 36 false positives of the delivered detector lie within 2.12 px of the frame edge. Restricting predictions and references to the interior (> 5 px from the edge) gives precision 1.000 (677/677), recall 0.9956 and F1 0.9978; the two missed references in the full matching are interior columns 16.5 and 17.7 px from the edge. Dropping every prediction within 6 px of the frame gives precision 1.000, recall 0.930, F1 0.964. The pooled experimental F1 of 0.974 is therefore limited by the approximate references omitting border columns, not by interior errors. For the earlier Gaussian baseline the same interior analysis gives precision 1.000 (664/664) and F1 0.9881.

![Experimental transfer: per-image F1, interior versus border accuracy, and border distances of false positives](submission_outputs_v3/figures/fig5_experimental_v3.png)

## How the numbers are measured

- **Same splits.** Validation = 1,152 images (96 scenes × 12 variants); test = 4,848 images (404 scenes × 12). All 12 noise/quantisation variants of a scene stay in one split. Experimental = 10 STEM images with approximate reference columns, reported separately and never used for tuning. Synthetic and experimental rows are never mixed in one aggregate.
- **Same scorer.** Every detection row is scored by the official harness (`atoms_challenge.cli evaluate`): 2 px maximum-cardinality one-to-one matching, pooled F1 = 2TP/(2TP+FP+FN), pooled precision and recall, mean matched Euclidean distance over matched columns only, and failure = per-image F1 < 0.8.
- **Per-method operating points (fixed on validation or starter defaults).** Starter raw baseline: σ 0, md 4, th 0.25. Earlier Gaussian baseline: σ 1.5, md 2, th 0.15. classical_v3 fallback: local shot-noise map, matched Gaussian σ 1.48, CFAR z-score, lattice-disk NMS, weighted centroid. Delivered heatmap ensemble: three TinyUNet models, 4× rotation TTA, threshold 0.35, disk NMS 2.5 px, weighted centroid.
- **Runtime.** Reported runtimes are wall-clock seconds per 128×128 image on 2 CPU threads with models loaded (delivered pipeline ≈ 0.27–0.41 s/image); runtime is not part of any score or selection.
- **Reliability.** Evaluated against the delivered detector's per-image F1. Validation values are scene-grouped out-of-fold (GroupKFold(5)); test and experimental values use the frozen model once. High-confidence failure = reliability score ≥ 0.90 and F1 < 0.8. Coverage = top-scoring fraction of images (image ID breaks ties). Full tables: [docs/DETAILED_RESULTS.md](docs/DETAILED_RESULTS.md).

## Limitations

- **No transfer claim for reliability on real images.** The score is validated on synthetic data only. With ten experimental images all passing (F1 0.932–0.987), selective curves are degenerate and the ranking is not significant (ρ = +0.25, p = 0.48).
- **Tie-bounded ranking and a thin 0.90 boundary.** 79.39 % of test images have F1 = 1.000; a continuous score is capped at ρ ≈ 0.707. The 0-high-confidence-failure result on test depends on isotonic calibration moving one image from 0.9017 to 0.8996, 0.0004 below 0.90. Validation has only 7 failures in 6 scenes, so test carries more weight.
- **Coarse low end.** Only 12 test images score below 0.50 and 14 in [0.50, 0.80); the calibration floor (0.396) is shared by all 12 lowest-scoring images. The score ranks whole images, not columns.
- **Sparse quantised failures.** All 26 test failures are near-binary sparse images at noise-10/11; no dedicated mechanism addresses them.
- **Data scope.** Synthetic ladder images are procedural Gaussian lattices, not multislice or electron-dose simulations; scores measure reference agreement, not physical accuracy. Experimental references are approximate and omit border columns. Pixel calibration is absent, so errors are in pixels. No out-of-domain benchmark was evaluated.
- **External training data and runtime.** Checkpoint 1 and the checkpoint fine-tuned from it (checkpoint 2) use the declared 10,000-image ParticleLocSeg training archive (CC BY 4.0). The archive model scores F1 0.9976 / 0.206 px on its own 500-image hold-out and 0.9903 zero-shot on validation holdout-192. PyTorch is required for the heatmap detector.
- **Small selection sample.** Ensemble, TTA, threshold and refinement settings were chosen on 192 validation images; expect ±0.002 F1 on unseen scenes from the same generator.

## Reproduce and verify

```bash
pip install -e . && pip install -r requirements.txt   # Python 3.12; CPU only is sufficient
python scripts/verify_results.py                     # ~10-20 s; 108 checks: numbers, CSVs, model smoke test
python -m pytest tests -q                            # starter harness and release tests
```

Full instructions (data download and preparation, detector and fallback runs, official scoring, figure scripts, runtimes) are in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). Short form, after preparing the public data (`atoms_challenge.cli download` / `prepare`; see [`data/README.md`](data/README.md)):

```bash
python submission_v3/method.py --data-dir data/prepared/ladder-500 --split test \
    --out outputs/predictions_ladder_test_v3.csv
python -m atoms_challenge.cli evaluate --data data/prepared/ladder-500 --split test \
    --predictions outputs/predictions_ladder_test_v3.csv --out outputs/eval_ladder_test
```

Verification scope, determinism checks and evidence audits are described in [docs/AUDITS.md](docs/AUDITS.md).

## Data and attribution

| Data | Use | Source / licence |
|---|---|---|
| ParticleLocSeg ladder-500 (`simulated_SSIM_test_set.pkl`, MD5 `5ead6d36…`) | 500 procedural synthetic scenes × 12 noise/quantisation variants: 96 validation scenes (1,152 images, development) and 404 test scenes (4,848 images, evaluated once) | Eliasson & Erni, *ParticleLocSeg*, npj Comput. Mater. (2024), [doi:10.1038/s41524-024-01360-0](https://doi.org/10.1038/s41524-024-01360-0); Zenodo [10.5281/zenodo.10887716](https://doi.org/10.5281/zenodo.10887716), **CC BY 4.0** |
| ParticleLocSeg experimental set (`experimental_test_set.pkl`, MD5 `56bed6de…`) | 10 experimental STEM images with approximate reference columns; transfer test only | same record, **CC BY 4.0** |
| ParticleLocSeg training archive (`dataset.pkl`, 5.98 GB, MD5 `475a89a994b175cf422228c4970fd1f2`) | declared optional external training data: 10,000 synthetic images used to train checkpoint 1 and initialise checkpoint 2; not redistributed here | same record, **CC BY 4.0** |
| Challenge starter `DL4EM/michack3-trustworthy-atoms` | evaluation harness (`src/atoms_challenge/`), baseline detector family, prediction-CSV contract, data preparation CLI | **MIT** (see [`LICENSE`](LICENSE)) |

No other external data or models were used: no pretrained networks, no Wei benchmark, no proprietary data. Raw challenge data are not redistributed; `atoms_challenge.cli download` / `prepare` fetch them from Zenodo with pinned checksums ([`data/sources.json`](data/sources.json), [`data/README.md`](data/README.md)). Component-by-component attribution is in [`NOTICE_ATTRIBUTION.md`](NOTICE_ATTRIBUTION.md) and [`submission_v3/NOTICE_ATTRIBUTION.md`](submission_v3/NOTICE_ATTRIBUTION.md).

## AI-assistance disclosure

Research, code, figures, documentation and the accompanying video were produced by **Team MoteForge** (Peter Zhou, Team Lead; Houxi Zhou) with AI coding agents; the video narration and music were synthesized with SeedAudio 1.5 (Volcengine Ark). All reported results were executed and verified locally with the public data and the official scorer, and reproduce from the released artifacts via `scripts/verify_results.py`. Team MoteForge — Peter Zhou, Houxi Zhou.

## Repository layout

```text
.
├── README.md                     this file
├── LICENSE, NOTICE_ATTRIBUTION.md, CITATION.cff
├── requirements.txt              dependencies for the delivered method and verification
├── pyproject.toml                installable starter harness (atoms_challenge)
├── src/atoms_challenge/          official starter harness: prepare / download / baseline / evaluate / metrics
├── submission_v3/                delivered method: detector, features, reliability model, fallback, models/
├── submission_outputs_v3/        frozen outputs: results_v3.json, predictions, reliability table, eval_*/, figures/
├── scripts/                      verify_results.py, make_figures_v3.py, make_docs_figures.py
├── docs/
│   ├── Final_Video.mp4           2 min 42 s video (English)
│   ├── Final_Subtitles.srt       English subtitles
│   ├── Final_Report.pdf          2-page technical report
│   ├── DETAILED_RESULTS.md       full noise-ladder, reliability, enhancement and experimental tables
│   ├── AUDITS.md                 verification scope, determinism checks, evidence audits
│   ├── SUMMARY_1.18_v3.md        technical summary of the delivered method
│   ├── FIGURES.md                captions, numbers and provenance of the five evidence figures
│   ├── REPRODUCIBILITY.md        environment, data preparation, exact commands, scope notes
│   ├── evaluation.md, baseline-results.md, COLAB.md   starter harness documentation
│   └── figures/                  hero.png, architecture.png
├── tests/                        pytest suite: starter harness tests and release tests
├── notebooks/01_getting_started.ipynb   starter walkthrough
├── data/                         data provenance, pinned checksums, preparation guide
├── legacy_v2/                    earlier Gaussian baseline (v2), kept for reference
└── .github/workflows/ci.yml      CI: pytest and verify_results.py
```

## Licence and citation

- **Our code and documentation** (`submission_v3/`, `scripts/`, `docs/`, `submission_outputs_v3/`) are released under the repository's MIT licence, to the extent permitted by the upstream licences below.
- **Starter harness and documentation** (`src/atoms_challenge/`, parts of `docs/`, `data/`, `tests/`, `notebooks/`, `pyproject.toml`, `LICENSE`) are adapted from `DL4EM/michack3-trustworthy-atoms`, **MIT**.
- **ParticleLocSeg data** are © Henrik Eliasson, **CC BY 4.0**. If you reuse the data or the derived predictions, cite Eliasson & Erni, *npj Computational Materials* (2024), [doi:10.1038/s41524-024-01360-0](https://doi.org/10.1038/s41524-024-01360-0), and Zenodo [10.5281/zenodo.10887716](https://doi.org/10.5281/zenodo.10887716). No source data are redistributed here.
- See [`CITATION.cff`](CITATION.cff) for a machine-readable citation.
