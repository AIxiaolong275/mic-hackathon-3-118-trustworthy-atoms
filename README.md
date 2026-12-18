# Can we trust the atoms?

**Team MoteForge — Peter Zhou, Houxi Zhou**  
Microscopy Hackathon 3 · Challenge 1.18

An atomic-resolution electron microscope image is a map of where atoms sit: each bright spot is a column of atoms. Scientists measure distances between columns, identify defects and infer structure from those positions, so a column placed in the wrong spot, or missed entirely, changes the measurement. We asked when a measurement made from an enhanced (smoothed) image can be trusted, and when a result should be set aside for inspection. One fixed detector was run raw and Gaussian-smoothed on the same synthetic scenes across twelve noise levels and on ten real experimental STEM images. We then built a detector that estimates column positions directly from the original pixels, and a second model that estimates from the pixels alone whether a result is reliable. On 4,848 synthetic test images the detector reaches F1 0.992 with 26 failed images; at 95% coverage the reliability score accepts 4,606 images with no failures.

**Video (English):** [▶ YouTube — youtu.be/x2Oq52Gvey0](https://youtu.be/x2Oq52Gvey0) · [docs/Final_Video.mp4](docs/Final_Video.mp4) · **Subtitles** — [docs/Final_Subtitles.srt](docs/Final_Subtitles.srt) · **Report (2 pages)** — [docs/Final_Report.pdf](docs/Final_Report.pdf) · **Self-check** — `python scripts/verify_results.py` ([scripts/verify_results.py](scripts/verify_results.py))

![Real experimental STEM image with reference columns, predicted columns and matched-column error](docs/figures/hero_atoms.png)

*Figure 1. Atoms, located — experimental STEM image 00000. Green rings are the reference columns, magenta dots our predicted columns and red crosses edge false positives (66 of 66 reference columns found, 2 edge false positives, F1 0.985). The zoom shows matched columns with true error arrows magnified 5×. The histogram pools all ten experimental images: 700 matched columns, mean error 0.166 px, median 0.12 px, 95% within 0.50 px, worst 1.85 px.*

## The question

A structural measurement from an atomic-resolution image is only as good as the column positions it is built on. Noise makes that hard. The challenge's detector finds bright peaks; in a noisy image some peaks are just noise, and the usual fix is to smooth the image before looking for peaks. Smoothing removes noise, but it also blurs real columns, shifts the measured centres and can merge or erase neighbouring columns.

We asked three questions, in the order the film asks them:

1. **Does a cleaner image give a better measurement?** When does Gaussian smoothing help the detector, and when does it hurt?
2. **What did we propose instead?** A detector that estimates atomic positions directly from the original pixels, without a hand-chosen smoothing kernel.
3. **Can we identify failures without knowing the correct answer?** In a real experiment the true positions are unknown, so can the image alone tell us when a measurement should not be trusted?

## What the official baseline gets wrong

The official starter detector (`src/atoms_challenge/baseline.py`) is a classical peak finder: scale the image to its 1st–99th percentile, optionally apply Gaussian smoothing (`sigma`), take local maxima above `threshold` in a `(2 × min_distance + 1)`-pixel window, suppress duplicates closer than `min_distance`, and refine each peak with a 5 × 5 intensity-weighted centroid. We evaluate it in two settings: raw (`sigma 0, min_distance 4, threshold 0.25`) and Gaussian (`sigma 1.0, min_distance 4, threshold 0.25`).

On the 4,848-image synthetic test split, the raw setting reaches F1 0.8288 with a mean matched error of 0.738 px, and 1,327 of the 4,848 images fail (per-image F1 < 0.8). Noise peaks pass the threshold alongside real columns. Smoothing fixes most of that: the Gaussian setting reaches F1 0.9558, 0.461 px and 126 failed images. Two problems remain.

- **Smoothing pays for precision with real columns.** It removes noise-driven false peaks, but it also removes genuine weak and closely spaced columns and moves the centres of the ones that remain. On the ten experimental images, the official Gaussian setting raises precision only slightly (0.9236 → 0.9274) while losing 26 true columns (677 → 651), so F1 falls from 0.9436 to 0.9274. The same trade appears in the 12-level noise audit: against a properly retuned raw control, the tuned Gaussian finder is slightly worse at the cleanest noise level (ΔF1 −0.0017, 95% CI −0.0035 to 0.0) and clearly better only from noise-02 onward. A fixed smoothing strength is also a compromise: the best σ rises from 0.75–1.0 on clean images to 1.5–1.8 at the highest noise.
- **The baseline cannot say when it is wrong.** It returns a heuristic peak-prominence confidence, not a calibrated reliability score. When 126 images still fail, a researcher needs to know which images to inspect.

Tuning the smoother helps but does not remove the trade. Our earlier tuned Gaussian baseline (σ 1.5, min_distance 2, threshold 0.15) reaches F1 0.9783, 0.408 px and 47 failed images; it still erases weak and crowded columns (see [When does enhancement help — and when does it hurt?](#when-does-enhancement-help--and-when-does-it-hurt)).

## Our method

Instead of smoothing and then searching for peaks, we learn what an atomic column looks like and where its centre is, directly from the original image. Three small networks each predict a heatmap: for every pixel, how likely a column centre lies there. The networks see the image scaled to its 1st–99th percentile, so they can use lattice context and noise statistics rather than a fixed blur kernel. Their predictions are averaged, and the centre of each remaining peak is refined to subpixel accuracy.

1. **Three heatmap networks.** Each is a small U-Net (base width 8, depth 2, 29,481 parameters). One is trained on the declared ParticleLocSeg 10,000-image training archive (CC BY 4.0), a second is fine-tuned from it on 80 validation scenes, and a third is trained on those 80 validation scenes only. No test or experimental image entered training, model selection or calibration.
2. **Ensemble and augmentation.** The three heatmaps are averaged with equal weights after 4× rotation test-time augmentation.
3. **Decode to subpixel columns.** Threshold at 0.35, apply disk non-maximum suppression (radius 2.5 px), then refine each peak by weighted centroid on the mean heatmap (radius 2.5 px, 2 passes). Output: subpixel (x, y) coordinates and a per-column `confidence` equal to the heatmap peak height (uncalibrated).
4. **Score against a known reference.** Every predicted position is matched to the known reference columns with the official 2 px matcher to measure F1, localisation error and failed images, which is the comparison the challenge asks for.
5. **Reliability score (second model).** From the image pixels alone, 140 label-free features feed an ExtraTrees regressor with isotonic calibration, giving one calibrated `image_confidence` in [0, 1] per image. Details in [Knowing when not to trust a measurement](#knowing-when-not-to-trust-a-measurement).
6. **Classical fallback.** A deterministic NumPy/SciPy finder (`submission_v3/classical_v3_fallback.py`: local shot-noise map, matched Gaussian σ 1.48, CFAR z-score, lattice-disk NMS, weighted centroid) reaches F1 0.9800 / 0.374 px / 48 failures on test and 0.9553 / 0.234 px on the experimental images, so the repository runs without PyTorch.

**Dependencies.** The heatmap detector needs PyTorch at inference; the reliability score needs scikit-learn and joblib; features and fixed-finder analyses use NumPy and SciPy; the classical fallback uses NumPy/SciPy only.

![Pipeline overview: heatmap ensemble, pixel-only reliability score, classical fallback, official scorer](docs/figures/architecture.png)

*Figure 2. Pipeline overview: heatmap ensemble, pixel-only reliability score, classical fallback, and the official scorer. The schematic is generated by `scripts/make_docs_figures.py`.*

## How much better

All rows below use the official scorer (`python -m atoms_challenge.cli evaluate`), 2 px maximum-cardinality one-to-one matching, and a fixed operating point per method. Failure means per-image F1 < 0.8.

| Method | Test F1 | Test error (px) | Test failed images |
|---|---:|---:|---:|
| Official raw baseline (starter; sigma 0, md 4, th 0.25) | 0.8288 | 0.738 | 1,327 |
| Official Gaussian baseline (starter; sigma 1.0, md 4, th 0.25) | 0.9558 | 0.461 | 126 |
| **Our method (heatmap ensemble)** | **0.9921** | **0.278** | **26** |

*Test split: 4,848 synthetic images (404 scenes × 12 noise levels). Error is the mean Euclidean distance over matched columns only (pooled).*

For reference on the same split, our earlier tuned Gaussian baseline (σ 1.5, md 2, th 0.15) reaches 0.9783 / 0.408 px / 47 failed images, and our classical NumPy/SciPy fallback reaches 0.9800 / 0.374 px / 48 failed images. The heatmap ensemble is ahead of the earlier tuned Gaussian baseline at all 12 noise levels: F1 0.9993 vs 0.9916 at noise-00 and 0.9552 vs 0.9224 at noise-11.

- **Against the official raw baseline:** localisation error −62.3% (0.738 → 0.278 px), failed images −98.0% (1,327 → 26), F1 +16.33 points.
- **Against the official Gaussian baseline:** localisation error −39.6% (0.461 → 0.278 px), failed images −79.4% (126 → 26), F1 +3.63 points.
- **Where the detector is:** pooled precision 0.9918, recall 0.9924, 295,512 true positives, 2,440 false positives and 2,256 missed columns. 79.4% of test images score F1 exactly 1.000. No image fails at noise-00 to noise-09; the 26 failures are 4 at noise-10 and 22 at noise-11.

Experimental STEM images are reported separately and were never used for tuning. References are approximate and omit some border columns.

| Method | Experimental F1 | Experimental error (px) | Experimental failed images |
|---|---:|---:|---:|
| Official raw baseline | 0.9436 | 0.410 | 0 |
| Official Gaussian baseline | 0.9274 | 0.261 | 0 |
| Our earlier tuned Gaussian baseline | 0.9502 | 0.260 | 0 |
| Our classical fallback | 0.9553 | 0.234 | 0 |
| **Our method (heatmap ensemble)** | **0.9736** | **0.166** | **0** |

On the ten experimental images our method reaches F1 0.9736 (precision 0.9511, recall 0.9972), mean error 0.166 px and no failed images. Against the official raw baseline (F1 0.9436, 0.410 px), localisation error is 59.5% lower and F1 is 3.00 points higher. The remaining error is a border effect: all 36 false positives lie within 2.12 px of the frame edge, and inside the frame (> 5 px from the edge) precision is 1.000 (677/677), recall 0.9956 and F1 0.9978. The two missed references are 16.5 and 17.7 px from the edge. The pooled 0.974 is therefore limited by the approximate references omitting border columns, not by interior errors.

![Experimental transfer: per-image F1, interior versus border accuracy, border distances of false positives](submission_outputs_v3/figures/fig5_experimental_v3.png)

*Figure 3. Experimental images: per-image F1, interior versus border accuracy, and border distances of the false positives.*

## Knowing when not to trust a measurement

A good average is not enough. In a real experiment we rarely know the correct atomic positions in advance, so we cannot compute F1 for the image in front of us. We trained a second model to estimate reliability from the image pixels alone. It reads no coordinates, no labels, no metadata and no image ID: 140 label-free features go into an ExtraTrees regressor, and isotonic calibration turns its output into a calibrated score, `image_confidence`, in [0, 1]. The features are 116 stability, geometry and noise-probe statistics from the classical finder, 19 heatmap peak statistics, 4 quantisation statistics and 1 detector-agreement ratio. Features, model and calibration were chosen on the validation split only; the fitted model is stored as `reliability_v5.joblib` in `submission_v3/models/`.

Rank the 4,848 test images by that score and the failures separate cleanly:

- **No failed image is accepted at 25%, 50%, 75%, 90% or 95% coverage.** At 95% coverage, 4,606 images are accepted with no failures and 242 are flagged, including all 26 failures. All 26 failures fall within the lowest-scoring 5% of test images. Inspecting the 242 lowest-scoring images (5% of the set) therefore covers every failure.
- **The first failure enters at 98.9% coverage** (rank 4,794 of 4,848).
- **All 26 failures score below 0.90; the highest is 0.8996.** None of the 4,793 images scoring 0.90 or above fails, so there are 0 high-confidence failures (score ≥ 0.90 and per-image F1 < 0.8). At 100% coverage the reliable yield is 0.9946; at 95% coverage the accepted mean per-image F1 is 0.9970.
- **Score quality on test:** Spearman ρ 0.638 (0.631 before calibration), AUROC for failure 0.9996, average precision 0.948, F1 mean absolute error 0.0042. Validation out-of-fold (scene-grouped): ρ 0.593 raw / 0.606 calibrated, AUROC 0.9996, 0 high-confidence failures.

What the model reacts to is largely one failure mode. All 26 test failures are sparse, heavily quantised images at noise-10 or noise-11: they have at least 85% exact-zero pixels and only 2–6 distinct intensity values (26 of 131 such test images fail, 19.8%, against 0 of the other 4,717). Sparsity alone is not sufficient: a noise-06 image with 70.4% zeros is still recovered at F1 1.000. The score does not remove these failures; it puts them at the bottom of the ranking.

**Validated on synthetic data only.** On the ten experimental images all results pass (F1 0.932–0.987) and the scores compress into 0.981–0.999; the rank correlation with F1 is not significant (Spearman ρ = +0.25, p = 0.48, n = 10). Transfer of the reliability score to real experimental images is not established. The ten images show that the detector works on real data; they do not yet show that the score knows when it fails there.

Per-column `confidence` in the prediction CSVs is the uncalibrated heatmap peak height (range (0.35, 1]), not a probability; on validation its matched fraction rises from 0.449 in [0.35, 0.45) to 1.000 at ≥ 0.85 (AUROC 0.9913).

## When does enhancement help — and when does it hurt?

This is the 12-level noise study (validation split: 96 scenes × 12 = 1,152 images). Same structures, same detector: one classical finder is run on raw and Gaussian-smoothed copies of the same synthetic scenes, with the structures and the finder fixed. The smoothed setting E is our earlier tuned Gaussian baseline (σ 1.5, md 2, th 0.15). It is compared with raw at the same md and threshold (σ 0, md 2, th 0.15), and with a retuned raw control (σ 0, md 3, th 0.20) so that smoothing is not credited for a mis-set threshold. Comparisons are paired per scene, with scene-bootstrap 95% confidence intervals.

- **Helps at high noise.** Against the retuned raw control, smoothing wins from noise-02 onward (+0.0147, 95% CI 0.0088 to 0.0211), wins 96 of 96 scenes at noise-05 to noise-10, and reaches ΔF1 +0.592 at noise-11. Against raw at the same md and threshold, smoothing trades recall for precision: it reports 0 false positives instead of 123 at noise-00 and 355 instead of 49,452 at noise-11, while pooled recall falls from 0.9866 to 0.9693.
- **Hurts clean images.** Against the retuned raw control, smoothing is slightly worse at noise-00 (ΔF1 −0.0017, 95% CI −0.0035 to 0.0; 10 scenes win, 24 lose), tied at noise-01 (+0.0014, CI −0.0015 to +0.0043), and positive only from noise-02. Smoothing still looks better than the official raw setting; the loss appears only once the raw finder's threshold and minimum distance are retuned.
- **The best smoothing strength rises with noise.** F1 against σ peaks at σ ≈ 0.75–1.0 at noise-00 (0.9953), σ ≈ 1.2–1.5 at noise-06 (0.9878 at σ 1.2), and σ ≈ 1.5–1.8 at noise-11 (0.9238 at σ 1.8 vs 0.9209 at σ 1.5). A fixed σ 1.5 is over-smoothed when clean and slightly under-smoothed at the highest noise. A label-free roughness/SNR gate is a hypothesis, not tuned or deployed.
- **What smoothing erases.** In a six-level audit (576 validation images, 34,986 reference columns), of the 1,092 references matched by the raw finder but missed by E, 71.7% are weak columns (raw scaled peak below 0.35) and 22.1% are crowded or merged (neighbour within 8 px). E misses 14.6% of columns that have a neighbour within 8 px, against 4.0% for the raw finder. On columns matched by both detectors, E has lower error from noise-03 onward (0.280 vs 0.604 px) and slightly higher at noise-00 (0.198 vs 0.181 px).
- **The same trade on the experimental images.** E raises pooled experimental F1 from 0.9151 (raw at the same settings) to 0.9502 by cutting false positives from 122 to 57, at the cost of 8 true columns (695 → 687); on the same 687 columns the mean error falls from 0.413 to 0.260 px (−37%).

Our detector does not take this trade. It is trained on unsmoothed images, so it does not have to choose a smoothing strength: weak and closely spaced columns are learned as columns rather than averaged away. On the test split it fails on 26 images, against 47 for the tuned smoother and 126 for the official Gaussian setting.

## How the numbers are measured

- **Same splits.** Validation: 1,152 images (96 scenes × 12 noise levels). Test: 4,848 images (404 scenes × 12). All 12 variants of a scene stay in one split. Experimental: 10 STEM images with approximate reference columns, reported separately and never used for tuning.
- **Same scorer.** Every detection file is scored by the official harness (`python -m atoms_challenge.cli evaluate`): 2 px maximum-cardinality one-to-one matching, pooled F1 = 2TP/(2TP + FP + FN), pooled precision and recall, mean Euclidean error over matched columns only, and failure = per-image F1 < 0.8.
- **Per-method operating points (fixed on validation or starter defaults).** Official raw baseline: σ 0, md 4, th 0.25. Official Gaussian baseline: σ 1.0, md 4, th 0.25. Earlier tuned Gaussian baseline: σ 1.5, md 2, th 0.15. Classical fallback: local shot-noise map, matched Gaussian σ 1.48, CFAR z-score, lattice-disk NMS, weighted centroid. Our method: three U-Nets, 4× rotation TTA, threshold 0.35, disk NMS 2.5 px, weighted-centroid refinement (radius 2.5 px, 2 passes).
- **Fixed before test.** Detector settings (ensemble, TTA, threshold, refinement) were selected on 16 held-out validation scenes (192 images: F1 0.99246, 0.2840 px, 0 failures). Reliability features, model and calibration were selected on the validation split only (scene-grouped out-of-fold). The test split and the experimental images were each evaluated once with the frozen configuration; nothing was tuned on them.
- **Reliability.** Scored against our detector's per-image F1. Validation values are scene-grouped out-of-fold (GroupKFold(5)); test and experimental values use the model fitted on all 1,152 validation images. High-confidence failure = score ≥ 0.90 and F1 < 0.8. Coverage = top-scoring fraction of images (image ID breaks ties).
- **Runtime.** Wall-clock about 0.27–0.41 s per 128×128 image on 2 CPU threads with models loaded; runtime is not part of any score.

Full tables: [docs/DETAILED_RESULTS.md](docs/DETAILED_RESULTS.md) · audit and determinism checks: [docs/AUDITS.md](docs/AUDITS.md) · technical summary: [docs/SUMMARY_1.18_v3.md](docs/SUMMARY_1.18_v3.md) · reproduction recipe: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Limitations

- **Reliability is validated on synthetic data only.** Ten experimental images all pass (F1 0.932–0.987); the ranking there is not significant (ρ = +0.25, p = 0.48) and transfer is not established.
- **Tie-bounded ranking and a thin 0.90 boundary.** 79.39% of test images have F1 = 1.000, so any continuous score is capped at ρ ≈ 0.707. On test, zero high-confidence failures depends on isotonic calibration moving one image from 0.9017 to 0.8996, 0.0004 below 0.90. Validation contains only 7 failures in 6 scenes, so the test split carries more weight.
- **The low end is coarse.** Only 12 test images score below 0.50 and 14 in [0.50, 0.80); all 12 lowest-scoring images share the calibration floor (0.396). The score ranks whole images, not individual columns.
- **The failures are one sparse mode.** All 26 test failures are near-binary sparse images at noise-10/11 (≥ 85% exact zeros, 2–6 unique values). No dedicated mechanism addresses them.
- **Data scope.** The synthetic ladder images are procedural Gaussian lattices, not multislice or electron-dose simulations; scores measure agreement with the reference, not physical accuracy. Experimental references are approximate and omit border columns, and pixels are not calibrated, so errors are in pixels. No out-of-domain benchmark was evaluated.
- **External training data.** One network is trained on the declared 10,000-image ParticleLocSeg training archive (CC BY 4.0) and a second is fine-tuned from it; the archive model scores F1 0.9976 / 0.206 px on its own 500-image hold-out. The heatmap detector needs PyTorch; the fallback needs only NumPy/SciPy.
- **Small selection sample.** Ensemble, TTA, threshold and refinement were chosen on 192 validation images; expect about ±0.002 F1 on unseen scenes from the same generator.

## Reproduce and verify

```bash
pip install -e . && pip install -r requirements.txt   # Python 3.12; CPU only is sufficient
python scripts/verify_results.py                     # ~20 s; 108 checks: reported numbers, CSVs, model smoke test
python -m pytest tests -q                            # starter harness and release tests
```

`verify_results.py` re-checks the reported numbers against the shipped artifacts: headline and per-noise tables, the MD5 table, pooled scores recomputed from the per-image CSVs, reliability Spearman / AUROC / selective curves from the per-image reliability table, the sparsity scan, the prediction-CSV contract, and an end-to-end run of the detector, decoder and reliability model on a synthetic lattice.

Full instructions (data download and preparation, detector and fallback runs, official scoring, figure scripts, runtimes) are in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). After preparing the public data (`atoms_challenge.cli download` / `prepare`; see [`data/README.md`](data/README.md)):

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
| ParticleLocSeg training archive (`dataset.pkl`, 5.98 GB, MD5 `475a89a994b175cf422228c4970fd1f2`) | declared optional external training data: 10,000 synthetic images used to train one network and initialise a second; not redistributed here | same record, **CC BY 4.0** |
| Challenge starter `DL4EM/michack3-trustworthy-atoms` | evaluation harness (`src/atoms_challenge/`), baseline detector family, prediction-CSV contract, data preparation CLI | **MIT** (see [`LICENSE`](LICENSE)) |

No other external data or models were used: no pretrained networks, no Wei benchmark, no proprietary data. Raw challenge data are not redistributed; `atoms_challenge.cli download` / `prepare` fetch them from Zenodo with pinned checksums ([`data/sources.json`](data/sources.json), [`data/README.md`](data/README.md)). Component-by-component attribution is in [`NOTICE_ATTRIBUTION.md`](NOTICE_ATTRIBUTION.md) and [`submission_v3/NOTICE_ATTRIBUTION.md`](submission_v3/NOTICE_ATTRIBUTION.md).

**AI-assistance disclosure.** Research, code, figures, documentation and the accompanying video were produced by Team MoteForge (Peter Zhou, Team Lead; Houxi Zhou) with AI coding agents; the video narration and music were synthesized with SeedAudio 1.5 (Volcengine Ark). All reported results were executed and verified locally with the public data and the official scorer, and reproduce from the released artifacts via `scripts/verify_results.py`.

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
│   ├── Final_Video.mp4           English video (captioned)
│   ├── Final_Subtitles.srt       English subtitles
│   ├── Final_Report.pdf          2-page technical report
│   ├── DETAILED_RESULTS.md       full noise-ladder, reliability, enhancement and experimental tables
│   ├── AUDITS.md                 verification scope, determinism checks, evidence audits
│   ├── SUMMARY_1.18_v3.md        technical summary of the delivered method
│   ├── FIGURES.md                captions, numbers and provenance of the five evidence figures
│   ├── REPRODUCIBILITY.md        environment, data preparation, exact commands, scope notes
│   ├── evaluation.md, baseline-results.md, COLAB.md   starter harness documentation
│   └── figures/                  hero_atoms.png (Figure 1), architecture.png (Figure 2), hero.png
├── tests/                        pytest suite: starter harness tests and release tests
├── notebooks/01_getting_started.ipynb   starter walkthrough
├── data/                         data provenance, pinned checksums, preparation guide
├── legacy_v2/                    earlier tuned Gaussian baseline, kept for reference
└── .github/workflows/ci.yml      CI: pytest and verify_results.py
```

## Licence and citation

- **Our code and documentation** (`submission_v3/`, `scripts/`, `docs/`, `submission_outputs_v3/`) are released under the repository's MIT licence, to the extent permitted by the upstream licences below.
- **Starter harness and documentation** (`src/atoms_challenge/`, parts of `docs/`, `data/`, `tests/`, `notebooks/`, `pyproject.toml`, `LICENSE`) are adapted from `DL4EM/michack3-trustworthy-atoms`, **MIT**.
- **ParticleLocSeg data** are © Henrik Eliasson, **CC BY 4.0**. If you reuse the data or the derived predictions, cite Eliasson & Erni, *npj Computational Materials* (2024), [doi:10.1038/s41524-024-01360-0](https://doi.org/10.1038/s41524-024-01360-0), and Zenodo [10.5281/zenodo.10887716](https://doi.org/10.5281/zenodo.10887716). No source data are redistributed here.
- See [`CITATION.cff`](CITATION.cff) for a machine-readable citation.
