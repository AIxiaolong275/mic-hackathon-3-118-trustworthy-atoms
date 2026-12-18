# Reproducibility — "Can we trust the atoms?" (Challenge 1.18)

This file describes how to reproduce the frozen results, figures and checks from a clean checkout.
For the method itself see the [README](../README.md) and [`submission_v3/README.md`](../submission_v3/README.md);
for the full number tables see [`DETAILED_RESULTS.md`](DETAILED_RESULTS.md) and
[`../submission_outputs_v3/results_v3.json`](../submission_outputs_v3/results_v3.json); verification scope
and audit details are in [`AUDITS.md`](AUDITS.md), and the technical summary is [`SUMMARY_1.18_v3.md`](SUMMARY_1.18_v3.md).

Dependencies at inference: the heatmap detector requires PyTorch; the reliability score requires
scikit-learn and joblib; feature extraction and the fixed-finder analyses use NumPy and SciPy; the
`classical_v3` fallback uses NumPy/SciPy only (no PyTorch, scikit-learn or joblib). The starter harness
alone uses NumPy, SciPy and matplotlib.

## 1. Environment

Tested on Windows 11 with CPython 3.12.10, CPU only (no GPU), 2 threads, under shared load:

| Package | Version | Needed for |
|---|---|---|
| numpy | 2.3.5 | everything |
| scipy | 1.18.1 | everything |
| scikit-learn | 1.9.1 | reliability v5 model (`reliability_v5.joblib`) |
| joblib | 1.5.3 | loading the reliability model |
| torch | 2.15.0+cpu | heatmap ensemble detector |
| matplotlib | 3.11.2 | figures |
| pandas | 3.1.1 | data preparation and CSV inspection only |
| pytest | 9.2.0 | `pytest tests -q` |

```bash
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e .                            # starter harness: numpy, scipy, matplotlib
python -m pip install -r requirements.txt             # + scikit-learn, joblib, torch, pandas, pytest
```

A CPU-only torch wheel is sufficient (`pip install torch --index-url https://download.pytorch.org/whl/cpu`).
Without `pip install -e .`, prefix `python -m atoms_challenge.cli ...` commands with `PYTHONPATH=src`
(PowerShell: `$env:PYTHONPATH = "src"`); `scripts/verify_results.py` and `pytest tests -q` need no install.
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` default to 2 inside
`submission_v3/method.py`; `torch.set_num_threads(2)` is called when checkpoints are loaded.

## 2. Data (public, not redistributed)

All data come from Zenodo record [10.5281/zenodo.10887716](https://doi.org/10.5281/zenodo.10887716)
(ParticleLocSeg, CC BY 4.0). Sizes and MD5 checksums are pinned in [`../data/sources.json`](../data/sources.json)
and verified by the downloader.

```bash
# experimental set (1.33 MB): 10 images with approximate reference columns
python -m atoms_challenge.cli download
python -m atoms_challenge.cli prepare --source data/raw/experimental_test_set.pkl --out data/prepared/experimental

# controlled noise ladder (1.05 GB): 500 scenes x 12 noise/quantisation variants
python -m atoms_challenge.cli download --kind ladder --allow-large
python -m atoms_challenge.cli prepare --kind ladder --allow-large \
    --source data/raw/simulated_SSIM_test_set.pkl --out data/prepared/ladder-500

# optional, only to retrain the archive checkpoint (5.98 GB): the declared training archive
python -m atoms_challenge.cli download --kind training --allow-large
python -m atoms_challenge.cli prepare --kind training --allow-large \
    --source data/raw/dataset.pkl --out data/prepared/training
```

`prepare` without `--max-scenes` yields the full ladder-500 split: **96 validation scenes / 1,152 images**
and **404 test scenes / 4,848 images**. Splits are deterministic from `sha256(group_id) % 5` in
`src/atoms_challenge/data.py`; all variants of a scene share one split. Preparation needs several GB of
free RAM (the ladder pickle is loaded whole) and the `pandas` extra (`pip install -e '.[synthetic]'`).

## 3. Reproduce the reported numbers

Run from the repository root.

```bash
# 1) frozen v3 predictions (outputs/ is git-ignored)
python submission_v3/method.py --data-dir data/prepared/ladder-500 --split test \
    --out outputs/predictions_ladder_test_v3.csv
python submission_v3/method.py --data-dir data/prepared/experimental --split test \
    --out outputs/predictions_experimental_v3.csv

# 2) official scorer
python -m atoms_challenge.cli evaluate --data data/prepared/ladder-500 --split test \
    --predictions outputs/predictions_ladder_test_v3.csv --out outputs/eval_ladder_test
python -m atoms_challenge.cli evaluate --data data/prepared/experimental --split test \
    --predictions outputs/predictions_experimental_v3.csv --out outputs/eval_experimental

# 3) NumPy/SciPy-only fallback (no PyTorch, scikit-learn or joblib)
python submission_v3/classical_v3_fallback.py --data-dir data/prepared/ladder-500 --split test \
    --out outputs/classical_v3_test.csv
python -m atoms_challenge.cli evaluate --data data/prepared/ladder-500 --split test \
    --predictions outputs/classical_v3_test.csv --out outputs/eval_classical_v3
```

Expected outputs (2 px matching, failure = F1 < 0.8):

| Artifact | F1 | Precision | Recall | Mean error (px) | Failures |
|---|---:|---:|---:|---:|---:|
| `eval_ladder_test/summary.json` — v3 (`submission_outputs_v3/`) | 0.992117 | 0.991811 | 0.992424 | 0.278338 | 26 |
| `eval_experimental/summary.json` — v3 | 0.973574 | 0.951087 | 0.997151 | 0.165577 | 0 |
| `eval_validation/summary.json` — v3 | 0.991931 | 0.992094 | 0.991768 | 0.274070 | 7 |
| `classical_v3_ladder_test_summary.json` — fallback, test | 0.980005 | 0.985456 | 0.974614 | 0.373641 | 48 |
| `classical_v3_experimental_summary.json` — fallback, experimental | 0.955326 | 0.922975 | 0.990028 | 0.233912 | 0 |
| `classical_v3_validation_summary.json` — fallback, validation | 0.981261 | 0.987114 | 0.975476 | 0.360840 | 12 |

Frozen artifacts and determinism:

- `submission_outputs_v3/predictions_ladder_test_v3.csv` (297,952 rows / 4,848 images; MD5
  `63a26a941a3585a95b0cc5fdf73258fe`) and `predictions_experimental_v3.csv` (736 rows / 10 images;
  MD5 `c0b6af2d0dbb60b46c609aa62ce409a0`) are the frozen v3 predictions with `image_confidence` = the
  v5 isotonic-calibrated reliability score. A rerun of `method.py` reproduces the detections and scores
  exactly on the tested images (max |Δxy| = 0, max |Δconf| = 1e-5 from 5-decimal CSV rounding, max
  |Δimage_confidence| = 0); two runs on the same 4 images produced byte-identical CSVs.
- `submission_outputs_v3/eval_*/` are the official-CLI outputs on those CSVs.
- `submission_outputs_v3/eval_validation/` is the official-CLI evaluation of the frozen heatmap
  predictions on the 1,152 validation images. Note: validation images include scenes seen by
  two of the three models, so this number is mildly optimistic; the clean unseen-scene estimate is the
  16-scene holdout-192: F1 0.99246, error 0.2840 px, 0 failures).
- `submission_outputs_v3/reliability_test_v3.csv` (and `reliability_experimental_v3.csv`) contain the
  per-image reliability scores (`score_v5` raw, `score_v5_cal` delivered), F1/FP/FN and the comparison
  scores; `scripts/verify_results.py` recomputes Spearman, AUROC, high-confidence failures and the
  selective curve from them.
- `submission_outputs_v3/results_v3.json` is the frozen results object. In this public copy, local
  absolute paths and working-directory names were replaced by repository-relative paths and the `files`
  MD5/size table was refreshed to match the shipped files; all 1,465 numeric values are identical to
  the frozen original. `scripts/verify_results.py` checks the hash table and the headline numbers.
- Model checkpoints (`submission_v3/models/`) are byte-identical to the trained artifacts; MD5s are in
  `submission_v3/NOTICE_ATTRIBUTION.md`.

## 4. Verify the release (no data download needed)

```bash
python scripts/verify_results.py        # number, CSV and end-to-end model checks (~10-20 s)
python -m pytest tests -q               # starter harness tests + release tests
```

`verify_results.py` needs only the standard library + numpy for groups A and B. Group C (model smoke
test) runs when torch, scikit-learn and joblib are importable, and prints `SKIP` lines otherwise. It uses
a synthetic lattice image generated in the script — no challenge data are required. `--no-model` skips
group C explicitly.

## 5. Regenerate the figures

```bash
# five evidence figures -> submission_outputs_v3/figures/ (path mapping in scripts/make_figures_v3.py)
python scripts/make_figures_v3.py                # all five; needs data/prepared/ (figs 1, 4, 5 need images)
python scripts/make_figures_v3.py --figs 2,3     # ladder + reliability figures need no prepared images

# README hero + architecture schematic -> docs/figures/
python scripts/make_docs_figures.py              # hero needs data/prepared/ladder-500; --arch alone needs nothing
python scripts/make_docs_figures.py --data-dir /path/to/prepared/ladder-500
```

`fig4_test_sparsity.csv` is a cached per-test-image sparsity scan (exact-zero fraction, unique-value
count, F1, delivered score) used by figure 4; `--force-sparsity` recomputes it (~40 s, needs the test
`.npz` files). PNG bytes may differ across matplotlib versions; the plotted numbers do not.

## 6. Training and model selection (not shipped as scripts)

The three TinyUNet checkpoints were trained by Team MoteForge on 64×64 random crops (batch 16, AdamW/OneCycle,
dihedral augmentation) from the declared 10,000-image ParticleLocSeg training archive (9,500 train /
500 hold-out; checkpoint 1) and from 80 ladder-500 validation scenes (960 images; checkpoints 2 and 3).
The ensemble/decode configuration was selected on 16 held-out validation scenes. The v5 reliability
feature-set/model was selected among 35 fixed configurations by scene-grouped out-of-fold composite on
the validation split; the isotonic calibration was fitted on validation OOF5 predictions only. Training
scripts were research code and are not part of this release; the trained artifacts and the full
selection records (`submission_outputs_v3/reliability_v5_model_selection.json`,
`results_v3.json → metadata.frozen_detector_config`) are. No test or experimental data were used in any
of these steps.

## 7. Earlier Gaussian baseline (legacy_v2)

`legacy_v2/` keeps the earlier Gaussian baseline (`submission/method.py` = Gaussian σ 1.5, md 2, th 0.15 +
19-feature ExtraTrees; test F1 0.9783 / 0.408 px / 47 failures; experimental 0.9502 / 0.260 px) with its
summary, video script, tutorial notebook and per-image evaluation CSVs. Its prediction tables (32 MB) and
experiment caches are intentionally not included. It is kept so the "earlier Gaussian baseline (v2)" rows
in the comparison tables can be traced; it is not the delivered method.
