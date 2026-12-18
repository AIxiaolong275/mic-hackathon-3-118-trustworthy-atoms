# Notice and attribution

This repository is the Challenge 1.18 (*"Can we trust the atoms?"*) entry of **Microscopy Hackathon 3**,
by **Team MoteForge — Peter Zhou (Team Lead), Houxi Zhou**.
It adapts the official challenge starter and adds the frozen v3 solution. Licences and provenance are
listed below; the package-level notice is in [`submission_v3/NOTICE_ATTRIBUTION.md`](submission_v3/NOTICE_ATTRIBUTION.md)
and data provenance in [`data/README.md`](data/README.md).

## 1. Starter code and documentation — MIT

`src/atoms_challenge/`, `tests/test_core.py`, `data/README.md`, `data/sources.json`, `docs/evaluation.md`,
`docs/baseline-results.md`, `docs/COLAB.md`, `notebooks/01_getting_started.ipynb`, `pyproject.toml`,
`README` excerpts and `LICENSE` are adapted from the challenge starter repository
**DL4EM/michack3-trustworthy-atoms** (MIT License, Copyright (c) 2026 MIC Hackathon 3 local challenge
contributors). The starter's local-maxima + centroid detector family, data preparation/checksum tooling,
evaluation harness, prediction-CSV contract and configuration conventions originate there.

## 2. What we added (MIT, to the extent permitted by upstream licences)

| Path | Content |
|---|---|
| `submission_v3/` | delivered method: TinyUNet heatmap ensemble (`model.py`, `decode.py`, `detector_hm.py`), frozen entry point (`method.py`), 116 v4 pixel-only reliability features (`features_v4.py`), NumPy/SciPy-only fallback (`classical_v3_fallback.py`; no PyTorch, scikit-learn or joblib), checkpoints and v5 reliability model (`models/`), package README and notice |
| `submission_outputs_v3/` | frozen outputs: `results_v3.json`, prediction CSVs, evaluation summaries (`eval_validation/`, `eval_ladder_test/`, `eval_experimental/`), per-image reliability tables, classical fallback summaries, `verification_predictions.json`, the five evidence figures (`figures/`) and the sparsity cache |
| `scripts/` | `verify_results.py` (release self-check), `make_figures_v3.py` (five evidence figures), `make_docs_figures.py` (README hero and architecture panels) |
| `docs/` | `DETAILED_RESULTS.md` (full result tables), `AUDITS.md` (verification and audit record), `SUMMARY_1.18_v3.md`, `REPRODUCIBILITY.md`, `FIGURES.md`, `Final_Report.pdf`, `Final_Video.mp4`, `Final_Subtitles.srt`, `figures/` |
| `tests/test_release.py` | release-integrity tests |

`features_v4.py` contains a local copy of `match_coordinates` from `atoms_challenge.metrics` (MIT starter),
so the reliability extractor does not depend on the starter package being importable.

## 3. Data — ParticleLocSeg, CC BY 4.0 (not redistributed)

- **Henrik Eliasson, "Model Weights and Data", Zenodo, 2024.** Dataset DOI
  [10.5281/zenodo.10887716](https://doi.org/10.5281/zenodo.10887716), licence
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Associated publication: Eliasson, H. and Erni, R., "Localization and segmentation of atomic columns in
  supported nanoparticles for fast scanning transmission electron microscopy", *npj Computational Materials*
  (2024), [doi:10.1038/s41524-024-01360-0](https://doi.org/10.1038/s41524-024-01360-0). Original author code:
  <https://github.com/benke97/ParticleLocSeg>.
- Files used through the starter downloader (`data/sources.json`): `simulated_SSIM_test_set.pkl` (ladder-500,
  500 scenes × 12 noise variants; MD5 `5ead6d36c9a12de27d9cc72bd96057a6`), `experimental_test_set.pkl`
  (10 experimental images with approximate references; MD5 `56bed6de4121b6af80567d7b856a6c83`), and the
  optional **training archive** `dataset.pkl` (10,000 synthetic training images; 5,981,153,392 bytes;
  MD5 `475a89a994b175cf422228c4970fd1f2`).
- **Declared external training data:** the training archive was used to train the `arch_unet8d2_a`
  checkpoint and to initialise the fine-tuned `ft_unet8d2_a` checkpoint (8,950/500 archive split; see
  `submission_v3/NOTICE_ATTRIBUTION.md`). It is permitted optional training data of the challenge and is
  **not** redistributed here. No other external data, pre-trained networks or benchmark datasets were used.
- The synthetic scenes are procedural Gaussian lattices, not multislice or electron-dose simulations;
  experimental references are approximate and omit some border columns. Pixel calibration is absent from
  these files, so errors are reported in pixels.

## 4. Derived artifacts and scope

- `submission_outputs_v3/predictions_*.csv` are our model's predictions on the public challenge splits;
  they are released for transparency and reproducibility, inherit the CC BY 4.0 attribution of the source
  data, and must not be read as ground truth.
- The challenge data files themselves, raw prepared arrays (`data/raw/`, `data/prepared/`) and any
  non-public evaluation data are not included in this repository.

## 5. Notes on this public copy

- `docs/DETAILED_RESULTS.md`, `docs/AUDITS.md`, `docs/Final_Video.mp4` and `docs/Final_Subtitles.srt` were
  added for the public release; all numeric results and the frozen figures are unchanged.
- Working-directory names were removed from code comments/docstrings and from the JSON provenance strings;
  the `files` hash table in `submission_outputs_v3/results_v3.json` was refreshed to match the shipped files.
- `scripts/make_figures_v3.py` paths were adapted to this repository layout; the five figures in
  `submission_outputs_v3/figures/` are the frozen originals.
- The fallback's command-line interface (`classical_v3_fallback.py`) was adapted to the public data layout;
  the detector functions are unchanged (verified by AST comparison against the frozen source).
- `src/atoms_challenge/download.py` closes the temporary `.part` file before verifying/replacing it,
  a Windows portability fix for `fetch(local_file=...)`; behaviour is unchanged on POSIX.
- All numeric results are unchanged.
