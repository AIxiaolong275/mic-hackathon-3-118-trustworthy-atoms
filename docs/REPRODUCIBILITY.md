# Reproducibility — "Can we trust the atoms?" (Challenge 1.18)

## Environment

Tested on Windows 11, CPython 3.12.10:

| package | version |
|---|---|
| numpy | 2.3.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| pandas | 3.1.1 (data preparation only) |
| matplotlib | 3.11.2 |

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e '.[synthetic]'             # starter + pandas (data preparation)
python -m pip install "scikit-learn==1.9.1"         # required by submission/method.py
```
(`pyproject.toml` now also defines a `submission` extra with scikit-learn; either works.)

## Data (public, not redistributed)

Downloaded from Zenodo record 10.5281/zenodo.10887716 (ParticleLocSeg, CC BY 4.0) through the
starter CLI; checksums are verified by the downloader (`sources.json`).

```bash
python -m atoms_challenge.cli download
python -m atoms_challenge.cli prepare --source data/raw/experimental_test_set.pkl --out data/prepared/experimental
python -m atoms_challenge.cli download --kind ladder --allow-large
python -m atoms_challenge.cli prepare --kind ladder --allow-large \
    --source data/raw/simulated_SSIM_test_set.pkl --out data/prepared/ladder-500
```
(`--max-scenes 30` would create the 30-scene dev subset `ladder-30`; omit it for all 500 scenes →
96 validation scenes / 1152 images and 404 test scenes / 4848 images. Splits are deterministic from
`sha256(group_id) % 5` in `src/atoms_challenge/data.py`; all variants of a scene share a split.)

## Commands

```bash
# 1) Validation-only detector sweep (29 configs; ~5 min with 2 workers)
python experiments/exp_detector_v2.py          # -> experiments/exp_detector_v2_validation.json

# 2) Final candidate evaluation on test + experimental (reported once; ~5 min, 3 workers)
python experiments/eval_final_candidates.py    # -> experiments/final_candidate_test.json

# 3) Rebuild every submission artifact (~5 min with --workers 4):
python experiments/build_submission.py --workers 4
#    -> submission_outputs/predictions_*.csv, eval_*/, results.json, reliability_test.csv, figures/
#    (re-runs the official atoms_challenge evaluate on both prediction CSVs)

# 4) Reliability feature/model comparison (already executed; needs cached features)
python experiments/exp_rel_v2.py               # cache extraction + initial comparison (~6 min)
python experiments/rel_v3_models.py            # model families on chosen-detector targets (~1 min)
```

## What each output is

- `submission_outputs/predictions_ladder_test_tuned.csv` — 4848 test images (287k+ rows; `image_confidence`
  = learned reliability; `confidence` = per-column prominence confidence).
- `submission_outputs/predictions_experimental_tuned.csv` — 10 experimental images.
- `submission_outputs/eval_ladder_test/`, `eval_experimental/` — official `atoms_challenge evaluate`
  (`summary.json`, `per_image.csv`, `selective.csv`; 2 px tolerance, F1 ≥ 0.8 success).
- `submission_outputs/results.json` — all tables: detector comparison (6 configs × val/test), per-noise
  breakdown, reliability stats (in-sample, scene-grouped OOF, test + cluster-bootstrap CI, calibration),
  experimental transfer, per-image experimental table.
- `submission_outputs/reliability_test.csv` — per-image reliability, F1, FP/FN and the 19 features.
- `submission_outputs/figures/fig1–fig5.png` — reliability/selective/calibration/error-coverage, detector
  comparison, synthetic examples with unreliable-region overlay, experimental transfer, noise breakdown.
- `outputs/` — earlier starter-era / exploratory outputs (ladder-30 validation baselines); superseded by
  `submission_outputs/`.

## Notes on reproducibility scope

- Numeric metrics reproduce with the pinned versions above. CSV line endings and PNG bytes may differ
  across OS/library versions; metrics are unaffected.
- Model selection and its disclosure are documented in `docs/SUMMARY_1.18.md` and in the docstring of
  `submission/method.py` (σ = 1.2 exploration vs the validation-selected final config).
- No bootstrap or confidence interval in this repository resamples individual noise variants; all
  intervals (scene-cluster bootstrap for test Spearman) resample scene groups, as required.
