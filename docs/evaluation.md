# Evaluation protocol

## Freeze the question before evaluating

Use a **2-pixel matching radius** for the shared comparison. Select detector parameters, smoothing and confidence on development scenes, then freeze them. Do not tune on the ten experimental images or use their reference columns at inference. Declare all training and tuning data in your submission.

Compare the same atom finder with and without enhancement. A learned method may add a separate comparison, but avoid attributing improvements to denoising if the detector also changed. No prediction filtering is done by the supplied scorer: confidence ranks **whole images** for selective evaluation.

## Interpretation

Experimental annotations are approximate references. The synthetic images are procedural Gaussian lattices, rather than a physical electron-dose simulation. Scores measure agreement with these references; they do not establish exact atomic positions or physical measurement accuracy.

## Matching and units

Coordinates are `(x,y)=(column,row)` in pixels. Matching is one-to-one, first maximizing the number of pairs within tolerance, then minimizing the total matched distance. This prevents a greedy nearest-neighbor match from needlessly losing true positives. Duplicate predictions produce false positives.

- Precision: TP / (TP + FP); recall: TP / (TP + FN).
- F1: 2 TP / (2 TP + FP + FN). Full-coverage counts are pooled across images.
- Position error: mean and median Euclidean distance for **matched columns only**, in pixels. Always read it alongside detection scores: a method can improve matched-only error by missing difficult atoms.
- Per-image nm error appears only when explicit, valid pixel calibration exists. ParticleLocSeg has no per-image calibration, so its physical-unit errors are null.

An empty reference and empty prediction has precision/recall/F1=1; an empty prediction with nonempty reference scores F1=0 and has null matched-coordinate error. Failed images cannot be silently dropped. Pixel errors pooled across differing calibration scales are not a common physical resolution: inspect the Wei per-image nm results and material strata instead.

## Reliability and coverage

The baseline confidence is the median local prominence relative to a robust image-noise estimate. It is **not a probability** and is not calibrated. A high value does not establish a physically correct measurement. Per-column confidence is provided as a starting signal; evaluation currently uses image confidence.

The scorer ranks images by decreasing confidence (image ID breaks ties), then retains approximately 25%, 50%, 75% and 100%; actual coverage is reported after rounding. A declared starter reliability failure is image F1 < 0.8. Use this fixed threshold for the shared starter comparison; report any additional success criterion separately.

Always report:

- Full-coverage detection/localization metrics.
- Actual accepted image coverage and accepted-image failure rate.
- **Reliable yield = accepted images with F1 ≥ 0.8 / all images**, which makes abstention visible.

There is no single leaderboard number to maximize by abstaining. A system that accepts nothing does no useful work. Missing image rows are an error; zero detections use an explicit row. Never give only accepted-subset F1 as the headline. Report any additional success criterion alongside the shared metrics.

Noise variants are correlated observations of the same base scene. All must share one split. Report per-noise results and scene-level variation; any bootstrap/confidence intervals must resample scene groups, not individual variants. The ten experimental images are a small transfer demonstration, not a claim of universal robustness.

## Prediction format

CSV columns:

```csv
image_id,x,y,confidence,image_confidence
particlelocseg-experimental-00000-original,23.4,51.2,0.71,0.65
particlelocseg-experimental-00000-original,48.1,50.9,0.58,0.65
particlelocseg-experimental-00001-original,,,,0.10
```

There is one row per column. For an image with no detections, supply exactly one row with both coordinate fields blank. `image_confidence` must be identical across that image's rows and finite; larger means more reliable. `confidence` is an optional per-column signal, not used by this scorer. An optional `method` column lets the baseline keep raw and Gaussian results in one file; choose a method when evaluating multi-method output. Every selected image must be present, and unknown IDs are rejected.

```bash
python -m atoms_challenge.cli evaluate --data data/prepared/experimental --predictions predictions.csv --out outputs/my-method
```

The evaluator writes `summary.json`, `per_image.csv` and `selective.csv`. The baseline additionally writes `predictions.csv` and `baseline.png`. `group_id`, `domain`, and `noise_level` in per-image results support more detailed analysis.

## Ideas to explore

Replace the heuristic uncertainty estimator, add calibration on development scenes, compare different denoisers, quantify coordinate shifts induced by enhancement, or identify where the synthetic-to-experimental transfer breaks. Explain hallucinated/missing columns and measurement failure, not just image sharpness. Spatial reliability maps are encouraged; the starter supplies coordinate-level confidence and a simple visual overlay rather than a validated pixel-level uncertainty map.
