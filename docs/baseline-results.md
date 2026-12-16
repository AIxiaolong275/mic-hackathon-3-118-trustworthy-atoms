# Baseline results

The starter compares the same atom finder on raw and Gaussian-smoothed images, using the default detector settings and a 2-pixel matching tolerance.

| Dataset | Method | F1 | Mean matched position error (pixels) |
|---|---|---:|---:|
| Experimental, 10 images | Raw | 0.9436 | 0.4103 |
| Experimental, 10 images | Gaussian | 0.9274 | 0.2609 |
| Synthetic validation, 108 variants | Raw | 0.8075 | 0.7532 |
| Synthetic validation, 108 variants | Gaussian | 0.9797 | 0.4727 |
| Synthetic test, 252 variants | Raw | 0.8429 | 0.7285 |
| Synthetic test, 252 variants | Gaussian | 0.9692 | 0.4541 |

The synthetic results use the first 30 base scenes: nine validation scenes and 21 test scenes, each with 12 noise variants. F1 pools detection counts; position error averages distances between matched columns.

Gaussian smoothing improves both synthetic scores. On the experimental images, it lowers detection F1 while reducing error among matched columns. Read those metrics together: the matched sets differ between methods.

## Reproduce the comparison

Prepare the experimental data and 30-scene noise-ladder subset using the [data guide](../data/README.md), then run:

```bash
python -m atoms_challenge.cli baseline --data data/prepared/experimental --out outputs/experimental
python -m atoms_challenge.cli baseline --data data/prepared/ladder-30 --split validation --out outputs/ladder-validation
python -m atoms_challenge.cli baseline --data data/prepared/ladder-30 --split test --out outputs/ladder-test
```

Inspect the overlays and per-image CSVs alongside the aggregate scores. Follow the [evaluation protocol](evaluation.md) for confidence, coverage and interpretation.
