# Public data and provenance

Data are downloaded separately; this repository does not redistribute the source datasets. The downloader's pinned sources are recorded in [sources.json](sources.json) and implemented in `src/atoms_challenge/sources.py`.

## ParticleLocSeg

**Henrik Eliasson, “Model Weights and Data”, Zenodo, 2024.**
[Dataset DOI 10.5281/zenodo.10887716](https://doi.org/10.5281/zenodo.10887716).
[CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).
Associated publication: Eliasson, H. and Erni, R., “Localization and segmentation of atomic columns in supported nanoparticles for fast scanning transmission electron microscopy”, npj Computational Materials (2024), [doi:10.1038/s41524-024-01360-0](https://doi.org/10.1038/s41524-024-01360-0).
[Original author code](https://github.com/benke97/ParticleLocSeg).

| Source file | Download size | Purpose | Convention |
|---|---:|---|---|
| `experimental_test_set.pkl` | 1,329,340 bytes | 10 experimental images, evaluation only | Source points `(row,col)` pixels → our `(x,y)=(col,row)` |
| `simulated_SSIM_test_set.pkl` | 1,052,906,581 bytes | 500 base scenes × 12 noise variants | Source table `(x,y)` fractions → multiply by image width/height |
| `dataset.pkl` | 5,981,153,392 bytes | Optional 10,000 synthetic training images | Same fractional coordinates |

The experimental images depict supported nanoparticles. Synthetic scenes are **procedural images**, not multislice simulations. Pixel size is absent from these files: use pixels, not pm or nm. A paper-level acquisition calibration is not assigned to individual images without a verified mapping. The experimental file contains ten images, although the paper describes nine manually annotated experimental images; use the actual file count and retain this discrepancy in reports.

Derived NPZ files change format and coordinate order, and the challenge partitions the synthetic test scenes into development/evaluation groups. These changes must be acknowledged in reuse. Source particle/support class labels and density maps are not needed by the starter's all-column detection task and are omitted from its NPZ representation.

### Checksums and safe preparation

MD5 values are pinned from the Zenodo file metadata and detect corruption, not malicious replacement. Obtain the files through the cited source over HTTPS; check source provenance as well as checksums. The converter verifies bytes before reading. Its pickle reader rejects arbitrary Python globals and only permits necessary NumPy/pandas constructors. This reduces code-execution exposure but is not a resource-exhaustion sandbox. Do not use it for arbitrary unknown pickles.

The downloader validates an existing cache and fails on corruption rather than overwriting it. `--local-file` validates and copies a source without modifying the original. Raw downloads, prepared data, and outputs are Git-ignored. Preparation refuses to overwrite an existing manifest.

## Run the experimental dataset

The default download is only **1.33 MB**: ten annotated ParticleLocSeg experimental images. The downloader and converter verify its size and checksum.

```bash
python -m atoms_challenge.cli download
python -m atoms_challenge.cli prepare --source data/raw/experimental_test_set.pkl --out data/prepared/experimental
python -m atoms_challenge.cli baseline --data data/prepared/experimental --out outputs/experimental
```

Develop parameters on synthetic validation scenes, freeze them, then evaluate transfer on the ten experimental images.

If you already have the original source file, validate and copy it without altering it:

```bash
python -m atoms_challenge.cli download --local-file /path/to/experimental_test_set.pkl
```

If a download host is unavailable, download the exact file through its [Zenodo record](https://zenodo.org/records/10887716), then use this local-file command. Do not disable checksum checks.

## Use the controlled noise ladder

The **1.05 GB** synthetic test archive contains 500 base scenes, each with 12 noise variants. Preparation loads the entire pickle into memory even with `--max-scenes`; allow several GB of free RAM and disk. Synthetic tables require the optional pandas dependency.

```bash
python -m pip install -e '.[synthetic]'
python -m atoms_challenge.cli download --kind ladder --allow-large
python -m atoms_challenge.cli prepare --kind ladder --allow-large --source data/raw/simulated_SSIM_test_set.pkl --max-scenes 30 --out data/prepared/ladder-30
python -m atoms_challenge.cli baseline --data data/prepared/ladder-30 --split validation --out outputs/ladder-validation
python -m atoms_challenge.cli baseline --data data/prepared/ladder-30 --split test --out outputs/ladder-test
```

Omit `--max-scenes` to prepare all 500 scenes. All variants of one base scene remain in the same split. The source's synthetic test set is deterministically partitioned into development-validation and evaluation subsets for this challenge; this is not the original authors' split. The optional **5.98 GB training archive** uses `download --kind training --allow-large` and `prepare --kind training --allow-large ...`; it is unnecessary for the starter. Existing model predictions in that archive are ignored.

## Optional Wei experimental transfer

**Jingrui Wei, Ben Blaiszik, Dane Morgan and Paul Voyles, “Benchmark Dataset for Locating Atoms in STEM images”, Materials Data Facility.**
[Dataset DOI 10.18126/E73H-3W6N](https://doi.org/10.18126/E73H-3W6N), **CC BY 4.0**.
Associated paper: Wei et al., “Benchmark tests of atom segmentation deep learning models with a consistent dataset”, Microscopy and Microanalysis 29(2), 552–562 (2023), [doi:10.1093/micmic/ozac043](https://doi.org/10.1093/micmic/ozac043).

1. Follow the DOI to the Materials Data Facility download entry and obtain `wei_atom.h5` (approximately 234 MB).
2. Record the source URL, license and SHA256 checksum of your downloaded file. Use that checksum to verify the file during import.
3. Import the experimental `/raw` images only:

```bash
python -m pip install -e '.[wei]'
sha256sum /path/to/wei_atom.h5
python -m atoms_challenge.cli prepare-wei --source /path/to/wei_atom.h5 --sha256 THE_RECORDED_SHA256 --out data/prepared/wei-experimental
python -m atoms_challenge.cli baseline --data data/prepared/wei-experimental --out outputs/wei-experimental
```

The benchmark file has 299 images (104 experimental, 195 simulated in its metadata). The importer selects `Type` beginning `exp`, reads coordinates as `(x,y)`, and converts positive finite `pixelsize_pm` to nm by dividing by 1000. Missing calibration remains missing. It requires `/raw` and `/imgs` shapes to agree. Inspect reference-coordinate overlays on `/raw` and verify pixel calibration before interpreting transfer results; equal array shapes alone do not establish alignment.

These experimental labels are approximate hand-labelled/fitted references. Keep them evaluation-only. The file includes materials and acquisition conditions with different calibrations, so pooled pixel errors are not a common physical measurement. Report per-image nm errors where calibration exists, and stratify by material in your transfer results.

## Prepared format

`manifest.csv` has `image_id,file,group_id,split,domain,noise_level,pixel_size_nm,source`. Each `images/<id>.npz` contains numeric arrays `image` (2D) and `xy` (N×2, column,row pixels); reads use `allow_pickle=False`. `metadata.json` identifies provenance, license, and preparation choices. All noise variants share a base-scene group. Blank calibration means unknown.
