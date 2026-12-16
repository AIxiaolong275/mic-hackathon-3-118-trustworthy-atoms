"""Convert pinned public sources without running arbitrary pickle constructors."""

from pathlib import Path

import numpy as np

from .data import save_dataset, split_for_group, to_xy
from .download import verify
from .restricted_pickle import load, load_names
from .sources import SOURCES


def particlelocseg(path, out, kind="experimental", max_scenes=None, allow_large=False):
    if kind != "experimental" and not allow_large:
        raise ValueError(
            "Large-source preparation requires --allow-large; unpickling needs several GB RAM"
        )
    verify(path, SOURCES[kind])
    with Path(path).open("rb") as fh:
        data = load(fh, allow_pandas=kind != "experimental")
    limit = (
        len(data["images"])
        if max_scenes is None
        else min(max_scenes, len(data["images"]))
    )
    if limit <= 0:
        raise ValueError("max_scenes must be positive")

    def samples():
        for i in range(limit):
            group = f"particlelocseg-{kind}-{i:05d}"
            if kind == "experimental":
                images = [("original", data["images"][i])]
                xy = to_xy(data["points"][i], np.asarray(images[0][1]).shape, "row-col")
                split, domain = "test", "experimental"
            else:
                base = np.asarray(data["images"][i])
                frame = data["dataframes"][i]
                xy = to_xy(
                    np.column_stack([frame["x"], frame["y"]]), base.shape, "fraction-xy"
                )
                images = (
                    [
                        (f"noise-{j:02d}", image)
                        for j, image in enumerate(data["benchmark_sets"][i])
                    ]
                    if kind == "ladder"
                    else [("original", base)]
                )
                split, domain = (
                    ("train" if kind == "training" else split_for_group(group)),
                    "procedural-synthetic",
                )
            for level, image in images:
                yield dict(
                    image_id=f"{group}-{level}",
                    image=image,
                    xy=xy,
                    group_id=group,
                    split=split,
                    domain=domain,
                    noise_level=level,
                    pixel_size_nm="",
                    source="doi:10.5281/zenodo.10887716",
                )

    return save_dataset(
        samples(),
        out,
        {
            "dataset": "ParticleLocSeg",
            "kind": kind,
            "source": "https://doi.org/10.5281/zenodo.10887716",
            "license": "CC-BY-4.0",
            "coordinate_order": "xy = column,row",
            "coordinate_unit": "pixel",
            "source_md5": SOURCES[kind]["md5"],
            "experimental_labels": "approximate references",
            "split_note": "All experimental images test-only. Synthetic variants share base-scene split. Original synthetic test set partitioned into development validation and test; not an official source split.",
        },
    )


def wei(path, out, expected_sha256):
    import hashlib

    import h5py

    checksum = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            checksum.update(block)
    if checksum.hexdigest() != expected_sha256.lower():
        raise ValueError(
            "Wei local SHA256 does not match the recorded download checksum"
        )

    def samples():
        with h5py.File(path, "r") as f:
            table = f["metadata/table"]
            numbers = load_names(table.attrs["values_block_0_kind"])
            strings = load_names(table.attrs["values_block_1_kind"])
            for row in table:
                meta = dict(
                    zip(numbers, map(float, row["values_block_0"]), strict=True)
                )
                meta.update(
                    zip(
                        strings,
                        [x.decode().rstrip("\x00") for x in row["values_block_1"]],
                        strict=True,
                    )
                )
                if not meta["Type"].lower().startswith("exp"):
                    continue  # experimental transfer only
                key = meta["key"]
                image = np.asarray(
                    f["raw"][key]
                )  # do not silently substitute processed /imgs
                if image.shape != f["imgs"][key].shape:
                    raise ValueError(
                        "Wei /raw and /imgs shapes differ; verify coordinate registration before import"
                    )
                xy = to_xy(f["coords"][key][()], image.shape, "xy")
                pixel_pm = next(
                    (v for k, v in meta.items() if k.lower().startswith("pixelsize")),
                    None,
                )
                pixel_nm = (
                    pixel_pm / 1000
                    if pixel_pm is not None and np.isfinite(pixel_pm) and pixel_pm > 0
                    else ""
                )
                yield dict(
                    image_id=f"wei-{key}",
                    image=image,
                    xy=xy,
                    group_id="wei-experimental-transfer",
                    split="test",
                    domain="experimental",
                    noise_level="original",
                    pixel_size_nm=pixel_nm,
                    source="doi:10.18126/E73H-3W6N",
                )

    return save_dataset(
        samples(),
        out,
        {
            "dataset": "Wei atom benchmark",
            "source": "https://doi.org/10.18126/E73H-3W6N",
            "license": "CC-BY-4.0",
            "source_sha256": expected_sha256,
            "image_key": "/raw",
            "coordinate_order": "xy = column,row",
            "coordinate_unit": "pixel",
            "split_note": "Experimental-only evaluation; no training/development selection allowed.",
        },
    )


def demo(out):
    """Tiny deterministic procedural fixture; not a dataset and not scientific evidence."""
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[:64, :64]
    samples = []
    for scene in range(6):
        xy = np.array(
            [(x, y) for y in range(10, 58, 10) for x in range(10, 58, 10)], dtype=float
        )
        xy += rng.uniform(-1, 1, xy.shape)
        clean = sum(
            np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.2**2)) for x, y in xy
        )
        group = f"demo-scene-{scene:02d}"
        for level, noise in enumerate([0.08, 0.25, 0.5]):
            samples.append(
                dict(
                    image_id=f"{group}-noise-{level}",
                    image=clean + rng.normal(0, noise, clean.shape),
                    xy=xy,
                    group_id=group,
                    split="validation" if scene < 2 else "test",
                    domain="demo-only",
                    noise_level=str(level),
                    pixel_size_nm="",
                    source="repository-demo-generator",
                )
            )
    return save_dataset(
        samples,
        out,
        {
            "dataset": "NON-SCIENTIFIC DEMO FIXTURE",
            "license": "MIT",
            "purpose": "Software smoke test only; not ParticleLocSeg and not evidence of microscopy performance.",
        },
    )
