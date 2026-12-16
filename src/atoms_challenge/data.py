"""Portable per-image NPZ files and an explicit grouping manifest."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

FIELDS = [
    "image_id",
    "file",
    "group_id",
    "split",
    "domain",
    "noise_level",
    "pixel_size_nm",
    "source",
]


def validate_xy(xy, image_shape):
    xy = np.asarray(xy, dtype=np.float64)
    if xy.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Coordinates must be finite (N, 2) x=column, y=row")
    h, w = image_shape
    if np.any(xy < 0) or np.any(xy[:, 0] >= w) or np.any(xy[:, 1] >= h):
        raise ValueError("Coordinates fall outside image bounds; check axes and units")
    return xy


def to_xy(points, image_shape, convention):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if convention == "row-col":
        points = points[:, ::-1]
    elif convention == "fraction-xy":
        points = points * np.array([image_shape[1], image_shape[0]])
    elif convention != "xy":
        raise ValueError(f"Unknown coordinate convention: {convention}")
    return validate_xy(points, image_shape)


def split_for_group(group_id):
    # Deterministic base-scene grouping: every noise variant follows its scene.
    return (
        "validation"
        if int(hashlib.sha256(group_id.encode()).hexdigest()[:8], 16) % 5 == 0
        else "test"
    )


def save_dataset(samples, out, metadata):
    out = Path(out)
    if (out / "manifest.csv").exists():
        raise FileExistsError(
            f"Dataset already prepared: {out}; choose a new output directory"
        )
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    for sample in samples:
        image = np.asarray(sample.pop("image"), dtype=np.float32)
        if image.ndim != 2 or not np.isfinite(image).all():
            raise ValueError("Images must be finite and two-dimensional")
        xy = validate_xy(sample.pop("xy"), image.shape)
        image_id = sample["image_id"]
        if image_id in seen or not image_id.replace("-", "").replace("_", "").isalnum():
            raise ValueError(
                "Image IDs must be unique alphanumeric / hyphen / underscore names"
            )
        seen.add(image_id)
        path = Path("images") / (image_id + ".npz")
        np.savez_compressed(out / path, image=image, xy=xy)
        rows.append({**sample, "file": path.as_posix()})
    if not rows:
        raise ValueError("No images were selected")
    with (out / "manifest.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (out / "metadata.json").write_text(
        json.dumps({**metadata, "n_images": len(rows)}, indent=2) + "\n"
    )
    return out


def read_manifest(directory, split=None):
    directory = Path(directory)
    with (directory / "manifest.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    groups = {}
    for row in rows:
        if row["group_id"] in groups and groups[row["group_id"]] != row["split"]:
            raise ValueError("Group leakage: a base scene occurs in multiple splits")
        groups[row["group_id"]] = row["split"]
        candidate = (directory / row["file"]).resolve()
        if not candidate.is_relative_to(directory.resolve()):
            raise ValueError("Manifest file escapes dataset directory")
    rows = [r for r in rows if split is None or r["split"] == split]
    if not rows:
        raise ValueError(f"No rows for split {split!r}")
    return rows


def read_sample(directory, row):
    with np.load(Path(directory) / row["file"], allow_pickle=False) as d:
        return np.asarray(d["image"], dtype=float), np.asarray(d["xy"], dtype=float)
