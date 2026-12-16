"""Run paired raw/denoised baselines or evaluate a participant predictions CSV."""

import csv
import json
from pathlib import Path

import numpy as np

from .baseline import predict
from .data import read_manifest, read_sample, validate_xy
from .metrics import localization_metrics, pooled, selective_curve


def write_csv(path, rows):
    with Path(path).open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=list(rows[0])
            if rows
            else ["image_id", "x", "y", "confidence", "image_confidence"],
        )
        writer.writeheader()
        writer.writerows(rows)


def report(rows, out, metadata):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    methods = sorted({r["method"] for r in rows})
    summary = {"metadata": metadata, "methods": {}}
    curves = []
    for method in methods:
        selected = [r for r in rows if r["method"] == method]
        summary["methods"][method] = {
            "all_images": pooled(selected),
            "selective": selective_curve(selected),
        }
        curves.extend({"method": method, **r} for r in selective_curve(selected))
    write_csv(out / "per_image.csv", rows)
    write_csv(out / "selective.csv", curves)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def run_baselines(
    dataset,
    out="outputs/baseline",
    split="test",
    tolerance=2.0,
    sigma=1.0,
    min_distance=4,
    threshold=0.25,
):
    rows = read_manifest(dataset, split)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metrics, predictions, examples = [], [], {}
    for row in rows:
        image, xy = read_sample(dataset, row)
        for method, smoothing in [("raw", 0.0), ("gaussian", sigma)]:
            result = predict(image, smoothing, min_distance, threshold)
            pixel = float(row["pixel_size_nm"]) if row["pixel_size_nm"] else None
            metrics.append(
                {
                    "image_id": row["image_id"],
                    "group_id": row["group_id"],
                    "noise_level": row["noise_level"],
                    "domain": row["domain"],
                    "method": method,
                    "image_confidence": result["image_confidence"],
                    **localization_metrics(result["xy"], xy, tolerance, pixel),
                }
            )
            prediction_rows = [
                {
                    "image_id": row["image_id"],
                    "method": method,
                    "x": float(p[0]),
                    "y": float(p[1]),
                    "confidence": float(c),
                    "image_confidence": result["image_confidence"],
                }
                for p, c in zip(result["xy"], result["confidence"])
            ]
            predictions.extend(
                prediction_rows
                or [
                    {
                        "image_id": row["image_id"],
                        "method": method,
                        "x": "",
                        "y": "",
                        "confidence": "",
                        "image_confidence": result["image_confidence"],
                    }
                ]
            )
            if len(examples) < 2:
                examples[method] = (image, xy, result)
    metadata = json.loads((Path(dataset) / "metadata.json").read_text())
    summary = report(
        metrics,
        out,
        {
            "dataset": metadata,
            "split": split,
            "matching_tolerance_px": tolerance,
            "gaussian_sigma_px": sigma,
            "min_distance_px": min_distance,
            "threshold": threshold,
            "confidence": "Uncalibrated local-prominence heuristic; not a probability",
        },
    )
    write_csv(out / "predictions.csv", predictions)
    plot_results(examples, summary, out / "baseline.png")
    return summary


def plot_results(examples, summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, method in zip(axes[:2], ["raw", "gaussian"]):
        _, truth, result = examples[method]
        ax.imshow(result["processed"], cmap="gray")
        ax.scatter(
            truth[:, 0],
            truth[:, 1],
            s=55,
            facecolors="none",
            edgecolors="lime",
            linewidths=0.8,
            label="reference",
        )
        pts = result["xy"]
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=8, c="magenta", label="predicted")
        ax.set_title(method)
        ax.set_axis_off()
    axes[0].legend(loc="lower left", fontsize=7)
    for method, results in summary["methods"].items():
        c = results["selective"]
        axes[2].plot(
            [r["coverage"] for r in c],
            [r["accepted_failure_rate"] for r in c],
            "o-",
            label=method,
        )
    axes[2].set(
        xlabel="Accepted image coverage",
        ylabel="Fraction with F1 < 0.8",
        ylim=(-0.03, 1.03),
        xlim=(0, 1.03),
        title="Heuristic reliability ranking",
    )
    axes[2].legend()
    fig.suptitle(summary["metadata"]["dataset"]["dataset"])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(dataset, prediction_csv, out, split="test", tolerance=2.0, method=None):
    rows = read_manifest(dataset, split)
    expected = {r["image_id"] for r in rows}
    with Path(prediction_csv).open(newline="") as fh:
        predictions = list(csv.DictReader(fh))
    if method is not None:
        predictions = [p for p in predictions if p.get("method") == method]
    elif len({p.get("method", "participant") for p in predictions}) > 1:
        raise ValueError(
            "Predictions contain multiple methods; select one with --method"
        )
    unknown = {p["image_id"] for p in predictions} - expected
    if unknown:
        raise ValueError(
            f"Predictions contain IDs outside the selected evaluation set: {sorted(unknown)[:3]}"
        )
    grouped = {key: [] for key in expected}
    for prediction in predictions:
        grouped[prediction["image_id"]].append(prediction)
    results = []
    for row in rows:
        image, truth = read_sample(dataset, row)
        pred = grouped[row["image_id"]]
        if not pred:
            raise ValueError(
                f"Missing image {row['image_id']}; represent empty detections with a blank-coordinate row"
            )
        scores = {float(p["image_confidence"]) for p in pred}
        if len(scores) != 1 or not np.isfinite(list(scores)).all():
            raise ValueError("Each image needs one consistent, finite image_confidence")
        blanks = [p for p in pred if p["x"] == "" or p["y"] == ""]
        if blanks and (len(pred) != 1 or blanks[0]["x"] != "" or blanks[0]["y"] != ""):
            raise ValueError(
                "Empty detections require exactly one row with both x and y blank"
            )
        xy = validate_xy(
            [[float(p["x"]), float(p["y"])] for p in pred if p["x"] != ""], image.shape
        )
        pixel = float(row["pixel_size_nm"]) if row["pixel_size_nm"] else None
        results.append(
            {
                "image_id": row["image_id"],
                "group_id": row["group_id"],
                "noise_level": row["noise_level"],
                "domain": row["domain"],
                "method": method or "participant",
                "image_confidence": next(iter(scores)),
                **localization_metrics(xy, truth, tolerance, pixel),
            }
        )
    return report(
        results,
        out,
        {
            "dataset": json.loads((Path(dataset) / "metadata.json").read_text()),
            "split": split,
            "matching_tolerance_px": tolerance,
            "prediction_file": Path(prediction_csv).name,
        },
    )
