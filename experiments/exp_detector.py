"""Exploration: detector variants on the synthetic validation split only.

Freeze rule: tune on validation scenes, never on the 10 experimental images.
Run:  PYTHONPATH=src python experiments/exp_detector.py
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, label, maximum_filter, minimum_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from atoms_challenge.data import read_manifest, read_sample  # noqa: E402
from atoms_challenge.metrics import localization_metrics, pooled  # noqa: E402

DATA = ROOT / "data" / "prepared" / "ladder-30"


def detect(image, sigma=0.0, min_distance=4, threshold=0.25, refine="centroid",
           refine_source="processed"):
    image = np.asarray(image, dtype=float)
    lo, hi = np.percentile(image, [1, 99])
    scaled = (image - lo) / max(hi - lo, 1e-12)
    processed = gaussian_filter(scaled, sigma) if sigma else scaled.copy()
    size = 2 * min_distance + 1
    floor = minimum_filter(processed, size=size, mode="reflect")
    mask = ((processed == maximum_filter(processed, size=size, mode="reflect"))
            & (processed > threshold) & (processed - floor > 1e-8))
    labels, count = label(mask)
    candidates = []
    for k in range(1, count + 1):
        rows, cols = np.where(labels == k)
        j = int(np.argmax(processed[rows, cols]))
        candidates.append((processed[rows[j], cols[j]], int(rows[j]), int(cols[j])))
    kept = []
    for _, row, col in sorted(candidates, key=lambda x: (-x[0], x[1], x[2])):
        if all((row - r) ** 2 + (col - c) ** 2 >= min_distance ** 2 for r, c in kept):
            kept.append((row, col))
    residual = scaled - gaussian_filter(scaled, 1)
    noise = np.median(np.abs(residual - np.median(residual))) / 0.6745
    src = processed if refine_source == "processed" else scaled
    points, confidences = [], []
    h, w = image.shape
    for row, col in kept:
        if refine == "centroid":
            r0, r1 = max(0, row - 2), min(h, row + 3)
            c0, c1 = max(0, col - 2), min(w, col + 3)
            patch = processed[r0:r1, c0:c1]
            weights = np.maximum(patch - patch.min(), 0)
            total = weights.sum()
            yy, xx = np.mgrid[r0:r1, c0:c1]
            xy = ([float((weights * xx).sum() / total), float((weights * yy).sum() / total)]
                  if total else [col, row])
        elif refine in ("quad", "logquad"):
            if 0 < row < h - 1 and 0 < col < w - 1:
                def peak_delta(vm, v0, vp):
                    if refine == "logquad":
                        eps = max(abs(v0) * 1e-6, 1e-12)
                        vm, v0, vp = np.log(max(vm, eps)), np.log(max(v0, eps)), np.log(max(vp, eps))
                    den = vm - 2 * v0 + vp
                    return float(np.clip(0.5 * (vm - vp) / den, -0.75, 0.75)) if abs(den) > 1e-12 else 0.0
                dx = peak_delta(src[row, col - 1], src[row, col], src[row, col + 1])
                dy = peak_delta(src[row - 1, col], src[row, col], src[row + 1, col])
            else:
                dx = dy = 0.0
            xy = [col + dx, row + dy]
        else:
            xy = [float(col), float(row)]
        points.append(xy)
        prominence = max(float(processed[row, col] - floor[row, col]), 0)
        confidences.append(prominence / (prominence + 3 * noise + 1e-12))
    return {"xy": np.asarray(points, float).reshape(-1, 2),
            "confidence": np.asarray(confidences, float),
            "image_confidence": float(np.median(confidences)) if confidences else 0.0}


def evaluate(rows, images, **kw):
    ms = []
    for row in rows:
        image, xy = images[row["image_id"]]
        r = detect(image, **kw)
        ms.append({"image_id": row["image_id"], "noise_level": row["noise_level"],
                   **localization_metrics(r["xy"], xy, 2.0)})
    p = pooled(ms)
    fail = sum(m["f1"] < 0.8 for m in ms)
    return p, fail


def main():
    rows = read_manifest(DATA, "validation")
    images = {r["image_id"]: read_sample(DATA, r) for r in rows}
    results = []

    def run(tag, **kw):
        p, fail = evaluate(rows, images, **kw)
        results.append({"tag": tag, **{k: p[k] for k in ("f1", "precision", "recall", "mean_error_px")},
                        "fail": fail, **kw})
        print(f"{tag:42s} F1={p['f1']:.4f} P={p['precision']:.4f} R={p['recall']:.4f} "
              f"err={p['mean_error_px']:.4f} fail={fail}/{len(rows)}")

    print("== refine comparison at diagnostic sigmas (min_distance=4, threshold=0.25)")
    for sigma in (0.0, 1.0, 1.5, 2.0):
        for refine in ("centroid", "quad", "logquad", "none"):
            for src in (("processed", "raw") if refine in ("quad", "logquad") else ("processed",)):
                run(f"sig={sigma} {refine}/{src}", sigma=sigma, refine=refine, refine_source=src)
    print("== parameter sweep (best refine tentatively centroid & quad)")
    for sigma, md, th in itertools.product((0.8, 1.0, 1.2, 1.5, 1.8, 2.2), (3, 4, 5, 6), (0.15, 0.2, 0.25, 0.3, 0.35)):
        run(f"s={sigma} md={md} th={th}", sigma=sigma, min_distance=md, threshold=th)
    out = ROOT / "experiments" / "exp_detector_results.json"
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
