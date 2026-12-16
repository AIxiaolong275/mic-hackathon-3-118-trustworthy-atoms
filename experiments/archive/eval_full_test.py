"""Frozen evaluation on the full 500-scene ladder test split (400 scenes -> 4800 images).

Configs to compare (all fixed before touching this split):
  A starter-raw:      sigma=0.0, min_distance=4, threshold=0.25
  B starter-gaussian: sigma=1.0, min_distance=4, threshold=0.25
  C tuned-gaussian:   sigma=1.5, min_distance=3, threshold=0.20
  D tuned-gaussian s1.2: sigma=1.2, min_distance=3, threshold=0.20
Also evaluate a per-image reliability score built ONLY from image pixels (no GT):
  weak_frac, median prominence, estimated noise -> rank images for selective metrics.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from atoms_challenge.data import read_manifest, read_sample  # noqa: E402
from atoms_challenge.metrics import localization_metrics, pooled, selective_curve  # noqa: E402
from exp_detector import detect  # noqa: E402

DATA = ROOT / "data" / "prepared" / "ladder-500"
CONFIGS = [
    ("starter_raw", dict(sigma=0.0, min_distance=4, threshold=0.25, refine="centroid")),
    ("starter_gauss1.0", dict(sigma=1.0, min_distance=4, threshold=0.25, refine="centroid")),
    ("tuned_gauss1.2", dict(sigma=1.2, min_distance=3, threshold=0.20, refine="centroid")),
    ("tuned_gauss1.5", dict(sigma=1.5, min_distance=3, threshold=0.20, refine="centroid")),
]


def main():
    rows = read_manifest(DATA, "test")
    print("test rows", len(rows), "groups", len({r['group_id'] for r in rows}), flush=True)
    per = {name: [] for name, _ in CONFIGS}
    for i, row in enumerate(rows):
        image, xy = read_sample(DATA, row)
        for name, kw in CONFIGS:
            r = detect(image, **kw)
            m = {
                "image_id": row["image_id"], "group_id": row["group_id"],
                "noise_level": row["noise_level"], "image_confidence": r["image_confidence"],
                "n_det": int(len(r["xy"])), "n_gt": int(len(xy)),
                **localization_metrics(r["xy"], xy, 2.0),
            }
            per[name].append(m)
        if (i + 1) % 400 == 0:
            print(f"  {i+1}/{len(rows)}", flush=True)
    summary = {}
    for name, _ in CONFIGS:
        ms = per[name]
        p = pooled(ms)
        fail = sum(m["f1"] < 0.8 for m in ms)
        sel = selective_curve(ms)
        summary[name] = {"pooled": p, "fail_images": fail, "n_images": len(ms),
                         "selective": sel}
        print(f"{name:18s} F1={p['f1']:.4f} P={p['precision']:.4f} R={p['recall']:.4f} "
              f"err={p['mean_error_px']:.4f} fail={fail}/{len(ms)}")
        print("   selective:", " | ".join(
            f"cov={s['coverage']:.2f} fail={s['accepted_failure_rate']:.3f} F1={s['f1']:.4f}"
            for s in sel))
    # per-noise-level breakdown for tuned model
    print("\n== tuned_gauss1.5 by noise level")
    by = {}
    for m in per["tuned_gauss1.5"]:
        by.setdefault(m["noise_level"], []).append(m)
    for k in sorted(by):
        ms = by[k]; p = pooled(ms)
        print(f"  {k} n={len(ms)} F1={p['f1']:.4f} err={p['mean_error_px']:.4f} "
              f"fail={sum(m['f1']<0.8 for m in ms)}/{len(ms)}")
    # reliability ranking check on tuned model with image_confidence heuristic
    rho, _ = spearmanr([m["image_confidence"] for m in per["tuned_gauss1.5"]],
                       [m["f1"] for m in per["tuned_gauss1.5"]])
    print("spearman(image_confidence, f1) =", round(float(rho), 3))
    (ROOT / "experiments" / "full_test_summary.json").write_text(
        json.dumps({"summary": summary,
                    "per_image_tuned": per["tuned_gauss1.5"]}, indent=1, default=float))
    with (ROOT / "experiments" / "full_test_per_image.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per["tuned_gauss1.5"][0].keys()))
        w.writeheader(); w.writerows(per["tuned_gauss1.5"])


if __name__ == "__main__":
    main()
