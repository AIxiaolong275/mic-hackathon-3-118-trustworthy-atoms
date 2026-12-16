# -*- coding: utf-8 -*-
"""Evaluate the validation-selected detector config (and validation neighbours) once on
test (404 scenes, 4848 images) and experimental (10 images). Purely reports metrics.

Selection rule fixed before this run: maximise ladder-500 validation pooled F1; tie-break
fewer failed images; tie-break lower mean matched error.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
DATA500 = ROOT / "data" / "prepared" / "ladder-500"
DATAEXP = ROOT / "data" / "prepared" / "experimental"
OUT = ROOT / "experiments" / "final_candidate_test.json"

CONFIGS = {
    "chosen_s1.5_md2_th0.15": dict(sigma=1.5, min_distance=2, threshold=0.15),
    "s1.5_md3_th0.15": dict(sigma=1.5, min_distance=3, threshold=0.15),
    "s1.8_md2_th0.15": dict(sigma=1.8, min_distance=2, threshold=0.15),
    "s1.2_md3_th0.15": dict(sigma=1.2, min_distance=3, threshold=0.15),
    "s1.2_md3_th0.20(old)": dict(sigma=1.2, min_distance=3, threshold=0.20),
    "s1.5_md3_th0.20": dict(sigma=1.5, min_distance=3, threshold=0.20),
    "starter_raw": dict(sigma=0.0, min_distance=4, threshold=0.25),
    "starter_gauss1.0": dict(sigma=1.0, min_distance=4, threshold=0.25),
}


def work(args):
    split, names_kw = args
    from atoms_challenge.data import read_manifest, read_sample
    from atoms_challenge.metrics import localization_metrics, pooled
    from exp_detector import detect
    if split == "test":
        rows = read_manifest(DATA500, "test"); data = DATA500
    else:
        rows = read_manifest(DATAEXP, "test"); data = DATAEXP
    imgs = []
    for r in rows:
        im, xy = read_sample(data, r)
        imgs.append((r, im, xy))
    out = {}
    for name, kw in names_kw:
        ms = []
        for r, im, xy in imgs:
            d = detect(im, **kw)
            ms.append({"image_id": r["image_id"], "group_id": r["group_id"], "noise_level": r["noise_level"],
                       "image_confidence": d["image_confidence"], **localization_metrics(d["xy"], xy, 2.0)})
        p = pooled(ms)
        by = {}
        for m in ms:
            by.setdefault(m["noise_level"], []).append(m)
        out[name] = {"config": kw, "pooled": {k: float(p[k]) for k in
                     ("n_images", "tp", "fp", "fn", "precision", "recall", "f1", "mean_error_px")},
                     "fail_images": int(sum(m["f1"] < 0.8 for m in ms)),
                     "mean_median_error_px": float(np.median([m["mean_error_px"] for m in ms if m.get("mean_error_px") is not None])),
                     "median_error_px_pooled_median": float(np.median([m["median_error_px"] for m in ms if m.get("median_error_px") is not None])),
                     "by_noise": {k: {"n": len(v), "f1": float(pooled(v)["f1"]),
                                      "fail": int(sum(x["f1"] < 0.8 for x in v)),
                                      "fp": int(sum(x["fp"] for x in v)), "fn": int(sum(x["fn"] for x in v))}
                                  for k, v in sorted(by.items())},
                     "per_image": [{"image_id": m["image_id"], "group_id": m["group_id"],
                                    "noise_level": m["noise_level"], "f1": float(m["f1"]),
                                    "err": float(m["mean_error_px"]) if m.get("mean_error_px") is not None else None,
                                    "fp": int(m["fp"]), "fn": int(m["fn"])} for m in ms]}
    return split, out


def main():
    t0 = time.time()
    items = list(CONFIGS.items())
    half = (len(items) + 1) // 2
    jobs = [("test", items[:half]), ("test", items[half:]), ("experimental", items)]
    out = {"test": {}, "experimental": {}}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for split, part in ex.map(work, jobs):
            out[split].update(part)
    for split in ("test", "experimental"):
        print(f"\n===== {split}")
        for name, r in sorted(out[split].items(), key=lambda kv: -kv[1]["pooled"]["f1"]):
            p = r["pooled"]
            print(f"{name:26s} F1 {p['f1']:.4f} P {p['precision']:.4f} R {p['recall']:.4f} "
                  f"err {p['mean_error_px']:.4f} median_err {r['mean_median_error_px']:.4f} fail {r['fail_images']}")
    # keep per_image for test only for the chosen + old (file size)
    slim = {"test": {}, "experimental": {}}
    for split in slim:
        for name, r in out[split].items():
            keep = {k: v for k, v in r.items() if k != "per_image"}
            if split == "experimental" or name in ("chosen_s1.5_md2_th0.15", "s1.2_md3_th0.20(old)"):
                keep["per_image"] = r["per_image"]
            slim[split][name] = keep
    OUT.write_text(json.dumps(slim, indent=1), encoding="utf-8")
    print("\ndone", round(time.time() - t0), "s ->", OUT)


if __name__ == "__main__":
    main()
