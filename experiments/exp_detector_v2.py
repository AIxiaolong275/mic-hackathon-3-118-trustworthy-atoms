# -*- coding: utf-8 -*-
"""1.18 rigor v2: validation-only detector sweep on ladder-500 validation (96 scenes, 1152 imgs).

Includes the missing tuned_raw control (sigma=0, md=3, th=0.20) to separate pure smoothing
from detector-parameter changes, and a small grid around the current setting.
Selection rule (fixed before looking at test): maximise pooled validation F1; tie-break
fewer failed images (F1<0.8), then lower matched-position error.
Test/experimental are NOT touched here.

Run:  python experiments/exp_detector_v2.py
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
DATA = ROOT / "data" / "prepared" / "ladder-500"
OUT = ROOT / "experiments" / "exp_detector_v2_validation.json"

CONTROLS = [
    ("starter_raw", dict(sigma=0.0, min_distance=4, threshold=0.25)),
    ("starter_gauss1.0", dict(sigma=1.0, min_distance=4, threshold=0.25)),
    ("tuned_raw", dict(sigma=0.0, min_distance=3, threshold=0.20)),
    ("tuned_gauss1.2", dict(sigma=1.2, min_distance=3, threshold=0.20)),
    ("tuned_gauss1.5", dict(sigma=1.5, min_distance=3, threshold=0.20)),
]


def _grid():
    cfgs = {}
    for n, kw in CONTROLS:
        cfgs[n] = kw
    for s in (1.0, 1.2, 1.5, 1.8):
        for md in (2, 3):
            for th in (0.15, 0.20, 0.25):
                cfgs[f"s={s} md={md} th={th}"] = dict(sigma=s, min_distance=md, threshold=th)
    return cfgs


def work_chunk(names_kw):
    from atoms_challenge.data import read_manifest, read_sample
    from atoms_challenge.metrics import localization_metrics, pooled
    from exp_detector import detect
    rows = read_manifest(DATA, "validation")
    imgs = []
    for r in rows:
        im, xy = read_sample(DATA, r)
        imgs.append((r, im, xy))
    res = []
    for name, kw in names_kw:
        ms = []
        for r, im, xy in imgs:
            d = detect(im, **kw)
            ms.append({"image_id": r["image_id"], "group_id": r["group_id"], "noise_level": r["noise_level"],
                       **localization_metrics(d["xy"], xy, 2.0),
                       "image_confidence": d["image_confidence"]})
        p = pooled(ms)
        fails = int(sum(m["f1"] < 0.8 for m in ms))
        errs = [m["mean_error_px"] for m in ms if m.get("mean_error_px") is not None and np.isfinite(m["mean_error_px"])]
        by_noise = {}
        for m in ms:
            by_noise.setdefault(m["noise_level"], []).append(m)
        noise_stats = {k: {"n": len(v), "f1": float(pooled(v)["f1"]),
                           "fail": int(sum(x["f1"] < 0.8 for x in v))} for k, v in sorted(by_noise.items())}
        res.append({"name": name, "config": kw, "pooled": {k: float(p[k]) for k in
                    ("n_images", "tp", "fp", "fn", "precision", "recall", "f1", "mean_error_px")},
                    "mean_median_error_px": float(np.median(errs)) if errs else None,
                    "fail_images": fails, "n_images": len(ms), "by_noise": noise_stats})
    return res


def main():
    t0 = time.time()
    cfgs = _grid()
    items = list(cfgs.items())
    chunks = [items[i::2] for i in range(2)]
    out = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for part in ex.map(work_chunk, chunks):
            out.extend(part)
    out.sort(key=lambda r: (-r["pooled"]["f1"], r["fail_images"], r["pooled"]["mean_error_px"]))
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{'config':28s} {'F1':>7s} {'prec':>7s} {'rec':>7s} {'err_px':>7s} {'med_err':>7s} {'fail':>5s}")
    for r in out:
        p = r["pooled"]
        print(f"{r['name']:28s} {p['f1']:7.4f} {p['precision']:7.4f} {p['recall']:7.4f} "
              f"{p['mean_error_px']:7.4f} {r['mean_median_error_px']:7.4f} {r['fail_images']:5d}")
    print("done", round(time.time() - t0), "s ->", OUT)


if __name__ == "__main__":
    main()
