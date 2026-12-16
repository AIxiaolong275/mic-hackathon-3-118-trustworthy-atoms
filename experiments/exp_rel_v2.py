# -*- coding: utf-8 -*-
"""1.18 rigor v2: cache per-image features + metrics for val/test/experimental, then
compare reliability feature encodings (scale-invariant contrast, log-SNR) with
scene-grouped out-of-fold validation and held-out test/experimental transfer.

Run:  python experiments/exp_rel_v2.py [--recompute]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "submission"))

CACHE = ROOT / "experiments" / "cache_rel_v2"
DATA500 = ROOT / "data" / "prepared" / "ladder-500"
DATAEXP = ROOT / "data" / "prepared" / "experimental"
DET = dict(sigma=1.2, min_distance=3, threshold=0.20)


def work_one(args):
    split, i, row = args
    import method
    from atoms_challenge.data import read_sample
    from atoms_challenge.metrics import localization_metrics
    data = DATAEXP if split == "experimental" else DATA500
    image, xy = read_sample(data, row)
    r = method.detect(image, **DET)
    m = localization_metrics(r["xy"], xy, 2.0)
    f = method.reliability_features(image)
    raw = image.astype(float)
    lo, hi = np.percentile(raw, [1, 99])
    extra = {"p1": float(lo), "p99": float(hi), "median": float(np.median(raw)),
             "std": float(np.std(raw)), "h": int(image.shape[0]), "w": int(image.shape[1])}
    return {"split": split, "idx": i, "image_id": row["image_id"], "group_id": row["group_id"],
            "noise_level": row["noise_level"], "f1": float(m["f1"]), "err": float(m["mean_error_px"]),
            "tp": int(m["tp"]), "fp": int(m["fp"]), "fn": int(m["fn"]),
            "features": f, "extra": extra}


def extract(workers=2):
    from concurrent.futures import ProcessPoolExecutor
    from atoms_challenge.data import read_manifest
    CACHE.mkdir(parents=True, exist_ok=True)
    for split, data, mf_split in (("validation", DATA500, "validation"), ("test", DATA500, "test"),
                                  ("experimental", DATAEXP, "test")):
        out = CACHE / f"{split}.json"
        if out.exists():
            print("cached", out); continue
        rows = read_manifest(data, mf_split)
        jobs = [(split, i, r) for i, r in enumerate(rows)]
        t0 = time.time(); res = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for k, r in enumerate(ex.map(work_one, jobs, chunksize=16), 1):
                res.append(r)
                if k % 500 == 0:
                    print(f"  {split} {k}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
        out.write_text(json.dumps(res), encoding="utf-8")
        print("wrote", out, len(res), round(time.time() - t0), "s", flush=True)


def load_split(split):
    rows = json.load(open(CACHE / f"{split}.json", encoding="utf-8"))
    return rows


def feature_matrix(rows, mode):
    import method
    F = method.FEATURES
    out = []
    for r in rows:
        f = r["features"]; e = r["extra"]
        if mode == "orig":
            v = [f[k] for k in F]
        elif mode == "log":
            v = []
            for k in F:
                if k == "contrast":
                    v.append(np.log1p(max(f[k], 0)))
                elif k in ("med_snr", "q10_snr", "noise"):
                    v.append(np.log1p(max(f[k], 0)))
                else:
                    v.append(f[k])
        elif mode == "rel":
            # scale-invariant contrast + log snr/noise/prominence ratios
            v = []
            for k in F:
                if k == "contrast":
                    v.append((e["p99"] - e["p1"]) / (e["p99"] + e["p1"] + 1e-12))
                elif k in ("med_snr", "q10_snr"):
                    v.append(np.log1p(min(max(f[k], 0), 1e6)))
                elif k == "noise":
                    v.append(np.log1p(max(f[k], 0)))
                else:
                    v.append(f[k])
        elif mode == "rel2":
            # rel + explicit ratios & drop raw peak/prom scale (all already in [0,1] after scaling)
            v = []
            for k in F:
                if k == "contrast":
                    v.append((e["p99"] - e["p1"]) / (e["p99"] + e["p1"] + 1e-12))
                elif k in ("med_snr", "q10_snr"):
                    v.append(np.log1p(min(max(f[k], 0), 1e6)))
                elif k == "noise":
                    v.append(np.log1p(max(f[k], 0)))
                else:
                    v.append(f[k])
            v.append(f["med_prom"] / (f["med_peak"] + 1e-6))
            v.append(f["q10_prom"] / (f["med_prom"] + 1e-6))
            v.append(f["med_curv"] / (f["med_peak"] + 1e-6))
            v.append(f["noise"] / (f["med_prom"] + 1e-6))
        else:
            raise ValueError(mode)
        out.append(v)
    return np.asarray(out, float)


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b)[0])


def gkf_indices(groups, n_splits=5):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups))


def evaluate(mode, depth=3, max_iter=200, lr=0.05, min_samples_leaf=20):
    import method
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr = load_split("validation"); te = load_split("test"); ex = load_split("experimental")
    Xtr = feature_matrix(tr, mode); ytr = np.array([r["f1"] for r in tr])
    Xte = feature_matrix(te, mode); yte = np.array([r["f1"] for r in te])
    Xex = feature_matrix(ex, mode); yex = np.array([r["f1"] for r in ex])
    groups = np.array([r["group_id"] for r in tr])

    def mk():
        return make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
            max_iter=max_iter, max_depth=depth, learning_rate=lr,
            min_samples_leaf=min_samples_leaf, random_state=0))

    m = mk(); m.fit(Xtr, ytr)
    res = {"mode": mode, "depth": depth, "n_feat": Xtr.shape[1],
           "val_insample": spearman(m.predict(Xtr), ytr),
           "test": spearman(np.clip(m.predict(Xte), 0, 1), yte),
           "experimental": spearman(np.clip(m.predict(Xex), 0, 1), yex)}
    # scene-grouped OOF on validation
    oof = np.full(len(ytr), np.nan)
    for a, b in gkf_indices(groups, 5):
        mm = mk(); mm.fit(Xtr[a], ytr[a]); oof[b] = np.clip(mm.predict(Xtr[b]), 0, 1)
    res["val_oof"] = spearman(oof, ytr)
    # scene-mean correlation on test
    import collections
    by = collections.defaultdict(list)
    for r, p in zip(te, np.clip(m.predict(Xte), 0, 1)):
        by[r["group_id"]].append((p, r["f1"]))
    res["test_scene_mean"] = spearman([np.mean([a for a, _ in v]) for v in by.values()],
                                      [np.mean([b for _, b in v]) for v in by.values()])
    res["exp_pred_range"] = [float(np.min(np.clip(m.predict(Xex), 0, 1))), float(np.max(np.clip(m.predict(Xex), 0, 1)))]
    return res, m


def main():
    t0 = time.time()
    if "--recompute" in sys.argv or not (CACHE / "experimental.json").exists():
        extract(workers=2)
    # distribution report
    for sp in ("validation", "test", "experimental"):
        rows = load_split(sp)
        print(sp, "n", len(rows), "F1 mean %.3f fail %d/%d" % (np.mean([r["f1"] for r in rows]),
                                                               sum(r["f1"] < 0.8 for r in rows), len(rows)))
        for k in ("noise", "contrast", "med_prom", "med_snr", "n_det", "weak_frac", "agree_raw"):
            v = np.array([r["features"][k] for r in rows], float)
            print(f"   {k:10s} min {np.nanmin(v):.3g} p50 {np.nanmedian(v):.3g} p95 {np.nanpercentile(v,95):.3g} max {np.nanmax(v):.3g}")
        e = rows[0]["extra"]; print("   extra:", e, "| p99+p1 examples:", [(r["extra"]["p1"], r["extra"]["p99"]) for r in rows[:2]])
    print("\n=== reliability models (trained on validation 1152; OOF = scene-grouped 5-fold) ===")
    out = []
    for mode in ("orig", "log", "rel", "rel2"):
        for depth in (2, 3):
            r, _ = evaluate(mode, depth=depth)
            out.append(r)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "exp_pred_range"},
                  "exp_range", [round(x, 3) for x in r["exp_pred_range"]])
    (ROOT / "experiments" / "rel_v2_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
