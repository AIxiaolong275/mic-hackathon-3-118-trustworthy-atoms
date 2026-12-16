# -*- coding: utf-8 -*-
"""1.18 rigor v3: final reliability model with the validation-selected detector
(sigma=1.5, min_distance=2, threshold=0.15) and scale-invariant feature encoding.

Steps
  1. compute per-image F1 of the chosen detector on ladder-500 validation (needed as y)
  2. encode cached raw features -> rel encoding (relative contrast, log noise/snr)
  3. compare depth/min_samples_leaf by scene-grouped OOF on validation (selection)
  4. report held-out test + experimental transfer, selective curves, calibration
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
DATA500 = ROOT / "data" / "prepared" / "ladder-500"
CACHE = ROOT / "experiments" / "cache_rel_v2"
FINAL_DET = dict(sigma=1.5, min_distance=2, threshold=0.15)
RAW_FEATURES = ["noise", "contrast", "n_det", "med_prom", "q10_prom", "med_peak", "q10_peak",
                "med_curv", "q10_curv", "med_snr", "q10_snr", "weak_frac", "low_snr_frac",
                "agree_raw", "agree_scale", "med_nn", "frac_border", "med_conf_h", "q10_conf_h"]
ENC_FEATURES = ["log_noise", "contrast_rel", "n_det", "med_prom", "q10_prom", "med_peak", "q10_peak",
                "med_curv", "q10_curv", "log_med_snr", "log_q10_snr", "weak_frac", "low_snr_frac",
                "agree_raw", "agree_scale", "med_nn", "frac_border", "med_conf_h", "q10_conf_h"]


def enc(f, extra):
    return [
        float(np.log1p(max(f["noise"], 0.0))),
        float((extra["p99"] - extra["p1"]) / (extra["p99"] + extra["p1"] + 1e-12)),
        f["n_det"], f["med_prom"], f["q10_prom"], f["med_peak"], f["q10_peak"],
        f["med_curv"], f["q10_curv"],
        float(np.log1p(min(max(f["med_snr"], 0.0), 1e6))),
        float(np.log1p(min(max(f["q10_snr"], 0.0), 1e6))),
        f["weak_frac"], f["low_snr_frac"], f["agree_raw"], f["agree_scale"],
        f["med_nn"], f["frac_border"], f["med_conf_h"], f["q10_conf_h"],
    ]


def work_val(args):
    i, row = args
    from atoms_challenge.data import read_sample
    from atoms_challenge.metrics import localization_metrics
    from exp_detector import detect
    image, xy = read_sample(DATA500, row)
    d = detect(image, **FINAL_DET)
    m = localization_metrics(d["xy"], xy, 2.0)
    return i, float(m["f1"]), float(m["mean_error_px"]), int(m["fp"]), int(m["fn"])


def main():
    from atoms_challenge.data import read_manifest
    t0 = time.time()
    val = json.load(open(CACHE / "validation.json", encoding="utf-8"))
    test = json.load(open(CACHE / "test.json", encoding="utf-8"))
    exp = json.load(open(CACHE / "experimental.json", encoding="utf-8"))
    # recompute validation F1 for chosen detector (cache to disk)
    yv_path = ROOT / "experiments" / "val_f1_final_det.json"
    if yv_path.exists():
        yval = json.loads(yv_path.read_text(encoding="utf-8"))
    else:
        rows = read_manifest(DATA500, "validation")
        jobs = list(enumerate(rows))
        yval = [None] * len(rows)
        with ProcessPoolExecutor(max_workers=3) as ex:
            for i, f1, err, fp, fn in ex.map(work_val, jobs, chunksize=16):
                yval[i] = {"image_id": rows[i]["image_id"], "f1": f1, "err": err, "fp": fp, "fn": fn}
        yv_path.write_text(json.dumps(yval), encoding="utf-8")
    assert [r["image_id"] for r in yval] == [r["image_id"] for r in val]
    yv = np.array([r["f1"] for r in yval])
    # test/experimental F1 targets for the SAME chosen detector (from final_candidate_test.json)
    fct = json.load(open(ROOT / "experiments" / "final_candidate_test.json", encoding="utf-8"))
    chosen = fct["test"]["chosen_s1.5_md2_th0.15"]["per_image"]
    by_id = {r["image_id"]: r["f1"] for r in chosen}
    yte = np.array([by_id[r["image_id"]] for r in test])
    chosen_e = fct["experimental"]["chosen_s1.5_md2_th0.15"]["per_image"]
    by_e = {r["image_id"]: r["f1"] for r in chosen_e}
    yex = np.array([by_e[r["image_id"]] for r in exp])
    # keep old-target F1 for reference
    yte_old = np.array([r["f1"] for r in test]); yex_old = np.array([r["f1"] for r in exp])
    print("val chosen-det F1: mean %.4f fail %d/%d | test %.4f fail %d | exp %.4f fail %d" % (
        yv.mean(), (yv < 0.8).sum(), len(yv), yte.mean(), (yte < 0.8).sum(), yex.mean(), (yex < 0.8).sum()))

    # feature matrices (raw cache -> rel encoding)
    Xv = np.array([enc(r["features"], r["extra"]) for r in val], float)
    Xt = np.array([enc(r["features"], r["extra"]) for r in test], float)
    Xe = np.array([enc(r["features"], r["extra"]) for r in exp], float)
    # also old raw encoding for comparison
    Xv_raw = np.array([[r["features"][k] for k in RAW_FEATURES] for r in val], float)
    Xt_raw = np.array([[r["features"][k] for k in RAW_FEATURES] for r in test], float)
    Xe_raw = np.array([[r["features"][k] for k in RAW_FEATURES] for r in exp], float)
    groups = np.array([r["group_id"] for r in val])

    def sp(a, b):
        return float(spearmanr(a, b)[0])

    def select_curve(rows, scores, y, covs=(0.25, 0.5, 0.75, 1.0)):
        order = sorted(range(len(rows)), key=lambda i: (-scores[i], rows[i]["image_id"]))
        out = []
        for c in covs:
            n = max(1, int(np.ceil(len(order) * c)))
            acc = order[:n]
            fail = sum(y[i] < 0.8 for i in acc)
            out.append(dict(cov=round(n / len(order), 3), fail_rate=round(fail / n, 5),
                            yield_=round((n - fail) / len(order), 4),
                            mean_f1=round(float(np.mean(y[acc])), 4)))
        return out

    def calib(rows, scores, y, edges=(0, 0.8, 0.9, 0.95, 0.98, 0.99, 1.01)):
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            idx = [i for i, s in enumerate(scores) if a <= s < b]
            if idx:
                out.append(dict(lo=a, hi=b, n=len(idx), pred=round(float(np.mean(scores[idx])), 3),
                                true_f1=round(float(np.mean(y[idx])), 3),
                                fail=round(float(np.mean(y[idx] < 0.8)), 3)))
        return out

    results = []
    for name, (A, B, C) in {"rel": (Xv, Xt, Xe), "raw": (Xv_raw, Xt_raw, Xe_raw)}.items():
        for depth in (2, 3):
            for msl in (20, 40):
                def mk():
                    return make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
                        max_iter=200, max_depth=depth, learning_rate=0.05,
                        min_samples_leaf=msl, random_state=0))
                oofs = {}
                for nsp in (5, 10):
                    oof = np.full(len(yv), np.nan)
                    for a, b in GroupKFold(n_splits=nsp).split(A, groups=groups):
                        oof[b] = np.clip(mk().fit(A[a], yv[a]).predict(A[b]), 0, 1)
                    oofs[nsp] = oof
                m = mk().fit(A, yv)
                pte = np.clip(m.predict(B), 0, 1); pex = np.clip(m.predict(C), 0, 1)
                rec = dict(enc=name, depth=depth, msl=msl,
                           val_oof5=sp(oofs[5], yv), val_oof10=sp(oofs[10], yv),
                           val_in=sp(np.clip(m.predict(A), 0, 1), yv),
                           test=sp(pte, yte), exp=sp(pex, yex))
                results.append(rec)
                print(rec, flush=True)
    # choose by mean of oof5/oof10 (principled, validation only)
    results.sort(key=lambda r: -(r["val_oof5"] + r["val_oof10"]))
    print("\nranked by validation OOF:")
    for r in results[:6]:
        print(r)
    (ROOT / "experiments" / "rel_v3_final_results.json").write_text(
        json.dumps({"detector": FINAL_DET, "results": results}, indent=1), encoding="utf-8")

    # detailed report for the rel d2 msl20 candidate (used in method.py) and best-OOF
    for choice in [("rel", 2, 20), (results[0]["enc"], results[0]["depth"], results[0]["msl"])]:
        encname, depth, msl = choice
        A, B, C = {"rel": (Xv, Xt, Xe), "raw": (Xv_raw, Xt_raw, Xe_raw)}[encname]
        m = make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
            max_iter=200, max_depth=depth, learning_rate=0.05, min_samples_leaf=msl, random_state=0)).fit(A, yv)
        pte = np.clip(m.predict(B), 0, 1); pex = np.clip(m.predict(C), 0, 1)
        print(f"\n== {choice}: test sp {sp(pte, yte):.4f} exp sp {sp(pex, yex):.4f}")
        print("   test selective:", select_curve(test, pte, yte))
        print("   test calib:", calib(test, pte, yte))
        print("   exp range:", [round(float(x), 3) for x in (pex.min(), pex.max())])
        print("   exp per-image (reliability, F1):", [(r["image_id"][-7:], round(float(p), 3), round(float(y), 3))
                                                       for r, p, y in sorted(zip(exp, pex, yex), key=lambda z: -z[1])])
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
