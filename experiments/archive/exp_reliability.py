"""Train an image-level reliability score on validation scenes; evaluate on test scenes.

Model inputs are pixel-only features (no ground truth at inference).
Train: ladder-500 validation split (grouped scenes). Evaluate: ladder-500 test split.
Also reports the starter's image_confidence heuristic for comparison.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, rankdata
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter, label
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from atoms_challenge.data import read_manifest, read_sample  # noqa: E402
from atoms_challenge.metrics import localization_metrics  # noqa: E402
from exp_detector import detect  # noqa: E402
from exp_confidence import detect_features  # noqa: E402

DATA = ROOT / "data" / "prepared" / "ladder-500"
FEATURES = ["noise", "contrast", "n_det", "med_prom", "q10_prom", "med_peak", "q10_peak",
            "med_curv", "q10_curv", "med_snr", "q10_snr", "weak_frac", "low_snr_frac",
            "agree_raw", "agree_scale", "med_nn", "frac_border", "med_conf_h", "q10_conf_h"]


def features_for(image):
    dets, noise = detect_features(image, sigma=1.5, min_distance=3, threshold=0.2)
    r12 = detect(image, sigma=1.2, min_distance=3, threshold=0.20)
    xy12 = r12["xy"]
    xy15 = np.array([[d["x"], d["y"]] for d in dets]) if dets else np.empty((0, 2))
    lo, hi = np.percentile(image, [1, 99])
    contrast = float(hi - lo)
    if len(dets) == 0:
        return {k: 0.0 for k in FEATURES}
    def q(arr, p): return float(np.percentile(arr, p))
    prom = np.array([d["prom"] for d in dets]); peak = np.array([d["peak"] for d in dets])
    curv = np.array([d["curv"] for d in dets]); snr = np.array([d["snr"] for d in dets])
    conf = np.array([d["base_conf"] for d in dets]); nn = np.array([d["nn"] for d in dets])
    border = np.array([d["border"] for d in dets])
    # agreement with the finer scale (sigma=1.2): fraction of detections with a match within 1.0 px
    if len(xy12):
        dmin = np.min(np.hypot(xy12[None, :, 0] - xy15[:, None, 0],
                               xy12[None, :, 1] - xy15[:, None, 1]), axis=1)
        agree_scale = float(np.mean(dmin <= 1.0))
        frac_matched12 = float(np.mean(np.min(np.hypot(xy15[None, :, 0] - xy12[:, None, 0],
                                                       xy15[None, :, 1] - xy12[:, None, 1]), axis=1) <= 1.0))
    else:
        agree_scale = 0.0; frac_matched12 = 0.0
    return {
        "noise": float(noise), "contrast": contrast, "n_det": float(len(dets)),
        "med_prom": q(prom, 50), "q10_prom": q(prom, 10),
        "med_peak": q(peak, 50), "q10_peak": q(peak, 10),
        "med_curv": q(curv, 50), "q10_curv": q(curv, 10),
        "med_snr": q(snr, 50), "q10_snr": q(snr, 10),
        "weak_frac": float(np.mean(conf < 0.5)), "low_snr_frac": float(np.mean(prom < 3 * noise)),
        "agree_raw": float(np.mean([d["agree_raw"] for d in dets])),
        "agree_scale": agree_scale, "med_nn": q(nn, 50),
        "frac_border": float(np.mean(border <= 3)),
        "med_conf_h": q(conf, 50), "q10_conf_h": q(conf, 10),
    }


def selective(rows, score_key, sign=1, covs=(0.25, 0.5, 0.75, 1.0)):
    order = sorted(rows, key=lambda r: -sign * r[score_key])
    out = []
    for c in covs:
        n = max(1, int(np.ceil(len(order) * c)))
        acc = order[:n]
        fail = sum(r["f1"] < 0.8 for r in acc)
        out.append((n / len(rows), fail / n, (n - fail) / len(rows),
                    float(np.mean([r["f1"] for r in acc]))))
    return out


def collect(split):
    rows = read_manifest(DATA, split)
    out = []
    for i, row in enumerate(rows):
        image, gt = read_sample(DATA, row)
        feats = features_for(image)
        r = detect(image, sigma=1.2, min_distance=3, threshold=0.20)
        m = localization_metrics(r["xy"], gt, 2.0)
        out.append({"image_id": row["image_id"], "group_id": row["group_id"],
                    "noise_level": row["noise_level"], "f1": m["f1"],
                    "err": m["mean_error_px"], "tuned_ci": r["image_confidence"],
                    "starter_ci": detect(image, sigma=1.0, min_distance=4, threshold=0.25)["image_confidence"],
                    **feats})
        if (i + 1) % 400 == 0:
            print(f"  {split} {i+1}/{len(rows)}", flush=True)
    return out


def main():
    val = collect("validation")
    test = collect("test")
    print("validation", len(val), "test", len(test), flush=True)
    Xtr = np.array([[r[f] for f in FEATURES] for r in val])
    ytr_fail = np.array([r["f1"] < 0.8 for r in val], int)
    ytr_f1 = np.array([r["f1"] for r in val])
    Xte = np.array([[r[f] for f in FEATURES] for r in test])
    yte_f1 = np.array([r["f1"] for r in test])

    # clipped features relative to scale
    model_reg = make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
        max_iter=200, max_depth=3, learning_rate=0.05, random_state=0))
    model_reg.fit(Xtr, ytr_f1)
    pred_te = model_reg.predict(Xte)
    for r, p in zip(test, pred_te):
        r["reliability"] = float(np.clip(p, 0, 1))

    # evaluate on test using predicted f1 as confidence
    rho_all, _ = spearmanr(pred_te, yte_f1)
    rho_base, _ = spearmanr([r["tuned_ci"] for r in test], yte_f1)
    rho_starter, _ = spearmanr([r["starter_ci"] for r in test], yte_f1)
    print(f"\nSpearman(score, per-image F1) on TEST:")
    print(f"  learned reliability : {rho_all:+.3f}")
    print(f"  tuned-detector heuristic : {rho_base:+.3f}")
    print(f"  starter-heuristic   : {rho_starter:+.3f}")
    print("\nTest selective failure rate (fail = F1<0.8):")
    for name, key in [("learned reliability", "reliability"), ("tuned heuristic", "tuned_ci"),
                      ("starter heuristic", "starter_ci")]:
        s = selective(test, key)
        print(f"  {name:20s} " + " | ".join(
            f"cov={c:.2f} fail={f:.3f} yield={y:.3f} F1={m:.4f}" for c, f, y, m in s))
    print("\nFailure rate by noise level (test):")
    for nl in sorted({r["noise_level"] for r in test}):
        rr = [r for r in test if r["noise_level"] == nl]
        print(f"  {nl}: fail={sum(r['f1']<0.8 for r in rr)}/{len(rr)} "
              f"mean_rel={np.mean([r['reliability'] for r in rr]):.3f} "
              f"mean_f1={np.mean([r['f1'] for r in rr]):.4f}")
    # calibration of predicted F1: bin
    print("\nReliability calibration on test (predicted F1 bins):")
    edges = [0, 0.8, 0.9, 0.95, 0.98, 0.99, 1.01]
    for a, b in zip(edges[:-1], edges[1:]):
        rr = [r for r in test if a <= r["reliability"] < b]
        if rr:
            print(f"  [{a:.2f},{b:.2f}) n={len(rr):4d} mean_pred={np.mean([r['reliability'] for r in rr]):.3f} "
                  f"mean_trueF1={np.mean([r['f1'] for r in rr]):.4f} fail_rate={np.mean([r['f1']<0.8 for r in rr]):.3f}")
    (ROOT / "experiments" / "reliability_test.json").write_text(json.dumps(
        {"spearman": {"learned": rho_all, "tuned_heuristic": rho_base, "starter_heuristic": rho_starter},
         "test": test, "val_n": len(val)}, indent=1, default=float))


if __name__ == "__main__":
    main()
