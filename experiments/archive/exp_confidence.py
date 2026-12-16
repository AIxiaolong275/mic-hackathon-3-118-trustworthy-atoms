"""Explore per-column and per-image confidence signals on the synthetic validation split.

Uses the tuned detector setting found on validation: sigma=1.5, min_distance=3, threshold=0.2.
No peeking at test or experimental data.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from atoms_challenge.data import read_manifest, read_sample  # noqa: E402
from atoms_challenge.metrics import match_coordinates, localization_metrics  # noqa: E402

DATA = ROOT / "data" / "prepared" / "ladder-30"


def detect_features(image, sigma=1.5, min_distance=3, threshold=0.2):
    image = np.asarray(image, float)
    h, w = image.shape
    lo, hi = np.percentile(image, [1, 99])
    scaled = (image - lo) / max(hi - lo, 1e-12)
    processed = gaussian_filter(scaled, sigma) if sigma else scaled.copy()
    size = 2 * min_distance + 1
    floor = minimum_filter(processed, size=size, mode="reflect")
    mask = ((processed == maximum_filter(processed, size=size, mode="reflect"))
            & (processed > threshold) & (processed - floor > 1e-8))
    from scipy.ndimage import label
    lab, count = label(mask)
    cands = []
    for k in range(1, count + 1):
        rr, cc = np.where(lab == k)
        j = int(np.argmax(processed[rr, cc]))
        cands.append((processed[rr[j], cc[j]], int(rr[j]), int(cc[j])))
    kept = []
    for _, r, c in sorted(cands, key=lambda x: (-x[0], x[1], x[2])):
        if all((r - r2) ** 2 + (c - c2) ** 2 >= min_distance ** 2 for r2, c2 in kept):
            kept.append((r, c))
    resid = scaled - gaussian_filter(scaled, 1)
    noise = np.median(np.abs(resid - np.median(resid))) / 0.6745
    # raw (unsmoothed) detector for cross-method agreement
    raw = detect_features_raw(scaled, min_distance=min_distance, threshold=0.25, noise=noise)
    out = []
    for r, c in kept:
        r0, r1 = max(0, r - 2), min(h, r + 3)
        c0, c1 = max(0, c - 2), min(w, c + 3)
        patch = processed[r0:r1, c0:c1]
        wts = np.maximum(patch - patch.min(), 0)
        tot = wts.sum()
        yy, xx = np.mgrid[r0:r1, c0:c1]
        x = float((wts * xx).sum() / tot) if tot else float(c)
        y = float((wts * yy).sum() / tot) if tot else float(r)
        prom = max(float(processed[r, c] - floor[r, c]), 0)
        base_conf = prom / (prom + 3 * noise + 1e-12)
        # local curvature: second difference along x and y
        if 0 < r < h - 1 and 0 < c < w - 1:
            curv = (4 * processed[r, c] - processed[r - 1, c] - processed[r + 1, c]
                    - processed[r, c - 1] - processed[r, c + 1])
        else:
            curv = 0.0
        # distance to nearest raw detection, and nearest other kept detection
        if len(raw["xy"]):
            d_raw = float(np.min(np.hypot(raw["xy"][:, 0] - x, raw["xy"][:, 1] - y)))
        else:
            d_raw = 9.9
        others = [(abs(r2 - r) + abs(c2 - c)) for r2, c2 in kept if (r2, c2) != (r, c)]
        nn = float(min(others)) if others else 9.0
        out.append({
            "x": x, "y": y,
            "base_conf": base_conf,
            "prom": prom,
            "peak": float(processed[r, c]),
            "snr": prom / (noise + 1e-12),
            "curv": float(curv),
            "d_raw": d_raw,
            "agree_raw": float(d_raw <= 1.5),
            "nn": nn,
            "border": float(min(r, c, h - 1 - r, w - 1 - c)),
        })
    return out, noise


def detect_features_raw(scaled, min_distance=3, threshold=0.25, noise=None):
    size = 2 * min_distance + 1
    floor = minimum_filter(scaled, size=size, mode="reflect")
    mask = ((scaled == maximum_filter(scaled, size=size, mode="reflect"))
            & (scaled > threshold) & (scaled - floor > 1e-8))
    from scipy.ndimage import label
    lab, count = label(mask)
    pts = []
    for k in range(1, count + 1):
        rr, cc = np.where(lab == k)
        j = int(np.argmax(scaled[rr, cc]))
        pts.append([float(cc[j]), float(rr[j])])
    return {"xy": np.asarray(pts, float).reshape(-1, 2)}


def auroc(scores, labels):
    """labels: 1=positive. Mann-Whitney AUC."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # rank-based
    order = scores.argsort()
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    # (ties rare here; do simple mean rank correction)
    from scipy.stats import rankdata
    ranks = rankdata(scores)
    return float((ranks[labels == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    rows = read_manifest(DATA, "validation")
    all_det = []
    img_stats = []
    for row in rows:
        image, gt = read_sample(DATA, row)
        dets, noise = detect_features(image)
        xy = np.array([[d["x"], d["y"]] for d in dets]) if dets else np.empty((0, 2))
        m = localization_metrics(xy, gt, 2.0)
        if len(dets):
            pairs, errors = match_coordinates(xy, gt, 2.0)
            tp_idx = set(pairs[:, 0].tolist()) if len(pairs) else set()
            err_map = {int(p): float(e) for p, e in zip(pairs[:, 0], errors)} if len(pairs) else {}
        else:
            tp_idx, err_map = set(), {}
        for i, d in enumerate(dets):
            d = dict(d); d["image_id"] = row["image_id"]; d["noise_level"] = row["noise_level"]
            d["tp"] = int(i in tp_idx); d["err"] = err_map.get(i, np.nan)
            all_det.append(d)
        confs = [d["base_conf"] for d in dets]
        snrs = [d["snr"] for d in dets]
        weak = float(np.mean([c < 0.5 for c in confs])) if confs else 1.0
        img_stats.append({
            "image_id": row["image_id"], "noise_level": row["noise_level"],
            "noise": float(noise), "f1": m["f1"], "err": m["mean_error_px"],
            "n_det": len(dets), "n_gt": len(gt),
            "med_conf": float(np.median(confs)) if confs else 0.0,
            "med_snr": float(np.median(snrs)) if snrs else 0.0,
            "weak_frac": weak,
            "agree_frac": float(np.mean([d["agree_raw"] for d in dets])) if dets else 0.0,
            "med_prom": float(np.median([d["prom"] for d in dets])) if dets else 0.0,
            "mean_nn": float(np.mean([d["nn"] for d in dets])) if dets else 0.0,
        })
    # ---- per-column ranking: TP vs FP
    tp = np.array([d["tp"] for d in all_det])
    print(f"total detections {len(all_det)}  TP {int(tp.sum())}  FP {int((1 - tp).sum())}")
    print("\n== per-column TP-vs-FP AUROC (validation, pooled)")
    for feat in ["base_conf", "prom", "peak", "snr", "curv", "agree_raw", "nn", "border"]:
        vals = np.array([d[feat] for d in all_det], float)
        sign = -1 if feat == "nn" else 1
        print(f"  {feat:10s} AUC={auroc(sign * vals, tp):.4f}")
    # combined simple score: agreement + snr
    comb = np.array([d["snr"] * (1.0 + d["agree_raw"]) for d in all_det])
    print(f"  snr*(1+agree_raw) AUC={auroc(comb, tp):.4f}")

    # ---- column-level error vs retained coverage
    print("\n== error vs retained coverage (columns ranked by score desc)")
    for feat, sign in [("base_conf", 1), ("snr", 1), ("comb", 1)]:
        vals = comb if feat == "comb" else np.array([d[feat] for d in all_det], float)
        order = np.argsort(-sign * vals)
        line = []
        for cov in (0.25, 0.5, 0.75, 1.0):
            n = int(np.ceil(len(order) * cov))
            keep = order[:n]
            ktp = tp[keep].sum()
            errs = [all_det[i]["err"] for i in keep if all_det[i]["tp"]]
            prec = ktp / n
            line.append(f"cov={cov:.2f}: prec={prec:.3f} err={np.mean(errs):.3f}")
        print(f"  {feat:10s} " + " | ".join(line))

    # ---- image-level confidence vs F1 (Spearman correlation)
    print("\n== image-level confidence vs per-image F1: Spearman rho (n=108)")
    for feat in ["med_conf", "med_snr", "weak_frac", "agree_frac", "med_prom", "mean_nn", "noise"]:
        vals = [s[feat] for s in img_stats]
        f1s = [s["f1"] for s in img_stats]
        rho, p = spearmanr(vals, f1s)
        print(f"  {feat:10s} rho={rho:+.3f} p={p:.2g}")

    # ---- selective curve by each image-level score
    print("\n== image-level selective failure rate (fail = F1<0.8)")
    for feat, sign in [("med_conf", 1), ("agree_frac", 1), ("weak_frac", -1), ("med_snr", 1), ("noise", -1)]:
        ordered = sorted(img_stats, key=lambda s: -sign * s[feat])
        line = []
        for cov in (0.25, 0.5, 0.75, 1.0):
            n = max(1, int(np.ceil(len(ordered) * cov)))
            acc = ordered[:n]
            fail = sum(s["f1"] < 0.8 for s in acc)
            line.append(f"cov={n/len(ordered):.2f}: fail={fail}/{n} ({fail/n:.3f})")
        print(f"  {feat:10s} " + " | ".join(line))

    out = {"per_column": all_det, "per_image": img_stats}
    (ROOT / "experiments" / "exp_confidence_results.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
