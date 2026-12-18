"""Frozen submission method for challenge 1.18 "Can we trust the atoms?".

Two components, both full-image inference only (no ground truth at inference):
  1. detect(): local-maxima atomic-column detector with Gaussian enhancement.
     Settings sigma=1.5, min_distance=2, threshold=0.15 are selected on the
     ladder-500 validation split (96 scenes, 1152 images) by the rule fixed before
     looking at test: maximise pooled validation F1, tie-break fewer failed images
     (F1<0.8), then lower matched error (see experiments/exp_detector_v2.py).
     NOTE: an earlier configuration (sigma=1.2, min_distance=3, threshold=0.20) had
     been compared on the test split during exploration; the final method replaces
     it with the validation-selected configuration and reports the earlier test
     number in the write-up for transparency.
  2. reliability_features() + fit_reliability_model(): per-image reliability score
     learned on the validation split from 19 pixel-only features (no ground truth),
     with scale-invariant relative contrast and log-scaled noise/SNR so that the
     features do not depend on the raw intensity units of the image. The regressor
     (ExtraTreesRegressor, selected by scene-grouped out-of-fold Spearman on
     validation) predicts per-image F1 in [0, 1] and ranks images for selective
     evaluation. Features come from a fixed diagnostic detector (sigma=1.5,
     min_distance=3, threshold=0.20; agree_scale compares with sigma=1.2,
     min_distance=3, threshold=0.20), independent of the main detector settings.

Adapted from the challenge starter baseline (DL4EM/michack3-trustworthy-atoms,
MIT License): the local-maxima + centroid detector family is a refinement of the
starter's baseline.py, and the feature extraction reuses its local-maxima helpers.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, label, maximum_filter, minimum_filter
from sklearn.ensemble import ExtraTreesRegressor

# Selected on ladder-500 validation only (exp_detector_v2.py); never tuned on the 10 experimental images.
DETECTOR_DEFAULT = dict(sigma=1.5, min_distance=2, threshold=0.15, refine="centroid")
# Fixed diagnostic detector used only to compute reliability features.
FEATURE_DETECTOR = dict(sigma=1.5, min_distance=3, threshold=0.20)
AGREE_DETECTOR = dict(sigma=1.2, min_distance=3, threshold=0.20)

FEATURES = ["log_noise", "contrast_rel", "n_det", "med_prom", "q10_prom", "med_peak", "q10_peak",
            "med_curv", "q10_curv", "log_med_snr", "log_q10_snr", "weak_frac", "low_snr_frac",
            "agree_raw", "agree_scale", "med_nn", "frac_border", "med_conf_h", "q10_conf_h"]
SNR_CAP = 1e6


def detect(image, sigma=1.5, min_distance=2, threshold=0.15, refine="centroid"):
    """Local-maxima detector (same family as the starter) with frozen settings.

    Returns dict(xy [N,2] (x=col, y=row), confidence [N], image_confidence float,
    processed 2D array).
    """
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
        else:
            xy = [float(col), float(row)]
        points.append(xy)
        prominence = max(float(processed[row, col] - floor[row, col]), 0)
        confidences.append(prominence / (prominence + 3 * noise + 1e-12))
    return {"xy": np.asarray(points, float).reshape(-1, 2),
            "confidence": np.asarray(confidences, float),
            "image_confidence": float(np.median(confidences)) if confidences else 0.0,
            "processed": processed}


def _raw_points(scaled, min_distance, threshold):
    size = 2 * min_distance + 1
    floor = minimum_filter(scaled, size=size, mode="reflect")
    mask = ((scaled == maximum_filter(scaled, size=size, mode="reflect"))
            & (scaled > threshold) & (scaled - floor > 1e-8))
    lab, count = label(mask)
    pts = []
    for k in range(1, count + 1):
        rr, cc = np.where(lab == k)
        j = int(np.argmax(scaled[rr, cc]))
        pts.append([float(cc[j]), float(rr[j])])
    return np.asarray(pts, float).reshape(-1, 2)


def detect_features(image, sigma=1.5, min_distance=3, threshold=0.2):
    """Detections with per-column signals used by the reliability model."""
    image = np.asarray(image, float)
    h, w = image.shape
    lo, hi = np.percentile(image, [1, 99])
    scaled = (image - lo) / max(hi - lo, 1e-12)
    processed = gaussian_filter(scaled, sigma) if sigma else scaled.copy()
    size = 2 * min_distance + 1
    floor = minimum_filter(processed, size=size, mode="reflect")
    mask = ((processed == maximum_filter(processed, size=size, mode="reflect"))
            & (processed > threshold) & (processed - floor > 1e-8))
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
    raw_xy = _raw_points(scaled, min_distance, 0.25)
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
        if 0 < r < h - 1 and 0 < c < w - 1:
            curv = (4 * processed[r, c] - processed[r - 1, c] - processed[r + 1, c]
                    - processed[r, c - 1] - processed[r, c + 1])
        else:
            curv = 0.0
        d_raw = (float(np.min(np.hypot(raw_xy[:, 0] - x, raw_xy[:, 1] - y)))
                 if len(raw_xy) else 9.9)
        others = [(abs(r2 - r) + abs(c2 - c)) for r2, c2 in kept if (r2, c2) != (r, c)]
        nn = float(min(others)) if others else 9.0
        out.append({"x": x, "y": y, "base_conf": base_conf, "prom": prom,
                    "peak": float(processed[r, c]), "snr": prom / (noise + 1e-12),
                    "curv": float(curv), "d_raw": d_raw,
                    "agree_raw": float(d_raw <= 1.5), "nn": nn,
                    "border": float(min(r, c, h - 1 - r, w - 1 - c))})
    return out, noise


def reliability_features(image):
    """19 pixel-only features of one image (dict, order = FEATURES).

    Scale-invariant encoding: contrast is relative ((p99-p1)/(p99+p1)); noise and
    SNR are log1p-transformed (SNR clipped at SNR_CAP) because raw intensity units
    and near-zero noise can span many orders of magnitude across domains.
    """
    dets, noise = detect_features(image, **FEATURE_DETECTOR)
    r12 = detect(image, **AGREE_DETECTOR)
    xy12 = r12["xy"]
    xy15 = np.array([[d["x"], d["y"]] for d in dets]) if dets else np.empty((0, 2))
    lo, hi = np.percentile(np.asarray(image, float), [1, 99])
    contrast = float(hi - lo)
    if len(dets) == 0:
        return {k: 0.0 for k in FEATURES}

    def q(arr, p):
        return float(np.percentile(arr, p))

    prom = np.array([d["prom"] for d in dets]); peak = np.array([d["peak"] for d in dets])
    curv = np.array([d["curv"] for d in dets]); snr = np.array([d["snr"] for d in dets])
    conf = np.array([d["base_conf"] for d in dets]); nn = np.array([d["nn"] for d in dets])
    border = np.array([d["border"] for d in dets])
    if len(xy12):
        dmin = np.min(np.hypot(xy12[None, :, 0] - xy15[:, None, 0],
                               xy12[None, :, 1] - xy15[:, None, 1]), axis=1)
        agree_scale = float(np.mean(dmin <= 1.0))
    else:
        agree_scale = 0.0
    return {
        "log_noise": float(np.log1p(max(noise, 0.0))),
        "contrast_rel": float((hi - lo) / (hi + lo + 1e-12)),
        "n_det": float(len(dets)),
        "med_prom": q(prom, 50), "q10_prom": q(prom, 10),
        "med_peak": q(peak, 50), "q10_peak": q(peak, 10),
        "med_curv": q(curv, 50), "q10_curv": q(curv, 10),
        "log_med_snr": float(np.log1p(min(max(q(snr, 50), 0.0), SNR_CAP))),
        "log_q10_snr": float(np.log1p(min(max(q(snr, 10), 0.0), SNR_CAP))),
        "weak_frac": float(np.mean(conf < 0.5)),
        "low_snr_frac": float(np.mean(prom < 3 * noise)),
        "agree_raw": float(np.mean([d["agree_raw"] for d in dets])),
        "agree_scale": agree_scale, "med_nn": q(nn, 50),
        "frac_border": float(np.mean(border <= 3)),
        "med_conf_h": q(conf, 50), "q10_conf_h": q(conf, 10),
    }


def feature_vector(image):
    f = reliability_features(image)
    return np.array([f[k] for k in FEATURES], dtype=float).reshape(1, -1)


def fit_reliability_model(X_val, y_val_f1):
    """Fit the reliability regressor (predicts per-image F1) on validation features.

    ExtraTreesRegressor chosen by scene-grouped out-of-fold Spearman on validation
    (experiments/rel_v3_models.py); no test/experimental data is used for fitting.
    """
    model = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=4, random_state=0)
    model.fit(np.asarray(X_val, float), np.asarray(y_val_f1, float))
    return model


def selective_curve(rows, score_key="reliability", covs=(0.25, 0.5, 0.75, 1.0), minimum_f1=0.8):
    """Rows sorted by decreasing score; per coverage: failure rate and reliable yield."""
    order = sorted(rows, key=lambda r: (-r[score_key], r["image_id"]))
    out = []
    for c in covs:
        n = max(1, int(np.ceil(len(order) * c)))
        acc = order[:n]
        fail = sum(r["f1"] < minimum_f1 for r in acc)
        out.append(dict(requested_coverage=c, coverage=n / len(order), accepted_images=n,
                        total_images=len(order), accepted_failure_rate=fail / n,
                        reliable_yield=(n - fail) / len(order),
                        mean_f1=float(np.mean([r["f1"] for r in acc]))))
    return out


def prediction_rows(image_id, result):
    """Rows in the challenge prediction-CSV contract."""
    rows = [{"image_id": image_id, "x": float(p[0]), "y": float(p[1]),
             "confidence": float(c), "image_confidence": float(result["image_confidence"])}
            for p, c in zip(result["xy"], result["confidence"])]
    return rows or [{"image_id": image_id, "x": "", "y": "", "confidence": "",
                     "image_confidence": float(result["image_confidence"])}]
