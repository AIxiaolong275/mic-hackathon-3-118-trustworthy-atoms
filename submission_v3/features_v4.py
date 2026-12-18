# -*- coding: utf-8 -*-
"""Pixel-only reliability features for challenge 1.18 (v4 116-feature extractor).

The validated v4 feature extractor, used by submission_v3/method.py.  All features
are computed from image pixels alone (no reference coordinates, no metadata, no labels);
they include label-free stability probes of the classical Gaussian detector
(sigma 1.2/1.5/1.8, thresholds 0.12/0.18/0.22, raw/permissive views) and a fitted-
Gaussian residual map.  Deterministic; numpy + scipy only.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter, uniform_filter
from scipy.spatial.distance import cdist

TOL = 2.0
SIGMAS = (1.2, 1.8)

def scale_image(image):
    image = np.asarray(image, float)
    lo, hi = np.percentile(image, [1, 99])
    return (image - lo) / max(hi - lo, 1e-12), float(lo), float(hi)


def highpass_noise(sc):
    resid = sc - gaussian_filter(sc, 1.0)
    return float(np.median(np.abs(resid - np.median(resid))) / 0.6745)


def _kept_rc(proc, min_distance, threshold, floor=None):
    from scipy.ndimage import label
    size = 2 * min_distance + 1
    if floor is None:
        floor = minimum_filter(proc, size=size, mode="reflect")
    mask = ((proc == maximum_filter(proc, size=size, mode="reflect"))
            & (proc > threshold) & (proc - floor > 1e-8))
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return np.zeros((0, 2), int), floor
    # one candidate per 4-connected plateau (same as method.detect's label loop):
    lab, count = label(mask)
    labs = lab[mask]
    _, first = np.unique(labs, return_index=True)  # coords are in raster order
    coords = coords[first]
    vals = proc[coords[:, 0], coords[:, 1]]
    order = np.lexsort((coords[:, 1], coords[:, 0], -vals))
    kept = np.empty((len(coords), 2), int)
    k = 0
    md2 = min_distance ** 2
    for idx in order:
        r = int(coords[idx, 0]); c = int(coords[idx, 1])
        if k and np.any((kept[:k, 0] - r) ** 2 + (kept[:k, 1] - c) ** 2 < md2):
            continue
        kept[k, 0] = r; kept[k, 1] = c; k += 1
    return kept[:k].copy(), floor


def peaks_xy(proc, min_distance, threshold):
    """Greedy local-maxima peaks; returns integer xy [N,2] (x=col,y=row), prom, rc."""
    rc, floor = _kept_rc(proc, min_distance, threshold)
    if len(rc) == 0:
        return np.zeros((0, 2), float), np.zeros(0), rc
    vals = proc[rc[:, 0], rc[:, 1]]
    prom = np.maximum(vals - floor[rc[:, 0], rc[:, 1]], 0.0)
    return rc[:, ::-1].astype(float), prom, rc


def refine_centroids(rc, proc, r=2):
    h, w = proc.shape
    out = np.empty((len(rc), 2), float)
    for i, (row, col) in enumerate(rc):
        r0, r1 = max(0, row - r), min(h, row + r + 1)
        c0, c1 = max(0, col - r), min(w, col + r + 1)
        patch = proc[r0:r1, c0:c1]
        wts = np.maximum(patch - patch.min(), 0)
        tot = wts.sum()
        if tot > 0:
            yy, xx = np.mgrid[r0:r1, c0:c1]
            out[i, 0] = (wts * xx).sum() / tot
            out[i, 1] = (wts * yy).sum() / tot
        else:
            out[i] = (col, row)
    return out


def detect_fast(image, sigma, min_distance, threshold, refine=True):
    """Drop-in fast equivalent of method.detect (verified against it)."""
    sc, lo, hi = scale_image(image)
    proc = gaussian_filter(sc, sigma) if sigma else sc.copy()
    xy_i, prom, rc = peaks_xy(proc, min_distance, threshold)
    xy = refine_centroids(rc, proc) if (refine and len(rc)) else xy_i
    noise = highpass_noise(sc)
    size = 2 * min_distance + 1
    floor = minimum_filter(proc, size=size, mode="reflect")
    conf = prom / (prom + 3 * noise + 1e-12) if len(rc) else np.zeros(0)
    return {"xy": xy, "xy_int": xy_i, "rc": rc, "prom": prom, "conf": conf,
            "image_confidence": float(np.median(conf)) if len(conf) else 0.0,
            "processed": proc, "scaled": sc, "noise": noise, "lo": lo, "hi": hi}


def match_coordinates(predicted, reference, tolerance=2.0):
    """Max-cardinality 1-1 matching within tolerance (from the challenge starter
    atoms_challenge.metrics, MIT License; included locally so this module has no
    dependency on the starter package being importable)."""
    from scipy.optimize import linear_sum_assignment
    predicted = np.asarray(predicted, float).reshape(-1, 2)
    reference = np.asarray(reference, float).reshape(-1, 2)
    n, m = len(predicted), len(reference)
    if not n or not m:
        return np.empty((0, 2), int), np.empty(0, float)
    distance = cdist(predicted, reference)
    unmatched = n + 1.0
    cost = np.full((n, m + n), unmatched)
    cost[:, :m] = np.where(distance <= tolerance, distance / tolerance, unmatched * (n + 1))
    pred, ref = linear_sum_assignment(cost)
    valid = ref < m
    pred, ref = pred[valid], ref[valid]
    valid = distance[pred, ref] <= tolerance
    pairs = np.column_stack([pred[valid], ref[valid]])
    return pairs, distance[pairs[:, 0], pairs[:, 1]]


def match_stats(A, B, tol=1.5):
    """1-1 max-cardinality matching fraction of A and B within tol."""
    if len(A) == 0 or len(B) == 0:
        return 0.0, 0.0, float("nan"), 0.0
    pairs, errs = match_coordinates(np.asarray(A, float), np.asarray(B, float), tol)
    return (len(pairs) / len(A), len(pairs) / len(B),
            float(np.median(errs)) if len(errs) else float("nan"), float(len(pairs)))


def nn_match_frac(A, B, tol=2.0):
    """nearest-neighbour agreement (cheap, many-to-one) both directions."""
    if len(A) == 0 or len(B) == 0:
        return 0.0, 0.0, float("nan"), float("nan")
    d = cdist(A, B)
    da = d.min(1)
    db = d.min(0)
    return (float(np.mean(da <= tol)), float(np.mean(db <= tol)),
            float(np.median(da[da <= tol])) if np.any(da <= tol) else float("nan"),
            float(np.percentile(da[da <= tol], 90)) if np.any(da <= tol) else float("nan"))



def _q(a, p, default=0.0):
    return float(np.percentile(a, p)) if len(a) else default


def extract_features(image):
    sc, lo, hi = scale_image(image)
    h, w = sc.shape
    area = float(h * w)
    noise = highpass_noise(sc)
    contrast = float(hi - lo)
    contrast_rel = float(contrast / (hi + lo + 1e-12))
    logs = {}
    logs["log_noise"] = float(np.log1p(max(noise, 0.0)))
    logs["contrast_rel"] = contrast_rel

    proc = gaussian_filter(sc, 1.5)
    xy_i, prom, rc = peaks_xy(proc, 2, 0.15)
    n = len(rc)
    xy = refine_centroids(rc, proc) if n else np.zeros((0, 2), float)
    logs["n_det"] = float(n)
    logs["density"] = float(n / area * 100.0)

    if n == 0:
        # degenerate: fill with neutral values (never happens on this data)
        keys = FEATURE_NAMES
        d = {k: 0.0 for k in keys}
        d.update(logs)
        return d

    r, c = rc[:, 0], rc[:, 1]
    peak = proc[r, c]
    floor = minimum_filter(proc, size=5, mode="reflect")
    promv = np.maximum(peak - floor[r, c], 0.0)
    # curvature (finite difference, 0 on border)
    cur = np.zeros(n)
    ok = (r > 0) & (r < h - 1) & (c > 0) & (c < w - 1)
    ro, co = r[ok], c[ok]
    cur[ok] = 4 * proc[ro, co] - proc[ro - 1, co] - proc[ro + 1, co] - proc[ro, co - 1] - proc[ro, co + 1]
    snr = promv / (noise + 1e-12)
    conf = promv / (promv + 3 * noise + 1e-12)

    # local noise map (9x9 RMS of high-pass residual)
    hp = sc - gaussian_filter(sc, 1.0)
    loc_noise = np.sqrt(np.maximum(uniform_filter(hp * hp, size=9, mode="reflect"), 1e-24))
    ln_med = float(np.median(loc_noise))
    ln_p90 = float(np.percentile(loc_noise, 90))
    ln_p10 = float(np.percentile(loc_noise, 10))
    local_snr = promv / loc_noise[r, c]

    # background roughness at the peak scale (sigma 1.5 vs 5): drives FP risk
    bg_res = proc - gaussian_filter(proc, 5.0)
    bg_mad = float(np.median(np.abs(bg_res - np.median(bg_res))) / 0.6745)
    rough = np.sqrt(np.maximum(uniform_filter(bg_res * bg_res, size=9, mode="reflect"), 1e-24))
    margin = promv / (rough[r, c] + 1e-12)
    logs.update({
        "bg_rough_mad": bg_mad,
        "bg_rough_std": float(np.std(bg_res)),
        "bg_rough_q90": float(np.percentile(np.abs(bg_res), 90)),
        "bg_rough_q99": float(np.percentile(np.abs(bg_res), 99)),
        "bg_rough_local_q90": float(np.percentile(rough, 90)),
        "bg_rough_local_q90_q10": float(np.percentile(rough, 90) / max(np.percentile(rough, 10), 1e-12)),
        "med_margin": _q(margin, 50), "q10_margin": _q(margin, 10),
        "frac_margin_lt2": float(np.mean(margin < 2.0)),
        "frac_margin_lt3": float(np.mean(margin < 3.0)),
        "frac_prom_near_thr": float(np.mean((promv >= 0.15) & (promv < 0.25))),
    })

    # peak shape (second moments of 5x5 patch around each peak on processed image)
    aspect = np.full(n, 1.0)
    sharp = np.zeros(n)
    yy, xx = np.mgrid[-2:3, -2:3]
    for i in range(n):
        ri, ci = int(r[i]), int(c[i])
        r0, r1 = max(0, ri - 2), min(h, ri + 3)
        c0, c1 = max(0, ci - 2), min(w, ci + 3)
        patch = proc[r0:r1, c0:c1]
        wts = np.maximum(patch - patch.min(), 0)
        tot = wts.sum()
        if tot > 0:
            gx = xx[r0 - (ri - 2):r1 - (ri - 2), c0 - (ci - 2):c1 - (ci - 2)]
            gy = yy[r0 - (ri - 2):r1 - (ri - 2), c0 - (ci - 2):c1 - (ci - 2)]
            dx = float((wts * gx).sum() / tot)
            dy = float((wts * gy).sum() / tot)
            vxx = float((wts * (gx - dx) ** 2).sum() / tot)
            vyy = float((wts * (gy - dy) ** 2).sum() / tot)
            vxy = float((wts * (gx - dx) * (gy - dy)).sum() / tot)
            tr = vxx + vyy
            det = max(vxx * vyy - vxy * vxy, 0.0)
            disc = max(tr * tr / 4 - det, 0.0) ** 0.5
            l1, l2 = tr / 2 + disc, tr / 2 - disc
            aspect[i] = float(np.sqrt(max(l1, 1e-9) / max(l2, 1e-9)))
        sharp[i] = float(cur[i] / (peak[i] + 1e-9))

    # border distance
    bd = np.minimum.reduce([xy[:, 0], xy[:, 1], w - 1 - xy[:, 0], h - 1 - xy[:, 1]])
    # expected border ring area fraction for <=3 px vs whole frame
    ring_mask = np.zeros((h, w), bool)
    ring_mask[:4, :] = True
    ring_mask[-4:, :] = True
    ring_mask[:, :4] = True
    ring_mask[:, -4:] = True
    ring_area = float(ring_mask.sum())

    # nearest-neighbour / lattice regularity (integer peak coords)
    pts = xy_i
    D = cdist(pts, pts)
    np.fill_diagonal(D, np.inf)
    Ds = np.sort(D, axis=1)
    d1 = Ds[:, 0]
    nn_med = float(np.median(d1))
    nn_cv = float(np.std(d1) / (np.mean(d1) + 1e-9))
    vec = pts[None, :, :] - pts[:, None, :]  # i,j -> vec(j-i)
    order = np.argsort(D, axis=1)
    j1 = order[:, 0]
    v1 = vec[np.arange(n), j1, :]  # (n,2)
    n1 = np.hypot(v1[:, 0], v1[:, 1]) + 1e-9
    cosang = (vec * v1[:, None, :]).sum(-1) / (D * n1[:, None] + 1e-9)
    chain = ((cosang < -0.866) & (D < 1.6 * n1[:, None])).any(1)
    # interior-only NN
    interior = bd > 5.0
    d1_int = d1[interior]
    nn2_over_nn1 = Ds[:, 1] / (d1 + 1e-9)

    logs.update({
        "med_prom": _q(promv, 50), "q10_prom": _q(promv, 10), "q90_prom": _q(promv, 90),
        "med_peak": _q(peak, 50), "q10_peak": _q(peak, 10),
        "med_curv": _q(cur, 50), "q10_curv": _q(cur, 10),
        "log_med_snr": float(np.log1p(min(max(_q(snr, 50), 0.0), 1e6))),
        "log_q10_snr": float(np.log1p(min(max(_q(snr, 10), 0.0), 1e6))),
        "weak_frac": float(np.mean(conf < 0.5)),
        "low_snr_frac": float(np.mean(promv < 3 * noise)),
        "med_conf": _q(conf, 50), "q10_conf": _q(conf, 10),
        "frac_weak_peak": float(np.mean(peak < 0.35)),
        "frac_prom_lt15": float(np.mean(promv < 0.15)),
        # local noise / SNR map
        "ln_ratio_p90_p10": float(ln_p90 / max(ln_p10, 1e-12)),
        "ln_ratio_med_noise": float(ln_med / (noise + 1e-12)),
        "med_local_snr": _q(local_snr, 50), "q10_local_snr": _q(local_snr, 10),
        "frac_local_snr_lt3": float(np.mean(local_snr < 3.0)),
        "frac_local_snr_lt5": float(np.mean(local_snr < 5.0)),
        # shape
        "med_aspect": _q(aspect, 50), "q90_aspect": _q(aspect, 90),
        "frac_aspect_gt18": float(np.mean(aspect > 1.8)),
        "med_sharp": _q(sharp, 50), "q10_sharp": _q(sharp, 10),
        # border
        "frac_border2": float(np.mean(bd <= 2.0)),
        "frac_border3": float(np.mean(bd <= 3.0)),
        "frac_border5": float(np.mean(bd <= 5.0)),
        "med_border": _q(bd, 50),
        "border_density_ratio": float((np.sum(bd <= 4.0) / ring_area) / (n / area + 1e-12)),
        # lattice
        "med_nn": nn_med, "q10_nn": _q(d1, 10), "q90_nn": _q(d1, 90), "nn_cv": nn_cv,
        "frac_nn_lt7": float(np.mean(d1 < 7.0)),
        "frac_nn_lt8": float(np.mean(d1 < 8.0)),
        "frac_nn_crowd": float(np.mean(d1 < 0.7 * nn_med)),
        "nn2_over_nn1_med": _q(nn2_over_nn1, 50),
        "frac_nn2_over_gt135": float(np.mean(nn2_over_nn1 > 1.35)),
        "frac_nn_near_med": float(np.mean(np.abs(d1 - nn_med) < 0.2 * nn_med)),
        "chain_frac": float(np.mean(chain)),
        "med_nn_interior": _q(d1_int, 50), "q10_nn_interior": _q(d1_int, 10),
    })

    # ---------------- raw vs enhanced agreement (same md/th, sigma=0) --------
    raw_xy, raw_prom, _ = peaks_xy(sc, 2, 0.15)
    n_raw = len(raw_xy)
    fa, fb, dmed, dp90 = nn_match_frac(xy, raw_xy, TOL)
    fa1, fb1, _, _ = nn_match_frac(xy, raw_xy, 1.0)
    ra, rb, _, _ = nn_match_frac(raw_xy, xy, TOL)
    d_raw_all = cdist(xy, raw_xy).min(1) if n_raw else np.full(n, 9.9)
    logs.update({
        "n_raw": float(n_raw),
        "log_raw_count_ratio": float(np.log((n_raw + 1.0) / (n + 1.0))),
        "raw_count_change": float((n - n_raw) / (n + n_raw + 1e-9)),
        "agree_raw2": fa, "agree_raw1": fa1,
        "raw_purity": rb, "raw_precision_frac": ra,
        "raw_disp_med": dmed if np.isfinite(dmed) else 0.0,
        "raw_disp_p90": dp90 if np.isfinite(dp90) else 0.0,
        "raw_disp_frac_gt1": float(np.mean(d_raw_all > 1.0)),
        "raw_disp_frac_gt15": float(np.mean(d_raw_all > 1.5)),
        # strong (high-prominence) raw candidates with no enhanced detection
        "raw_strong_unmatched_frac": float(np.mean(
            (raw_prom > 0.35) & (cdist(raw_xy, xy).min(1) > TOL))) if n_raw else 0.0,
    })

    # ---------------- sigma stability (1.2 / 1.5 / 1.8) ----------------------
    views = {}
    for sg in SIGMAS:
        pv = gaussian_filter(sc, sg)
        pxy, _, _ = peaks_xy(pv, 2, 0.15)
        views[sg] = pxy
    a12, b12, m12, _ = match_stats(xy_i, views[1.2], 1.5)
    a18, b18, m18, _ = match_stats(xy_i, views[1.8], 1.5)
    a12_1, _, _, _ = match_stats(xy_i, views[1.2], 1.0)
    a18_1, _, _, _ = match_stats(xy_i, views[1.8], 1.0)
    cnt = np.array([len(views[1.2]), n, len(views[1.8])], float)
    logs.update({
        "sig12_agree": a12, "sig18_agree": a18, "sig_min_agree": min(a12, a18),
        "sig12_agree1": a12_1, "sig18_agree1": a18_1,
        "sig_disp_med": float(np.nanmean([m12, m18])) if (np.isfinite(m12) or np.isfinite(m18)) else 0.0,
        "sig_count_cv": float(np.std(cnt) / (np.mean(cnt) + 1e-9)),
        "n_det_12": float(len(views[1.2])), "n_det_18": float(len(views[1.8])),
        "log_sig_count_ratio": float(np.log((len(views[1.2]) + 1.0) / (n + 1.0))),
    })

    # ---------------- threshold-margin / detection-instability views -----------
    # re-threshold the same processed image at 0.12 / 0.18 / 0.22 (NMS changes too):
    # how many base detections survive, how positions shift, how counts change.
    thr_views = {}
    for th in (0.12, 0.18, 0.22):
        txy, _, _ = peaks_xy(proc, 2, th)
        thr_views[th] = txy
    a_lo, b_lo, m_lo, _ = match_stats(xy_i, thr_views[0.12], 1.5)
    a_lo1, _, _, _ = match_stats(xy_i, thr_views[0.12], 1.0)
    a_hi, b_hi, m_hi, _ = match_stats(xy_i, thr_views[0.18], 1.5)
    a_hi1, _, _, _ = match_stats(xy_i, thr_views[0.18], 1.0)
    a_vh, b_vh, m_vh, _ = match_stats(xy_i, thr_views[0.22], 1.5)
    logs.update({
        "thr12_agree": a_lo, "thr12_agree1": a_lo1,
        "thr18_agree": a_hi, "thr18_agree1": a_hi1,
        "thr22_agree": a_vh,
        "thr_min_agree": min(a_lo, a_hi, a_vh),
        "thr_disp_med": float(np.nanmean([m_lo, m_hi, m_vh])) if np.any(np.isfinite([m_lo, m_hi, m_vh])) else 0.0,
        "thr_count_ratio_lo": float(len(thr_views[0.12]) / max(n, 1)),
        "thr_count_ratio_hi": float(len(thr_views[0.18]) / max(n, 1)),
    })

    # ---------------- permissive raw candidates with no detection -------------
    proc05 = gaussian_filter(sc, 0.5)
    pm_xy, pm_prom, _ = peaks_xy(proc05, 2, 0.08)
    n_perm = len(pm_xy)
    if n_perm:
        dpm = cdist(pm_xy, xy).min(1)
        unmatched = dpm > TOL
        n_un = int(unmatched.sum())
        pm_strong = unmatched & (pm_prom > 0.30)
        pm_stronger = unmatched & (pm_prom > 0.45)
        pm_border = np.minimum.reduce([pm_xy[:, 0], pm_xy[:, 1], w - 1 - pm_xy[:, 0], h - 1 - pm_xy[:, 1]])
        logs.update({
            "n_perm": float(n_perm),
            "perm_unmatched_frac": float(n_un / n_perm),
            "perm_unmatched_density": float(n_un / area * 100.0),
            "perm_unmatched_strong_frac": float(pm_strong.sum() / n_perm),
            "perm_unmatched_strong_density": float(pm_strong.sum() / area * 100.0),
            "perm_unmatched_stronger_density": float(pm_stronger.sum() / area * 100.0),
            "perm_unmatched_prom_med": _q(pm_prom[unmatched], 50),
            "perm_unmatched_prom_q90": _q(pm_prom[unmatched], 90),
            "perm_unmatched_border_frac": float(np.mean(pm_border[unmatched] <= 5.0)) if n_un else 0.0,
            "perm_prom_med": _q(pm_prom, 50), "perm_prom_cv": float(np.std(pm_prom) / (np.mean(pm_prom) + 1e-9)),
            "perm_prom_q10": _q(pm_prom, 10),
            "perm_raw_ratio": float(n_perm / max(n, 1)),
        })
    else:
        logs.update({k: 0.0 for k in [
            "n_perm", "perm_unmatched_frac", "perm_unmatched_density", "perm_unmatched_strong_frac",
            "perm_unmatched_strong_density", "perm_unmatched_stronger_density", "perm_unmatched_prom_med",
            "perm_unmatched_prom_q90", "perm_unmatched_border_frac", "perm_prom_med",
            "perm_prom_cv", "perm_prom_q10", "perm_raw_ratio"]})

    # ---------------- Gaussian-peak residual analysis -------------------------
    # Fit amplitude of one isotropic Gaussian (sigma=1.5) per detection by local
    # least squares on the scaled RAW image; subtract all fitted peaks; inspect residual.
    sg = 1.5
    grid = np.mgrid[-2:3, -2:3]
    g = np.exp(-(grid[1] ** 2 + grid[0] ** 2) / (2 * sg * sg))
    bg = float(np.median(sc))
    model = np.zeros_like(sc)
    amps = np.zeros(n)
    for i in range(n):
        xi, yi = int(round(xy[i, 0])), int(round(xy[i, 1]))
        r0, r1 = max(0, yi - 2), min(h, yi + 3)
        c0, c1 = max(0, xi - 2), min(w, xi + 3)
        gp = g[r0 - (yi - 2):r1 - (yi - 2), c0 - (xi - 2):c1 - (xi - 2)]
        patch = sc[r0:r1, c0:c1] - bg
        a = float((patch * gp).sum() / ((gp * gp).sum() + 1e-12))
        amps[i] = max(a, 0.0)
        model[r0:r1, c0:c1] += amps[i] * gp
    resid = sc - model - bg
    resid_mad = float(np.median(np.abs(resid - np.median(resid))) / 0.6745)
    rs = gaussian_filter(resid, 1.0)
    rmask = ((rs == maximum_filter(rs, size=5, mode="reflect"))
             & (rs > max(3.0 * noise, 0.06)))
    rcoords = np.argwhere(rmask)
    if len(rcoords) and n:
        rxy = rcoords[:, ::-1].astype(float)
        dr = cdist(rxy, xy).min(1)
        un = dr > 2.5
        rcoords_un = rcoords[un]
        rs_un = rs[rcoords_un[:, 0], rcoords_un[:, 1]] if len(rcoords_un) else np.zeros(0)
    else:
        rcoords_un = np.zeros((0, 2), int)
        rs_un = np.zeros(0)
    # residual near detections vs background (fit quality)
    if n:
        from scipy.ndimage import distance_transform_edt
        dmask = np.zeros((h, w), bool)
        dmask[rc[:, 0], rc[:, 1]] = True
        dall = distance_transform_edt(~dmask)
        near = dall <= 2.0
        res_near = float(np.median(np.abs(resid[near])))
        res_bg = float(np.median(np.abs(resid[~near])))
    else:
        res_near = res_bg = 0.0
    logs.update({
        "fit_amp_med": _q(amps, 50), "fit_amp_q10": _q(amps, 10),
        "fit_amp_cv": float(np.std(amps) / (np.mean(amps) + 1e-9)),
        "resid_mad": resid_mad, "resid_mad_over_noise": float(resid_mad / (noise + 1e-12)),
        "resid_q90": _q(rs, 90), "resid_max": float(rs.max()),
        "resid_unexp_count": float(len(rcoords_un)),
        "resid_unexp_density": float(len(rcoords_un) / area * 100.0),
        "resid_unexp_max_z": float(rs_un.max() / (noise + 1e-12)) if len(rs_un) else 0.0,
        "resid_unexp_strong_density": float(np.sum(rs_un > max(5.0 * noise, 0.10)) / area * 100.0),
        "resid_near_vs_bg": float(res_near / (res_bg + 1e-12)),
        "resid_near_ratio_noise": float(res_near / (noise + 1e-12)),
    })

    out = {k: float(logs.get(k, 0.0)) for k in FEATURE_NAMES}
    # guard: replace non-finite
    for k, v in list(out.items()):
        if not np.isfinite(v):
            out[k] = 0.0
    return out



FEATURE_NAMES = [
    # base 19 + extended geometry/noise (recomputed on the FINAL detector)
    "log_noise", "contrast_rel", "n_det", "density", "med_prom", "q10_prom", "q90_prom",
    "med_peak", "q10_peak", "med_curv", "q10_curv", "log_med_snr", "log_q10_snr",
    "weak_frac", "low_snr_frac", "med_conf", "q10_conf", "frac_weak_peak", "frac_prom_lt15",
    "ln_ratio_p90_p10", "ln_ratio_med_noise", "med_local_snr", "q10_local_snr",
    "frac_local_snr_lt3", "frac_local_snr_lt5",
    "bg_rough_mad", "bg_rough_std", "bg_rough_q90", "bg_rough_q99",
    "bg_rough_local_q90", "bg_rough_local_q90_q10",
    "med_margin", "q10_margin", "frac_margin_lt2", "frac_margin_lt3", "frac_prom_near_thr",
    "med_aspect", "q90_aspect", "frac_aspect_gt18", "med_sharp", "q10_sharp",
    "frac_border2", "frac_border3", "frac_border5", "med_border", "border_density_ratio",
    "med_nn", "q10_nn", "q90_nn", "nn_cv", "frac_nn_lt7", "frac_nn_lt8", "frac_nn_crowd",
    "nn2_over_nn1_med", "frac_nn2_over_gt135", "frac_nn_near_med", "chain_frac",
    "med_nn_interior", "q10_nn_interior",
    # raw vs enhanced agreement
    "n_raw", "log_raw_count_ratio", "raw_count_change", "agree_raw2", "agree_raw1",
    "raw_purity", "raw_precision_frac", "raw_disp_med", "raw_disp_p90",
    "raw_disp_frac_gt1", "raw_disp_frac_gt15", "raw_strong_unmatched_frac",
    # sigma stability
    "sig12_agree", "sig18_agree", "sig_min_agree", "sig12_agree1", "sig18_agree1",
    "sig_disp_med", "sig_count_cv", "n_det_12", "n_det_18", "log_sig_count_ratio",
    # threshold-margin / detection-instability views
    "thr12_agree", "thr12_agree1", "thr18_agree", "thr18_agree1", "thr22_agree",
    "thr_min_agree", "thr_disp_med", "thr_count_ratio_lo", "thr_count_ratio_hi",
    # permissive raw candidates with no detection
    "n_perm", "perm_unmatched_frac", "perm_unmatched_density", "perm_unmatched_strong_frac",
    "perm_unmatched_strong_density", "perm_unmatched_stronger_density",
    "perm_unmatched_prom_med", "perm_unmatched_prom_q90", "perm_unmatched_border_frac",
    "perm_prom_med", "perm_prom_cv", "perm_prom_q10", "perm_raw_ratio",
    # fitted Gaussian residual
    "fit_amp_med", "fit_amp_q10", "fit_amp_cv", "resid_mad", "resid_mad_over_noise",
    "resid_q90", "resid_max", "resid_unexp_count", "resid_unexp_density",
    "resid_unexp_max_z", "resid_unexp_strong_density", "resid_near_vs_bg",
    "resid_near_ratio_noise",
]


def base_feature_dict(image):
    """Return dict name -> value for the 116 v4 pixel-only features."""
    out = extract_features(np.asarray(image, dtype=float))
    return {k: float(out[k]) for k in FEATURE_NAMES}


def base_feature_vector(image):
    out = extract_features(np.asarray(image, dtype=float))
    return np.asarray([out[k] for k in FEATURE_NAMES], dtype=float)
