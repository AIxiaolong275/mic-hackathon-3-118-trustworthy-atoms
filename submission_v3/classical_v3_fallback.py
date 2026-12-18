"""classical_v3: label-free local-maxima column detector (NumPy/SciPy-only fallback).

Deterministic, NumPy/SciPy only: no PyTorch, scikit-learn or joblib at inference time
(usable where torch is unavailable).  This is the
runtime-safe fallback for the heatmap ensemble in submission_v3/method.py.
Pipeline (all label-free; no reference coordinates used at inference):
  1. 1-99% percentile scaling with span floor 0.05 * full range.
  2. Local noise map from a high-pass residual (default: I - G1; option: G1 - G6 DoG),
     local RMS via G6(resid^2), floored at 0.5 * MAD, divided by the white-noise gain
     of the residual filter. Filtered noise = local noise * white-noise gain of the
     matched Gaussian smoother.
  3. Lattice spacing: median nearest-neighbour distance of strong peaks (z > 8,
     disk NMS radius 3 px); fallback to first autocorrelation ring with the linear-
     in-r baseline removed; last-resort 11.0 px.
  4. Matched Gaussian smooth (sigma 1.48) and CFAR z = (smooth - min over disk(spacing))
     / filtered noise.
  5. Disk NMS of radius max(2.5, rho * spacing) (rho 0.26), z > z_min (3.85),
     smooth > rel_min (0.086).
  6. Iterated Gaussian-weighted centroid on G(refine_sigma)(scaled), radius
     r = max(1.5, min(0.5 * spacing, 4.0)), sigma 0.45, 5 iterations, clamped
     within r of the integer peak.

Official-scorer results with these defaults (2 px maximum-cardinality matching,
failure = image F1 < 0.8):
  validation 1,152 images: F1 0.981261, mean error 0.360840 px, 12 failures
  test 4,848 images:        F1 0.980005, mean error 0.373641 px, 48 failures
  experimental 10 images:   F1 0.955326, mean error 0.233912 px, 0 failures
(Summaries: ../submission_outputs_v3/classical_v3_*_summary.json.)

Command line (writes the challenge prediction CSV; score it with atoms_challenge):
  python submission_v3/classical_v3_fallback.py --data-dir data/prepared/ladder-500 \
      --split test --out outputs/classical_v3_test.csv
  python -m atoms_challenge.cli evaluate --data data/prepared/ladder-500 --split test \
      --predictions outputs/classical_v3_test.csv --out outputs/eval_classical_v3
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from scipy.spatial import cKDTree

DEFAULTS = dict(
    sigma=1.48,          # matched Gaussian smoother
    z_min=3.85,          # CFAR z threshold
    rel_min=0.086,       # minimum smoothed intensity (scaled units)
    rho=0.26,            # disk NMS radius = max(min_nms, rho * spacing)
    bg_scale=1.0,        # background disk radius = max(2, bg_scale * spacing)
    min_nms=2.5,
    refine_sigma=0.45,
    refine_iters=5,        # 5 iterations selected on validation holdout scenes
    refine_r_max=4.0,      # centroid radius = max(1.5, min(0.5*spacing, refine_r_max))
    refine_window="square",  # "square" (2r+1 patch; better err) or "disk"
    clamp_mode="peak",     # "peak" (within r of integer peak) or "step" (reject step > r)
    noise_mode="hp1",    # "hp1" (I - G1, local RMS via G6) or "dog16" (G1 - G6)
    spacing_fallback=11.0,
    floor_frac=0.05,
)


def scale_image(im, floor_frac=0.05):
    """1-99% percentile scaling; span floor = floor_frac * full dynamic range."""
    im = np.asarray(im, dtype=np.float64)
    lo, hi = np.percentile(im, [1.0, 99.0])
    full = float(im.max() - im.min())
    span = max(float(hi - lo), float(floor_frac) * full, 1e-12)
    return (im - lo) / span


def _disk_offsets(radius):
    r = int(np.floor(radius + 1e-9))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    m = (xx * xx + yy * yy) <= radius * radius + 1e-9
    return yy[m], xx[m]


def _disk_footprint(radius):
    r = int(np.floor(radius + 1e-9))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= radius * radius + 1e-9


_WHITE_CACHE = {}


def white_noise_gain(kind, sigma, sigma2=6.0):
    """Std of each filter on unit-variance white Gaussian noise (fixed MC seed)."""
    key = (kind, round(float(sigma), 4), round(float(sigma2), 4))
    if key not in _WHITE_CACHE:
        rng = np.random.default_rng(20261217)
        n = rng.standard_normal((256, 256))
        if kind == "smooth":
            f = gaussian_filter(n, sigma)
        elif kind == "hp1":
            f = n - gaussian_filter(n, 1.0)
        elif kind == "dog16":
            f = gaussian_filter(n, 1.0) - gaussian_filter(n, sigma2)
        else:
            raise ValueError(kind)
        _WHITE_CACHE[key] = float(f[16:-16, 16:-16].std())
    return _WHITE_CACHE[key]


def noise_map(scaled, mode="dog16", window=6.0):
    """Per-pixel noise std estimate in the units of the filtered smooth image."""
    if mode == "hp1":
        res = scaled - gaussian_filter(scaled, 1.0)
        gain_res = white_noise_gain("hp1", 1.0)
    elif mode == "dog16":
        res = gaussian_filter(scaled, 1.0) - gaussian_filter(scaled, 6.0)
        gain_res = white_noise_gain("dog16", 1.0, 6.0)
    else:
        raise ValueError(mode)
    mad = float(np.median(np.abs(res - np.median(res)))) / 0.6745
    local = np.sqrt(np.maximum(gaussian_filter(res * res, window), 0.0))
    raw = np.maximum(np.maximum(local, 0.5 * mad), 1e-6)
    return raw / gain_res


def autocorr_spacing(img, max_lag=32, min_lag=4):
    """First autocorrelation ring after removing a linear-in-r baseline."""
    h, w = img.shape
    x = np.asarray(img, dtype=np.float64)
    x = x - x.mean()
    F = np.fft.rfft2(x, s=(2 * h, 2 * w))
    ac = np.fft.irfft2(F * np.conj(F), s=(2 * h, 2 * w))[:h, :w]
    if ac[0, 0] <= 0:
        return None
    ac /= ac[0, 0]
    yy, xx = np.mgrid[:h, :w]
    d = np.hypot(yy, xx)
    L = min(max_lag, min(h, w) // 2 - 1)
    rad = np.zeros(L + 1)
    cnt = np.zeros(L + 1)
    di = np.rint(d).astype(int)
    m = di <= L
    np.add.at(rad, di[m], ac[m])
    np.add.at(cnt, di[m], 1)
    rad = rad / np.maximum(cnt, 1)
    rs = np.arange(L + 1, dtype=np.float64)
    # linear-in-r baseline fitted on the outer region [0.6L, L]
    sel = rs >= int(np.ceil(0.6 * L))
    if sel.sum() >= 3:
        A = np.column_stack([rs[sel], np.ones(sel.sum())])
        coef, *_ = np.linalg.lstsq(A, rad[sel], rcond=None)
        base = coef[0] * rs + coef[1]
    else:
        base = np.zeros_like(rs)
    detr = rad - base
    for r in range(max(min_lag, 2), L):
        if detr[r] > detr[r - 1] and detr[r] >= detr[r + 1] and rad[r] > 0.03:
            return float(r)
    return None


def estimate_spacing(smooth, filt_noise, fallback=11.0):
    """Median NN spacing of strong peaks; fallback to autocorrelation ring."""
    bg0 = minimum_filter(smooth, footprint=_disk_footprint(5.0), mode="nearest")
    z0 = (smooth - bg0) / filt_noise
    is_max = (smooth == maximum_filter(smooth, footprint=_disk_footprint(3.0), mode="nearest"))
    rr, cc = np.nonzero(is_max & (z0 > 8.0))
    if len(rr) >= 6:
        pts = np.column_stack([rr, cc]).astype(np.float64)
        d = cKDTree(pts).query(pts, 2)[0][:, 1]
        sp = float(np.median(d))
        if 3.0 <= sp <= min(smooth.shape) / 3.0:
            return sp, "nn_strong_peaks"
    sp = autocorr_spacing(smooth, max_lag=min(32, min(smooth.shape) // 2 - 2))
    if sp is not None and 3.0 <= sp <= min(smooth.shape) / 3.0:
        return float(sp), "autocorr_ring"
    return float(fallback), "fallback"


def _weighted_centroid(refine_img, rows, cols, spacing, radius, refine_sigma=0.45,
                       iters=3, window="disk", clamp_mode="peak"):
    """Iterated Gaussian-weighted centroid; background = patch min; clamp within r."""
    h, w = refine_img.shape
    r = int(np.ceil(radius))
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    if window == "disk":
        mask = (ox * ox + oy * oy) <= radius * radius + 1e-9
        oy, ox = oy[mask], ox[mask]
    else:
        oy, ox = oy.ravel(), ox.ravel()
    s2 = (0.6 * radius) ** 2
    peak = np.column_stack([cols, rows]).astype(np.float64)
    pos = peak.copy()
    for _ in range(iters):
        cy = np.clip(np.rint(pos[:, 1]).astype(int), 0, h - 1)
        cx = np.clip(np.rint(pos[:, 0]).astype(int), 0, w - 1)
        yy = np.clip(cy[:, None] + oy[None, :], 0, h - 1)
        xx = np.clip(cx[:, None] + ox[None, :], 0, w - 1)
        patch = refine_img[yy, xx]
        bgv = patch.min(axis=1)[:, None]
        dy = yy - pos[:, 1:2]
        dx = xx - pos[:, 0:1]
        wgt = np.maximum(patch - bgv, 0.0) * np.exp(-(dx * dx + dy * dy) / (2.0 * s2))
        tot = wgt.sum(axis=1)
        ok = tot > 1e-12
        nx = np.where(ok, (wgt * xx).sum(axis=1) / np.where(ok, tot, 1.0), pos[:, 0])
        ny = np.where(ok, (wgt * yy).sum(axis=1) / np.where(ok, tot, 1.0), pos[:, 1])
        new = np.column_stack([nx, ny])
        if clamp_mode == "step":
            step = np.hypot(new[:, 0] - pos[:, 0], new[:, 1] - pos[:, 1])
            good = (step <= radius) & ok
            pos = np.where(good[:, None], new, pos)
        else:
            d = new - peak
            dist = np.hypot(d[:, 0], d[:, 1])
            scl = np.where(dist > radius, radius / np.maximum(dist, 1e-12), 1.0)
            pos = peak + d * scl[:, None]
    pos[:, 0] = np.clip(pos[:, 0], 0.0, w - 1.0)
    pos[:, 1] = np.clip(pos[:, 1], 0.0, h - 1.0)
    return pos


def find_atoms(image, params=None, return_meta=False):
    """Detect columns in a single grayscale image.

    Returns (N,2) float64 array of (x=column, y=row) pixel coordinates.
    With return_meta=True returns a dict with xy, conf (CFAR z at peak),
    spacing, spacing_source, n_candidates.
    """
    p = dict(DEFAULTS)
    if params:
        p.update(params)
    im = np.asarray(image, dtype=np.float64)
    if im.ndim != 2:
        raise ValueError("image must be 2D")
    h, w = im.shape
    scaled = scale_image(im, floor_frac=p["floor_frac"])
    noise = noise_map(scaled, mode=p["noise_mode"])
    sigma = float(p["sigma"])
    smooth = gaussian_filter(scaled, sigma) if sigma > 0 else scaled
    filt_noise = noise * white_noise_gain("smooth", sigma)
    spacing, sp_src = estimate_spacing(smooth, filt_noise, fallback=p["spacing_fallback"])
    nms_r = max(float(p["min_nms"]), float(p["rho"]) * spacing)
    bg_r = max(2.0, float(p["bg_scale"]) * spacing)
    is_max = smooth == maximum_filter(smooth, footprint=_disk_footprint(nms_r), mode="nearest")
    bg = minimum_filter(smooth, footprint=_disk_footprint(bg_r), mode="nearest")
    prom = smooth - bg
    z = prom / filt_noise
    keep = is_max & (z > p["z_min"]) & (smooth > p["rel_min"]) & (prom > 1e-8)

    rows, cols = np.nonzero(keep)
    if len(rows) == 0:
        xy = np.zeros((0, 2), dtype=np.float64)
        if return_meta:
            return {"xy": xy, "conf": np.zeros((0,), dtype=np.float64),
                    "spacing": spacing, "spacing_source": sp_src, "n_candidates": 0}
        return xy
    vals = smooth[rows, cols]
    order = np.lexsort((cols, rows, -vals))
    rows, cols, vals = rows[order], cols[order], vals[order]
    # deterministic greedy disk NMS in case of plateau ties
    pts = np.column_stack([cols, rows]).astype(np.float64)
    kept = []
    taken = np.zeros(len(rows), dtype=bool)
    r2 = nms_r * nms_r
    for i in range(len(rows)):
        if taken[i]:
            continue
        kept.append(i)
        d2 = ((pts[i + 1:] - pts[i]) ** 2).sum(axis=1)
        taken[i + 1:] |= d2 < r2 - 1e-9
    kept = np.array(kept, dtype=int)
    rows, cols = rows[kept], cols[kept]
    z_keep = z[rows, cols]
    conf = z_keep.astype(np.float64)
    refine_sigma = float(p["refine_sigma"])
    refine_img = gaussian_filter(scaled, refine_sigma) if refine_sigma > 0 else scaled
    radius = max(1.5, min(0.5 * spacing, float(p["refine_r_max"])))
    xy = _weighted_centroid(refine_img, rows, cols, spacing, radius,
                            refine_sigma=refine_sigma, iters=int(p["refine_iters"]),
                            window=p["refine_window"], clamp_mode=p["clamp_mode"])
    if return_meta:
        return {"xy": xy, "conf": conf, "spacing": spacing,
                "spacing_source": sp_src, "n_candidates": int(len(rows))}
    return xy


# ------------------------------------------------------------------ command line
def _read_manifest(data_dir, split):
    with (Path(data_dir) / "manifest.csv").open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if (not split or r["split"] == split)]
    rows.sort(key=lambda r: r["image_id"])
    return rows


def predict_dataset(data_dir, split="test", image_ids=None, out=None, verbose=True):
    """Run find_atoms() on a prepared dataset and write the prediction-CSV contract.

    The per-image `image_confidence` written here is the median CFAR z of the
    detected columns (0 if none): a detection-strength diagnostic for this fallback,
    not a calibrated reliability score.
    """
    data_dir = Path(data_dir)
    rows = _read_manifest(data_dir, split)
    if image_ids:
        by_id = {r["image_id"]: r for r in rows}
        rows = [by_id[i] for i in image_ids]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["image_id", "x", "y", "confidence", "image_confidence"])
        for k, r in enumerate(rows):
            with np.load(data_dir / r["file"], allow_pickle=False) as d:
                im = np.asarray(d["image"], dtype=np.float64)
            res = find_atoms(im, return_meta=True)
            xy, conf = res["xy"], res["conf"]
            ic = float(np.median(conf)) if len(conf) else 0.0
            if len(xy) == 0:
                wr.writerow([r["image_id"], "", "", "", f"{ic:.6f}"])
            else:
                for j in range(len(xy)):
                    wr.writerow([r["image_id"], f"{xy[j, 0]:.4f}", f"{xy[j, 1]:.4f}",
                                 f"{float(conf[j]):.4f}", f"{ic:.6f}"])
            if verbose and (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(rows)} images ({time.time() - t0:.1f} s)", flush=True)
    print(f"wrote {out} ({len(rows)} images, {time.time() - t0:.1f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="classical_v3 fallback column detector (NumPy/SciPy only).")
    ap.add_argument("--data-dir", required=True, help="prepared dataset dir (manifest.csv + images/)")
    ap.add_argument("--split", default="test", help="manifest split filter (test, validation; empty = all)")
    ap.add_argument("--image-ids", default="", help="optional comma-separated subset of image_id")
    ap.add_argument("--out", required=True, help="output predictions CSV")
    ap.add_argument("--noise-mode", default=None, choices=["dog16", "hp1"])
    ap.add_argument("--z-min", type=float, default=None)
    ap.add_argument("--rho", type=float, default=None)
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--refine-sigma", type=float, default=None)
    ap.add_argument("--refine-iters", type=int, default=None)
    args = ap.parse_args()
    override = {}
    for k in ("noise_mode", "z_min", "rho", "sigma", "refine_sigma", "refine_iters"):
        v = getattr(args, k)
        if v is not None:
            override[k] = v
    if override:
        DEFAULTS.update(override)
    ids = [s.strip() for s in args.image_ids.split(",") if s.strip()] or None
    predict_dataset(args.data_dir, args.split, image_ids=ids, out=args.out)


if __name__ == "__main__":
    main()
