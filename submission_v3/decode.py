"""Heatmap decoding: peak finding, disk NMS, weighted-centroid subpixel, dihedral TTA."""
import numpy as np
from scipy.ndimage import maximum_filter


def disk_footprint(radius):
    r = int(np.floor(radius + 1e-9))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= radius * radius + 1e-9


def disk_offsets(radius):
    r = int(np.floor(radius + 1e-9))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    m = (xx * xx + yy * yy) <= radius * radius + 1e-9
    return yy[m], xx[m]


def _weighted_centroid(h, rows, cols, radius=1.5, iters=2, mode="heat"):
    """Iterated weighted centroid around integer peaks (rows, cols).

    mode 'heat': weights = max(h,0) in the disk; 'gauss': also * Gaussian window.
    Position clamped to stay within radius of the integer peak.
    """
    hh, ww = h.shape
    oy, ox = disk_offsets(radius)
    pos = np.column_stack([cols.astype(np.float64), rows.astype(np.float64)])
    peak = pos.copy()
    s2 = (0.6 * radius) ** 2
    for _ in range(iters):
        cy = np.clip(np.round(pos[:, 1]).astype(int), 0, hh - 1)
        cx = np.clip(np.round(pos[:, 0]).astype(int), 0, ww - 1)
        yy = np.clip(cy[:, None] + oy[None, :], 0, hh - 1)
        xx = np.clip(cx[:, None] + ox[None, :], 0, ww - 1)
        patch = np.maximum(h[yy, xx], 0.0).astype(np.float64)
        if mode == "gauss":
            d2 = (xx - pos[:, 0:1]) ** 2 + (yy - pos[:, 1:2]) ** 2
            patch = patch * np.exp(-d2 / (2 * s2))
        tot = patch.sum(axis=1)
        ok = tot > 1e-12
        nx = np.where(ok, (patch * xx).sum(axis=1) / np.where(ok, tot, 1.0), pos[:, 0])
        ny = np.where(ok, (patch * yy).sum(axis=1) / np.where(ok, tot, 1.0), pos[:, 1])
        new = np.column_stack([nx, ny])
        # clamp within radius of integer peak
        d = new - peak
        dist = np.hypot(d[:, 0], d[:, 1])
        scale = np.where(dist > radius, radius / np.maximum(dist, 1e-12), 1.0)
        pos = peak + d * scale[:, None]
    pos[:, 0] = np.clip(pos[:, 0], 0.0, ww - 1.0)
    pos[:, 1] = np.clip(pos[:, 1], 0.0, hh - 1.0)
    return pos


def decode_heatmap(h, th=0.3, nms_radius=2.5, refine=True, refine_radius=1.5,
                   refine_iters=2, refine_mode="heat", return_conf=True):
    """Decode a heatmap (H,W) in [0,1] into (N,2) xy (col,row) points.

    Candidates: h == maximum_filter(h, disk(nms_radius)) & h > th.
    Tie-broken by greedy disk NMS (descending h) so plateaus cannot duplicate.
    Confidence = heatmap value at integer peak.
    """
    h = np.asarray(h, dtype=np.float32)
    fp = disk_footprint(nms_radius)
    is_max = h == maximum_filter(h, footprint=fp, mode="nearest")
    cand = is_max & (h > th)
    rows, cols = np.nonzero(cand)
    if len(rows) == 0:
        xy = np.zeros((0, 2), dtype=np.float64)
        conf = np.zeros((0,), dtype=np.float32)
        return (xy, conf) if return_conf else xy
    vals = h[rows, cols]
    order = np.lexsort((cols, rows, -vals))
    rows, cols, vals = rows[order], cols[order], vals[order]
    pts = np.column_stack([cols, rows]).astype(np.float64)
    kept = []
    taken = np.zeros(len(rows), dtype=bool)
    r2 = nms_radius * nms_radius
    for i in range(len(rows)):
        if taken[i]:
            continue
        kept.append(i)
        d2 = ((pts[i + 1:] - pts[i]) ** 2).sum(axis=1)
        taken[i + 1:] |= d2 < r2 - 1e-9
    kept = np.array(kept, dtype=int)
    rows, cols, vals = rows[kept], cols[kept], vals[kept]
    if refine:
        xy = _weighted_centroid(h, rows, cols, radius=refine_radius, iters=refine_iters, mode=refine_mode)
    else:
        xy = np.column_stack([cols, rows]).astype(np.float64)
    conf = vals.astype(np.float32)
    return (xy, conf) if return_conf else xy


# ---------------- dihedral TTA ----------------
_DIHEDRAL = [(k, f) for k in range(4) for f in (False, True)]  # 8 transforms


def _apply_dihedral(arr, k, flip):
    out = np.rot90(arr, k, axes=(-2, -1))
    if flip:
        out = np.flip(out, axis=-1)
    return np.ascontiguousarray(out)


def _apply_inverse_dihedral(arr, k, flip):
    out = np.flip(arr, axis=-1) if flip else arr
    return np.ascontiguousarray(np.rot90(out, (-k) % 4, axes=(-2, -1)))


def tta_transforms(tta):
    """Normalise TTA spec: False/0/1 -> identity; True/8 -> 8 dihedral; 4 -> C4 rotations."""
    if not tta:
        return [(0, False)]
    if tta is True:
        return list(_DIHEDRAL)
    n = int(tta)
    if n <= 1:
        return [(0, False)]
    if n == 4:
        return list(_DIHEDRAL[:4])  # pure rotations (k=0..3, no flip)
    return list(_DIHEDRAL[:min(n, 8)])


def predict_heatmaps(model, images, indices=None, batch=32, tta=False, use_amp=False):
    """Run model on scaled images (N,H,W) float32 -> heatmaps (N,H,W) float32.

    tta: False/0 (none), 4 (four rotations), 8/True (full dihedral group).
    """
    import torch
    was_training = model.training
    model.eval()
    if indices is None:
        indices = np.arange(len(images))
    indices = np.asarray(indices)
    h, w = images.shape[-2:]
    out = np.zeros((len(indices), h, w), dtype=np.float32)
    transforms = tta_transforms(tta)
    with torch.no_grad():
        for s in range(0, len(indices), batch):
            idx = indices[s:s + batch]
            acc = np.zeros((len(idx), h, w), dtype=np.float32)
            for k, flip in transforms:
                arr = np.stack([_apply_dihedral(images[i], k, flip) for i in idx]).astype(np.float32)[:, None]
                x = torch.from_numpy(np.ascontiguousarray(arr))
                pred = model(x).numpy()[:, 0]
                pred = np.stack([_apply_inverse_dihedral(p, k, flip) for p in pred])
                acc += pred
            acc /= len(transforms)
            out[s:s + len(idx)] = acc
    if was_training:
        model.train()
    return out


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(0)
    h = np.zeros((128, 128), np.float32)
    true = np.array([[30.3, 40.7], [60.0, 80.5], [90.2, 20.1]])
    yy, xx = np.mgrid[:128, :128]
    for x, y in true:
        h = np.maximum(h, np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 2.0).astype(np.float32))
    xy, conf = decode_heatmap(h, th=0.3)
    print("decoded:\n", np.round(xy, 2), "conf", np.round(conf, 3))
    print("abs err", np.round(np.abs(xy - true), 3))
    t0 = time.time()
    for _ in range(100):
        decode_heatmap(h, th=0.3)
    print("decode ms/img", round((time.time() - t0) * 10, 2))
