# -*- coding: utf-8 -*-
"""Frozen heatmap-CNN ensemble detector for challenge 1.18 (v3).

Deterministic, full-image inference only (no ground truth, no metadata, no scan-id
heuristics).  Equal-weight mean of three TinyUNet (base 8, depth 2; 29,481 params)
heatmaps, 4-rotation TTA, threshold 0.35, disk NMS radius 2.5 px, iterated
weighted-centroid refinement on the heatmap (radius 2.5, 2 iterations).

Checkpoints (MD5s in README.md and NOTICE_ATTRIBUTION.md):
  models/arch_unet8d2_a_latest_step6000.pt  trained on the ParticleLocSeg training archive
  models/ft_unet8d2_a_best_step601.pt       fine-tuned from arch best.pt on validation-80 scenes
  models/unet8d2_a_best_step1738.pt         validation-80 only run (paused at step 1738)

Optional external training data: ParticleLocSeg training archive (Zenodo 10887716,
CC BY 4.0, MD5 475a89a994b175cf422228c4970fd1f2).  See NOTICE_ATTRIBUTION.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter  # noqa: F401  (used by decode)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import decode as DEC  # noqa: E402
from model import build_model  # noqa: E402

MODEL_FILES = [
    "models/arch_unet8d2_a_latest_step6000.pt",
    "models/ft_unet8d2_a_best_step601.pt",
    "models/unet8d2_a_best_step1738.pt",
]
DET_CFG = dict(tta=4, th=0.35, nms_radius=2.5, refine=True, refine_radius=2.5,
               refine_iters=2, refine_mode="heat")
HM_NAMES = [
    "hm_n", "hm_log_n", "hm_conf_mean", "hm_conf_med", "hm_conf_q10", "hm_conf_q25",
    "hm_conf_q75", "hm_conf_min", "hm_conf_max", "hm_conf_std", "hm_conf_cv",
    "hm_frac_lt40", "hm_frac_lt45", "hm_frac_lt50", "hm_frac_lt60",
    "hm_border_frac", "hm_nn_med", "hm_nn_q10", "hm_nn_cv",
]
Q_NAMES = ["q_frac_zero", "q_log_uniq", "q_frac_at_min", "q_frac_at_max"]
CROSS_NAMES = ["hm_count_ratio"]

_models = None


def scale_image(im, floor_frac=0.05, lo_pct=1.0, hi_pct=99.0):
    """1-99 percentile scaling; span floored at floor_frac * full dynamic range."""
    im = np.asarray(im, dtype=np.float32)
    lo, hi = np.percentile(im, [lo_pct, hi_pct])
    full = float(im.max() - im.min())
    span = max(float(hi - lo), float(floor_frac) * full, 1e-8)
    return (im - lo) / span


def load_ckpt_model(path, threads=2):
    import torch
    torch.set_num_threads(threads)
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    mcfg = {"arch": cfg.get("arch", "fcn")}
    if mcfg["arch"] == "fcn":
        mcfg.update({"channels": cfg.get("channels", 16),
                     "dilations": cfg.get("dilations", [1, 2, 2, 1, 2, 2]),
                     "residual": bool(cfg.get("residual", False))})
    else:
        mcfg.update({"base": cfg.get("base", 12), "depth": cfg.get("depth", 2)})
    model = build_model(mcfg)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck, mcfg


def load_models(threads=2):
    global _models
    if _models is None:
        _models = [load_ckpt_model(HERE / fn, threads=threads) for fn in MODEL_FILES]
    return _models


def _hm_stats(xy, conf):
    """Per-image stats of decoded peaks, computed on the same rounding as the
    frozen prediction CSVs (x,y 4 decimals; confidence 5 decimals)."""
    x = np.round(np.asarray(xy, dtype=float)[:, 0], 4)
    y = np.round(np.asarray(xy, dtype=float)[:, 1], 4)
    c = np.round(np.asarray(conf, dtype=float), 5)
    n = len(c)
    if n == 0:
        return [0.0] * len(HM_NAMES)
    mean = float(c.mean()); std = float(c.std())
    q10, q25, med, q75 = [float(v) for v in np.percentile(c, [10, 25, 50, 75])]
    border = np.minimum(np.minimum(x, y), np.minimum(127.0 - x, 127.0 - y))
    if n >= 2:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)
        nn = d[:, 1]
        nn_med = float(np.median(nn)); nn_q10 = float(np.percentile(nn, 10))
        nn_cv = float(nn.std() / (nn.mean() + 1e-9))
    else:
        nn_med = 9.9; nn_q10 = 9.9; nn_cv = 0.0
    return [
        float(n), float(np.log1p(n)), mean, med, q10, q25, q75, float(c.min()), float(c.max()),
        std, float(std / (mean + 1e-9)),
        float((c < 0.40).mean()), float((c < 0.45).mean()), float((c < 0.50).mean()),
        float((c < 0.60).mean()), float((border <= 3.0).mean()), nn_med, nn_q10, nn_cv,
    ]


def q_features(image):
    """Raw-pixel quantisation statistics (float32, as stored in the .npz files)."""
    im = np.asarray(image, dtype=np.float32)
    mn = float(im.min()); mx = float(im.max())
    nu = int(np.unique(im).size)
    return [float((im == 0).mean()), float(np.log1p(nu)),
            float((im == mn).mean()), float((im == mx).mean())]


def detect(image, return_heatmap=False, threads=2):
    """Run the frozen 3-model heatmap ensemble on one image and decode columns.

    image: 2-D array (H, W); expected 128x128, any finite intensity units.
    Returns dict with:
      xy                (N,2) float64 [x=column, y=row] sub-pixel positions
      confidence        (N,)   float  heatmap peak height at each decoded peak in (0.35, 1]
      image_confidence  float  mean peak height (0..1), 0 if no detections
      n_det             int
      heatmap           (H,W) float32 only if return_heatmap=True
    """
    import torch
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError(f"expected 2-D image, got shape {image.shape}")
    models = load_models(threads=threads)
    scaled = scale_image(image)
    acc = None
    with torch.no_grad():
        for model, _ck, _mcfg in models:
            hs = DEC.predict_heatmaps(model, scaled[None], np.array([0]), batch=1, tta=DET_CFG["tta"])
            acc = hs if acc is None else acc + hs
    hm = (acc / len(models))[0]
    xy, conf = DEC.decode_heatmap(
        hm, th=DET_CFG["th"], nms_radius=DET_CFG["nms_radius"], refine=DET_CFG["refine"],
        refine_radius=DET_CFG["refine_radius"], refine_iters=DET_CFG["refine_iters"],
        refine_mode=DET_CFG["refine_mode"])
    ic = float(np.mean(conf)) if len(conf) else 0.0
    out = {"xy": np.asarray(xy, dtype=float), "confidence": np.asarray(conf, dtype=float),
           "image_confidence": ic, "n_det": int(len(conf))}
    if return_heatmap:
        out["heatmap"] = hm
    return out
