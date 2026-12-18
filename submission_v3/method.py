# -*- coding: utf-8 -*-
"""Frozen submission method v3 for challenge 1.18 "Can we trust the atoms?".

Pipeline (deterministic, full-image inference only; no ground truth, no metadata,
no scan-id / file-number heuristics, no reference coordinates):

  1. Detector: equal-weight ensemble of three TinyUNet heatmap models
     (base 8, depth 2, 29,481 params each), 4-rotation TTA, threshold 0.35,
     disk NMS radius 2.5 px, iterated weighted-centroid refinement on the mean
     heatmap (radius 2.5, 2 iterations, 'heat' weights).  Per-column confidence
     is the heatmap peak height at the decoded integer peak (in (0.35, 1]),
     an uncalibrated detection-strength signal.
  2. Image reliability: ExtraTreesRegressor (150 trees, min_samples_leaf 2,
     random_state 0) fitted on the 1,152 ladder-500 validation images only, with
     scene-grouped out-of-fold model selection, to predict the heatmap detector's
     per-image F1.  Features are pixel-only and label-free:
        - 116 v4 features (features_v4.py): prominence/curvature/SNR statistics,
          local-noise & background-roughness maps, lattice/NN geometry, border
          fractions, raw-vs-Gaussian agreement, sigma (1.2/1.8) and threshold
          (0.12/0.18/0.22) stability probes, permissive raw candidates and a
          fitted-Gaussian residual map, all from the classical Gaussian finder;
        - 19 heatmap prediction statistics (peak-height quantiles/fractions,
          count, border fraction, predicted-column NN spacing);
        - 4 pixel quantisation statistics (exact-zero fraction, log unique-value
          count, fraction at min/max intensity);
        - 1 cross feature log((n_heatmap+1)/(n_classical+1)).
     The raw predicted per-image F1 is mapped through an isotonic calibration
     (63 blocks, fitted on validation out-of-fold predictions only) and clipped
     to [0, 1] (finite); this delivered image_confidence has 0 high-confidence
     failures on the 4,848 test images.

External training data (declared): the ParticleLocSeg training archive
(Zenodo 10887716, CC BY 4.0, MD5 475a89a994b175cf422228c4970fd1f2) was used to
train the archive heatmap model; model 2 was fine-tuned and model 3 trained on
ladder-500 validation-80 scenes only.  Ladder-500 test (4,848) and the 10
experimental images were never used for training, selection or calibration.
Starter code attribution: DL4EM/michack3-trustworthy-atoms (MIT) - the classical
local-maxima detector family and matching helper are adapted from the starter.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from detector_hm import CROSS_NAMES, HM_NAMES, Q_NAMES, _hm_stats, q_features  # noqa: E402
from detector_hm import detect as _detect_heatmap  # noqa: E402
from features_v4 import FEATURE_NAMES, extract_features  # noqa: E402

V5_NAMES = list(FEATURE_NAMES) + HM_NAMES + Q_NAMES + CROSS_NAMES
N_DET_IDX = FEATURE_NAMES.index("n_det")
_CONFIG_PATH = HERE / "models" / "v5_config.json"
_MODEL_PATH = HERE / "models" / "reliability_v5.joblib"

_rel = None
_cfg = None
_iso = None


def _load_reliability():
    global _rel, _cfg, _iso
    if _rel is None:
        import joblib
        if not _MODEL_PATH.exists():
            raise FileNotFoundError(f"missing frozen reliability model: {_MODEL_PATH}")
        _cfg = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
        # verify the feature layout matches the model config
        cfg_names = list(_cfg.get("all_v5_names", V5_NAMES))
        if cfg_names != V5_NAMES:
            raise RuntimeError("V5_NAMES in method.py does not match models/v5_config.json")
        rel_cfg = _cfg.get("reliability", _cfg)
        _req = rel_cfg.get("feature_names", _cfg.get("feature_names"))
        if _req is None:
            raise RuntimeError("v5_config.json has no reliability.feature_names")
        _req = list(_req)
        if _req != V5_NAMES:
            raise RuntimeError("V5_NAMES in method.py does not match models/v5_config.json feature_names")
        _rel = joblib.load(_MODEL_PATH)
        cal = rel_cfg.get("calibration") or {}
        if cal.get("kind") == "isotonic":
            _iso = (np.asarray(cal["x_thresholds"], dtype=float),
                    np.asarray(cal["y_thresholds"], dtype=float))
    return _rel, _cfg


def reliability_features(image, det=None):
    """Full v5 feature dict (pixel-only) for one image and its heatmap detections."""
    if det is None:
        det = _detect_heatmap(image)
    base = extract_features(np.asarray(image, dtype=float))
    base = np.asarray([base[k] for k in FEATURE_NAMES], dtype=float)
    hm = _hm_stats(det["xy"], det["confidence"])
    q = q_features(image)
    cross = float(np.log((hm[0] + 1.0) / (base[N_DET_IDX] + 1.0)))
    vals = list(base) + list(hm) + list(q) + [cross]
    return {k: float(v) for k, v in zip(V5_NAMES, vals)}


def reliability_score(image, det=None, features=None):
    """Frozen v5 reliability score (predicted heatmap per-image F1 in [0, 1])."""
    model, cfg = _load_reliability()
    if features is None:
        features = reliability_features(image, det=det)
    rel_cfg = cfg.get("reliability", cfg)
    sel = rel_cfg.get("feature_names", cfg.get("feature_names"))
    x = np.array([features[k] for k in sel], dtype=float).reshape(1, -1)
    if not np.isfinite(x).all():
        raise FloatingPointError("non-finite reliability feature value")
    score = float(np.clip(model.predict(x)[0], 0.0, 1.0))
    if not np.isfinite(score):
        raise FloatingPointError("non-finite reliability score")
    if _iso is not None:
        # isotonic calibration fitted on validation OOF predictions vs heatmap F1
        score = float(np.interp(score, _iso[0], _iso[1]))
    return score


def detect(image, return_details=False):
    """Run the frozen v3 method on one image.

    Parameters
    ----------
    image : 2-D array (H, W) of intensities (128x128 in the challenge data).

    Returns
    -------
    dict with
      xy                (N,2) float64 [x=column, y=row] sub-pixel column positions
      confidence        (N,)   float   per-column heatmap peak height (0.35, 1]
      image_confidence  float          v5 reliability score in [0, 1] (higher = safer)
      n_det             int
    If return_details=True, also includes peak_confidence_mean (mean peak height)
    and the feature dict.
    """
    hm = _detect_heatmap(image)
    feats = reliability_features(image, det=hm)
    score = reliability_score(image, det=hm, features=feats)
    out = {"xy": hm["xy"], "confidence": hm["confidence"], "image_confidence": float(score),
           "n_det": int(hm["n_det"])}
    if return_details:
        out["peak_confidence_mean"] = float(hm["image_confidence"])
        out["features"] = feats
    return out


def prediction_rows(image_id, result):
    """Rows in the challenge prediction-CSV contract (one row per column; an empty
    row with blank x,y,confidence if no detections)."""
    xy = np.asarray(result["xy"], dtype=float).reshape(-1, 2)
    conf = np.asarray(result["confidence"], dtype=float)
    ic = float(result["image_confidence"])
    rows = [{"image_id": image_id, "x": f"{xy[j, 0]:.4f}", "y": f"{xy[j, 1]:.4f}",
             "confidence": f"{float(conf[j]):.5f}", "image_confidence": f"{ic:.6f}"}
            for j in range(len(xy))]
    return rows or [{"image_id": image_id, "x": "", "y": "", "confidence": "",
                     "image_confidence": f"{ic:.6f}"}]


def main():
    ap = argparse.ArgumentParser(description="Run frozen submission_v3 method on prepared images.")
    ap.add_argument("--data-dir", required=True, help="prepared dataset dir (with manifest.csv and images/)")
    ap.add_argument("--split", default="", help="manifest split filter (e.g. test; empty = all rows)")
    ap.add_argument("--image-ids", default="", help="optional comma-separated subset of image_id")
    ap.add_argument("--out", required=True, help="output predictions CSV")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    with (data_dir / "manifest.csv").open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if (not args.split or r["split"] == args.split)]
    if args.image_ids:
        want = [s.strip() for s in args.image_ids.split(",") if s.strip()]
        by_id = {r["image_id"]: r for r in rows}
        rows = [by_id[i] for i in want]
    rows.sort(key=lambda r: r["image_id"])
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["image_id", "x", "y", "confidence", "image_confidence"])
        wr.writeheader()
        for r in rows:
            with np.load(data_dir / r["file"], allow_pickle=False) as d:
                image = np.asarray(d["image"], dtype=np.float32)
            res = detect(image)
            for row in prediction_rows(r["image_id"], res):
                wr.writerow(row)
    print(f"wrote {out} ({len(rows)} images)", flush=True)


if __name__ == "__main__":
    main()
