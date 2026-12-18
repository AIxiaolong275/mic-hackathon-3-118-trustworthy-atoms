# -*- coding: utf-8 -*-
"""Build the v3 visual-evidence figures for challenge 1.18 "Can we trust the atoms?".

Reads ONLY existing frozen artefacts (v3 predictions/results, reliability_test_v3.csv,
official-CLI per-image evals, v2 baseline evals, prepared images) and writes NEW files under
submission_outputs_v3/figures/ :

  fig1_example_v3.png        validation example + ensemble heatmap + references + confidence + low-trust flags
  fig2_noise_ladder_v3.png   test per-noise F1 / precision / recall / failures / error (v2 vs classical_v3 vs heatmap v3)
  fig3_reliability_v3.png    selective curves, calibration, score histogram, experimental scatter
  fig4_failure_gallery_v3.png  worst test/validation failures vs a clean noise-06 success
  fig5_experimental_v3.png   experimental per-image F1, interior vs border accuracy, border-ring illustration
  fig4_test_sparsity.csv     cached per-test-image exact-zero fraction / unique values (computed once)

Reads the frozen v3 artifacts shipped in this repository (submission_outputs_v3/), the legacy v2
per-image evaluation CSVs (legacy_v2/submission_outputs/), and prepared images under data/prepared/.
Nothing outside submission_outputs_v3/figures/ is written.

Run (from the repository root):  python scripts/make_figures_v3.py [--figs 1,2,3,4,5] [--force-sparsity]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from atoms_challenge.metrics import match_coordinates  # noqa: E402

OUT = ROOT / "submission_outputs_v3" / "figures"
DATA_L = ROOT / "data" / "prepared" / "ladder-500"
DATA_E = ROOT / "data" / "prepared" / "experimental"
PRED_TEST = ROOT / "submission_outputs_v3" / "predictions_ladder_test_v3.csv"
PRED_EXP = ROOT / "submission_outputs_v3" / "predictions_experimental_v3.csv"
EVAL_TEST = ROOT / "submission_outputs_v3" / "eval_ladder_test" / "per_image.csv"
EVAL_EXP = ROOT / "submission_outputs_v3" / "eval_experimental" / "per_image.csv"
EVAL_VAL = ROOT / "submission_outputs_v3" / "eval_validation" / "per_image.csv"
# The frozen validation prediction CSV is not shipped; when absent, the few validation images needed
# by figs 1 and 4 are re-detected deterministically with the frozen ensemble (detector_hm.detect).
PRED_VAL = ROOT / "submission_outputs_v3" / "eval_validation" / "predictions_validation_v3.csv"
PRED_V2_TEST = ROOT / "legacy_v2" / "submission_outputs" / "eval_ladder_test" / "per_image.csv"
PRED_V2_EXP = ROOT / "legacy_v2" / "submission_outputs" / "eval_experimental" / "per_image.csv"
REL_TEST = ROOT / "submission_outputs_v3" / "reliability_test_v3.csv"
REL_EXP = ROOT / "submission_outputs_v3" / "reliability_experimental_v3.csv"
RESULTS_V3 = ROOT / "submission_outputs_v3" / "results_v3.json"
CLASSICAL_SUM = ROOT / "submission_outputs_v3" / "classical_v3_ladder_test_summary.json"

DPI = 170

# Okabe-Ito-derived, colour-blind-safe categorical palette (consistent across figures)
COL = {
    "baseline": "#8c8c8c",   # v2 baseline / v3 reliability baseline (neutral grey)
    "classical": "#E69F00",  # classical_v3 fallback / v4-E frozen (orange)
    "heatmap": "#0072B2",    # heatmap v3 / v5 delivered (blue)
    "v3rel": "#8c8c8c",
    "v4E": "#E69F00",
    "v5": "#0072B2",
    "fail": "#D55E00",       # failures (vermillion)
    "ref": "#7CFC00",        # reference columns overlay (lime, as in v2 fig3)
    "pred": "#FF3CFF",       # v3 predictions overlay (magenta, as in v2 fig3)
    "fp": "#FF3B30",         # false positives (bright red)
    "flag": "#FF3B30",       # low-trust column rings (bright red)
    "ring": "#FFD700",       # border-ring geometry (gold)
    "ink": "#222222",
    "muted": "#666666",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#555555",
    "axes.linewidth": 0.8,
    "axes.labelcolor": COL["ink"],
    "text.color": COL["ink"],
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "grid.color": "#cccccc",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.6,
    "savefig.dpi": DPI,
    "figure.dpi": 110,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


# ----------------------------------------------------------------------------- helpers
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prf(tp, fp, fn):
    tp, fp, fn = float(tp), float(fp), float(fn)
    p = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    return p, r, f1


def border_dist(xy, w=128, h=128):
    xy = np.asarray(xy, float).reshape(-1, 2)
    if len(xy) == 0:
        return np.zeros(0)
    return np.minimum.reduce([xy[:, 0], xy[:, 1], (w - 1) - xy[:, 0], (h - 1) - xy[:, 1]])


def disp_scale(im, lo_pct=1.0, hi_pct=99.0):
    lo, hi = np.percentile(im, [lo_pct, hi_pct])
    if hi <= lo:
        lo, hi = float(np.min(im)), float(np.max(im))
    return np.clip((im - lo) / max(float(hi - lo), 1e-12), 0.0, 1.0)


def show_image(ax, disp, w=128, h=128):
    ax.imshow(disp, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")


def load_preds_for(fn, ids):
    """Stream a prediction CSV and return {image_id: (N,2) array} for the requested ids."""
    want = set(ids)
    out = {i: [] for i in want}
    with open(fn, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            iid = r["image_id"]
            if iid in want and r["x"] != "":
                out[iid].append((float(r["x"]), float(r["y"])))
    return {k: np.asarray(v, float).reshape(-1, 2) for k, v in out.items()}


def load_all_exp_preds(fn):
    out = defaultdict(list)
    with open(fn, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["x"] != "":
                out[r["image_id"]].append((float(r["x"]), float(r["y"])))
    return {k: np.asarray(v, float).reshape(-1, 2) for k, v in out.items()}


def load_exp_refs():
    refs = {}
    for r in read_csv(DATA_E / "manifest.csv"):
        with np.load(DATA_E / r["file"], allow_pickle=False) as d:
            refs[r["image_id"]] = np.asarray(d["xy"], float)
    return refs


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")


# ----------------------------------------------------------------------------- fig 1
FIG1_ID = "particlelocseg-ladder-00092-noise-06"
FIG1_CONF_FLAG = 0.55     # per-column peak height below this -> lower-trust
FIG1_BORDER_FLAG = 3.0    # within 3 px of the frame -> lower-trust


def make_fig1():
    print("fig1 ...")
    if str(ROOT / "submission_v3") not in sys.path:
        sys.path.insert(0, str(ROOT / "submission_v3"))
    import detector_hm as DH

    with np.load(DATA_L / "images" / f"{FIG1_ID}.npz", allow_pickle=False) as d:
        image = np.asarray(d["image"], dtype=np.float32)
        ref = np.asarray(d["xy"], float)
    h, w = image.shape
    t0 = time.time()
    det = DH.detect(image, return_heatmap=True, threads=2)
    xy, conf, hm = det["xy"], np.asarray(det["confidence"], float), np.asarray(det["heatmap"], float)
    print(f"  detector_hm.detect({FIG1_ID}) -> {det['n_det']} cols in {time.time() - t0:.1f} s")

    ev = {r["image_id"]: r for r in read_csv(EVAL_VAL)}
    r = ev[FIG1_ID]
    f1 = float(r["f1"]); err = float(r["mean_error_px"]); ic = float(r["image_confidence"])

    if PRED_VAL.exists():
        # consistency with frozen validation predictions (should agree to CSV rounding)
        frozen = load_preds_for(PRED_VAL, [FIG1_ID])[FIG1_ID]
        assert len(frozen) == len(xy), (len(frozen), len(xy))
        from scipy.spatial import cKDTree
        d_nn, idx_nn = cKDTree(frozen).query(xy)
        assert d_nn.max() < 1e-3, d_nn.max()

    disp = disp_scale(image)
    bd = border_dist(xy, w, h)
    flag_low = conf < FIG1_CONF_FLAG
    flag_border = bd <= FIG1_BORDER_FLAG
    flagged = flag_low | flag_border
    print(f"  flagged={int(flagged.sum())} (low conf {int(flag_low.sum())}, border {int(flag_border.sum())})")

    fig, axes = plt.subplots(1, 5, figsize=(19.6, 5.4), constrained_layout=True)

    # (a) original
    ax = axes[0]
    show_image(ax, disp, w, h)
    ax.set_title("(a) original image\n1–99% display scale")

    # (b) ensemble heatmap
    ax = axes[1]
    im = ax.imshow(hm, cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.contour(hm, levels=[DH.DET_CFG["th"]], colors="white", linewidths=0.7, alpha=0.75)
    ax.set_xlim(-0.5, w - 0.5); ax.set_ylim(h - 0.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    ax.set_title("(b) v3 ensemble heatmap\nmean of 3 TinyUNet, 4× rotation TTA")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[0.0, 0.35, 0.7, 1.0])
    cb.set_label("heatmap value\n(white contour = 0.35 threshold)", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    # (c) reference columns
    ax = axes[2]
    show_image(ax, disp, w, h)
    ax.scatter(ref[:, 0], ref[:, 1], s=78, facecolors="none", edgecolors=COL["ref"], lw=0.95, zorder=3)
    ax.set_title(f"(c) reference columns\n(n={len(ref)}; lime rings)")

    # (d) predictions colored by per-column confidence
    ax = axes[3]
    show_image(ax, disp, w, h)
    sc = ax.scatter(xy[:, 0], xy[:, 1], s=24, c=conf, cmap="viridis", vmin=0.35, vmax=1.0,
                    edgecolors="none", zorder=3)
    ax.set_title(f"(d) v3 predictions colored by\nper-column confidence (n={len(xy)})")
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03, ticks=[0.4, 0.6, 0.8, 1.0])
    cb.set_label("per-column confidence\n(heatmap peak height; uncalibrated)", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    # (e) reliability / lower-trust flags
    ax = axes[4]
    show_image(ax, disp, w, h)
    ax.add_patch(Rectangle((FIG1_BORDER_FLAG, FIG1_BORDER_FLAG), (w - 1) - 2 * FIG1_BORDER_FLAG,
                           (h - 1) - 2 * FIG1_BORDER_FLAG, fill=False, ec=COL["ring"], ls=":", lw=1.2, zorder=2))
    ax.scatter(xy[~flagged, 0], xy[~flagged, 1], s=16, c="#7FE7FF", edgecolors="none", zorder=3)
    ax.scatter(xy[flagged, 0], xy[flagged, 1], s=180, facecolors="none", edgecolors=COL["flag"], lw=1.6, zorder=4,
               clip_on=False)
    # annotate the flagged columns
    label_offsets = {}
    for i in np.where(flagged)[0]:
        if xy[i, 1] > 116 and xy[i, 0] > 25:   # bottom edge
            label_offsets[i] = (8, 16, "left")
        elif xy[i, 0] < 6:                     # left edge
            label_offsets[i] = (14, 8, "left")
        else:
            label_offsets[i] = (-10, -13, "right")
    for i in np.where(flagged)[0]:
        parts = []
        if flag_low[i]:
            parts.append(f"conf {conf[i]:.2f}")
        if flag_border[i]:
            parts.append(f"edge {bd[i]:.1f} px")
        dx, dy, ha = label_offsets[i]
        ax.annotate(" · ".join(parts), xy=(xy[i, 0], xy[i, 1]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7, ha=ha, color="white", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.18", fc="black", ec="none", alpha=0.62))
    ax.set_title(f"(e) lower-trust flags (red rings, n={int(flagged.sum())}):\nconf < {FIG1_CONF_FLAG:.2f} or ≤ {FIG1_BORDER_FLAG:.0f} px from edge")
    handles = [
        Line2D([0], [0], marker="o", ls="none", markerfacecolor="none", markeredgecolor=COL["ref"], mew=1.3, ms=8, label="reference column"),
        Line2D([0], [0], marker="o", ls="none", markerfacecolor="#7FE7FF", markeredgecolor="none", ms=5, label="v3 prediction (colored by confidence in d)"),
        Line2D([0], [0], marker="o", ls="none", markerfacecolor="none", markeredgecolor=COL["flag"], mew=1.6, ms=9, label="lower-trust flag (red ring)"),
        Line2D([0], [0], color=COL["ring"], ls=":", lw=1.4, label=f"{FIG1_BORDER_FLAG:.0f} px border ring"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=8.5, frameon=False)

    fig.suptitle(
        f"Validation example {FIG1_ID.replace('particlelocseg-', '')} (noise-06): F1 = {f1:.3f} · matched error {err:.2f} px · "
        f"image confidence = {ic:.3f} (v5, delivered) — a hard but non-failure scene",
        fontsize=11.5,
    )
    save(fig, "fig1_example_v3.png")
    return {"image_id": FIG1_ID, "n_ref": int(len(ref)), "n_det": int(len(xy)), "f1": f1, "err": err,
            "image_confidence": ic, "n_flagged": int(flagged.sum()), "n_low": int(flag_low.sum()),
            "n_border": int(flag_border.sum())}


# ----------------------------------------------------------------------------- fig 2
def make_fig2():
    print("fig2 ...")
    res = load_json(RESULTS_V3)
    tp = res["test_per_noise"]
    levels = [f"noise-{i:02d}" for i in range(12)]
    x = np.arange(12)

    base_rows = read_csv(PRED_V2_TEST)
    hm_rows = read_csv(EVAL_TEST)
    v2 = {l: dict(tp=0, fp=0, fn=0, fail=0, n=0) for l in levels}
    v3 = {l: dict(tp=0, fp=0, fn=0, fail=0, n=0) for l in levels}
    for rows, d in ((base_rows, v2), (hm_rows, v3)):
        for r in rows:
            b = d[r["noise_level"]]
            b["tp"] += int(r["tp"]); b["fp"] += int(r["fp"]); b["fn"] += int(r["fn"]); b["n"] += 1
            b["fail"] += float(r["f1"]) < 0.8
    cl_sum = load_json(CLASSICAL_SUM)["per_noise"]
    for a, b, t in zip(levels, [f"{i}" for i in range(12)], tp):
        assert v2[a]["n"] == 404 and v3[a]["n"] == 404 and t["n"] == 404
        assert abs(prf(v2[a]["tp"], v2[a]["fp"], v2[a]["fn"])[2] - t["baseline"]["f1"]) < 1e-4
        assert v2[a]["fail"] == t["baseline"]["fail"]
        assert abs(prf(v3[a]["tp"], v3[a]["fp"], v3[a]["fn"])[2] - t["heatmap_v3"]["f1"]) < 1e-4
        assert v3[a]["fail"] == t["heatmap_v3"]["fail"]
        assert abs(cl_sum[b]["f1"] - t["classical_v3"]["f1"]) < 1e-4

    # assemble series
    S = {"baseline": dict(f1=[], p=[], r=[], fail=[], err=[]),
         "classical": dict(f1=[], p=[], r=[], fail=[], err=[]),
         "heatmap": dict(f1=[], p=[], r=[], fail=[], err=[])}
    for a, b, t, i in zip(levels, [f"{i}" for i in range(12)], tp, x):
        p, r_, f_ = prf(v2[a]["tp"], v2[a]["fp"], v2[a]["fn"])
        S["baseline"]["p"].append(p); S["baseline"]["r"].append(r_); S["baseline"]["f1"].append(f_)
        S["baseline"]["fail"].append(v2[a]["fail"]); S["baseline"]["err"].append(t["baseline"]["err"])
        S["classical"]["p"].append(cl_sum[b]["precision"]); S["classical"]["r"].append(cl_sum[b]["recall"])
        S["classical"]["f1"].append(cl_sum[b]["f1"]); S["classical"]["fail"].append(cl_sum[b]["faile"])
        S["classical"]["err"].append(t["classical_v3"]["err"])
        p, r_, f_ = prf(v3[a]["tp"], v3[a]["fp"], v3[a]["fn"])
        S["heatmap"]["p"].append(p); S["heatmap"]["r"].append(r_); S["heatmap"]["f1"].append(f_)
        S["heatmap"]["fail"].append(v3[a]["fail"]); S["heatmap"]["err"].append(t["heatmap_v3"]["err"])

    for k in S:
        for m in S[k]:
            S[k][m] = np.asarray(S[k][m], float)

    xt = [f"n{i:02d}" for i in range(12)]
    styles = {
        "baseline": dict(color=COL["baseline"], marker="s", ls="--", lw=1.7, ms=4.5,
                         label="v2 baseline (Gaussian σ=1.5, md 2, th 0.15)"),
        "classical": dict(color=COL["classical"], marker="^", ls="-", lw=1.8, ms=5.0,
                          label="classical_v3 fallback (numpy+scipy)"),
        "heatmap": dict(color=COL["heatmap"], marker="o", ls="-", lw=2.4, ms=5.5,
                        label="heatmap v3 ensemble (frozen)"),
    }
    order = ["baseline", "classical", "heatmap"]

    fig, ax = plt.subplots(2, 2, figsize=(15.8, 9.0), constrained_layout=True)

    # (a) F1
    a = ax[0, 0]
    for k in order:
        a.plot(x, S[k]["f1"], zorder=3, **styles[k])
    a.set_xticks(x); a.set_xticklabels(xt)
    a.set_ylim(0.90, 1.002)
    a.set_xlim(-0.4, 11.4)
    a.set_xlabel("noise level (n00 = cleanest → n11 = noisiest)")
    a.set_ylabel("pooled F1 (404 test images per level)")
    a.set_title("(a) Pooled F1 by noise level — ladder-500 test split (4,848 images)")
    a.grid(axis="y")
    a.legend(loc="lower left", fontsize=8)
    a.annotate(f"v3 − baseline at n11: {S['heatmap']['f1'][11] - S['baseline']['f1'][11]:+.3f}\n"
               f"v3 − baseline at n00: {S['heatmap']['f1'][0] - S['baseline']['f1'][0]:+.3f}",
               xy=(0.97, 0.97), xycoords="axes fraction", ha="right", va="top", fontsize=8,
               bbox=dict(boxstyle="round,pad=0.3", fc="#f4f8fc", ec="#b8d4ea", lw=0.7))

    # (b) precision / recall
    a = ax[0, 1]
    for k in order:
        a.plot(x, S[k]["p"], color=styles[k]["color"], ls="-", lw=1.8, marker=styles[k]["marker"], ms=4, zorder=3)
        a.plot(x, S[k]["r"], color=styles[k]["color"], ls="--", lw=1.5, marker=styles[k]["marker"], ms=3.4,
               mfc="white", zorder=2)
    a.set_xticks(x); a.set_xticklabels(xt)
    a.set_ylim(0.895, 1.003)
    a.set_xlim(-0.4, 11.4)
    a.set_xlabel("noise level")
    a.set_ylabel("precision (solid) / recall (dashed)")
    a.set_title("(b) Precision (solid) and recall (dashed) by noise level (test)")
    a.grid(axis="y")
    handles = [Line2D([0], [0], color=styles[k]["color"], lw=2.2, marker=styles[k]["marker"], ms=4.5,
                      label=styles[k]["label"].split(" (")[0]) for k in order]
    a.legend(handles=handles, loc="lower left", fontsize=8)

    # (c) failures per noise
    a = ax[1, 0]
    wbar = 0.27
    cols = {"baseline": COL["baseline"], "classical": COL["classical"], "heatmap": COL["heatmap"]}
    for j, k in enumerate(order):
        pos = x + (j - 1) * wbar
        a.bar(pos, S[k]["fail"], width=wbar, color=cols[k], edgecolor="white", linewidth=0.6,
              label=f"{styles[k]['label'].split(' (')[0]} — total {int(S[k]['fail'].sum())}")
        for xi, v in zip(pos, S[k]["fail"]):
            if v > 0:
                a.text(xi, v + 0.6, f"{int(v)}", ha="center", va="bottom", fontsize=7)
    a.set_xticks(x); a.set_xticklabels(xt)
    a.set_ylim(0, 40)
    a.set_xlim(-0.5, 11.5)
    a.set_xlabel("noise level")
    a.set_ylabel("failed images (F1 < 0.8)")
    a.set_title("(c) Failures by noise level (of 404 images each; 4,848 test total)")
    a.grid(axis="y")
    a.legend(loc="upper left", fontsize=8)

    # (d) mean matched error
    a = ax[1, 1]
    pooled_err = {"baseline": 0.407826, "classical": 0.373641, "heatmap": 0.278338}
    for k in order:
        a.plot(x, S[k]["err"], zorder=3,
               color=styles[k]["color"], marker=styles[k]["marker"], ls=styles[k]["ls"],
               lw=styles[k]["lw"], ms=styles[k]["ms"],
               label=f"{styles[k]['label'].split(' (')[0]} — pooled {pooled_err[k]:.3f} px")
    a.set_xticks(x); a.set_xticklabels(xt)
    a.set_ylim(0.08, 0.78)
    a.set_xlim(-0.4, 11.4)
    a.set_xlabel("noise level")
    a.set_ylabel("mean matched error (px)")
    a.set_title("(d) Localization error by noise level (mean of per-image matched errors)")
    a.grid(axis="y")
    a.legend(loc="upper left", fontsize=8)

    fig.suptitle("Noise ladder on the ladder-500 test split: frozen heatmap v3 vs v2 baseline vs classical_v3 fallback",
                 fontsize=11.8)
    save(fig, "fig2_noise_ladder_v3.png")

    return {
        "f1": {k: [round(float(v), 5) for v in S[k]["f1"]] for k in order},
        "fail": {k: [int(v) for v in S[k]["fail"]] for k in order},
        "fail_totals": {k: int(S[k]["fail"].sum()) for k in order},
        "err": {k: [round(float(v), 5) for v in S[k]["err"]] for k in order},
        "p_n11": {k: round(float(S[k]["p"][11]), 5) for k in order},
        "r_n11": {k: round(float(S[k]["r"][11]), 5) for k in order},
    }


# ----------------------------------------------------------------------------- fig 3
def _selective_curve(scores, f1, ids):
    """Official-style selective curve: sort by (-score, image_id), accept top ceil(N*c)."""
    order = np.lexsort((np.asarray(ids), -np.asarray(scores, float)))
    n = np.arange(1, len(order) + 1)
    fails = (np.asarray(f1, float)[order] < 0.8).astype(int)
    cum_fail = np.cumsum(fails)
    cum_f1 = np.cumsum(np.asarray(f1, float)[order])
    cov = n / len(order)
    return dict(order=order, cov=cov, fail_rate=100.0 * cum_fail / n, mean_f1=cum_f1 / n,
                cum_fail=cum_fail, first_fail_idx=int(np.argmax(fails > 0)) if fails.any() else None,
                n=len(order))


def _mark_at(curve, c):
    n = int(np.ceil(curve["n"] * c))
    n = min(max(n, 1), curve["n"])
    return curve["cov"][n - 1], curve["fail_rate"][n - 1], curve["mean_f1"][n - 1]


def make_fig3():
    print("fig3 ...")
    res = load_json(RESULTS_V3)
    rows = read_csv(REL_TEST)
    ids = np.array([r["image_id"] for r in rows])
    f1 = np.array([float(r["f1_hm"]) for r in rows])
    scores = {
        "v3": np.array([float(r["score_v3"]) for r in rows]),
        "v4E": np.array([float(r["score_v4E"]) for r in rows]),
        "v5": np.array([float(r["score_v5_cal"]) for r in rows]),
    }
    labels = {
        "v3": "v3 baseline (19 features)",
        "v4E": "v4-E frozen (trained on classical-E F1)",
        "v5": "v5 calibrated (delivered)",
    }
    cols = {"v3": COL["v3rel"], "v4E": COL["v4E"], "v5": COL["v5"]}
    curves = {k: _selective_curve(scores[k], f1, ids) for k in scores}
    cal = res["reliability"]["delivered_score_test_calibration"]

    # cross-check against results_v3 per_model_detail
    pm = res["reliability"]["per_model_detail"]
    for k, key in (("v3", "v3_baseline"), ("v4E", "v4E_frozen"), ("v5", "v5_calibrated_delivered")):
        for s in pm[key]["selective"]:
            c = s["cov"]
            _, fr, mf = _mark_at(curves[k], c)
            assert abs(fr - 100 * s["fail_rate"]) < 0.04, (k, c, fr, s["fail_rate"])
            assert abs(mf - s["mean_f1"]) < 5e-4, (k, c, mf, s["mean_f1"])
    print("  selective curves match results_v3 per_model_detail")

    # experimental: calibrated score (delivered), n=10
    erows = read_csv(REL_EXP)
    ex_x = np.array([float(r["score_v5_cal"]) for r in erows])
    ex_y = np.array([float(r["f1_hm"]) for r in erows])
    ex_ids = [r["image_id"].split("-")[-2][-2:] for r in erows]
    from scipy.stats import spearmanr, rankdata
    rho_ex, p_ex = spearmanr(ex_x, ex_y)
    # Fisher 95% CI for the calibrated rho
    z = np.arctanh(rho_ex); se = 1.0 / np.sqrt(len(ex_x) - 3); zc = 1.959963984540054
    ci_lo, ci_hi = float(np.tanh(z - zc * se)), float(np.tanh(z + zc * se))
    # permutation p (two-sided, 100k perms, seed 0) for the calibrated rho
    rx = rankdata(ex_x); ry = rankdata(ex_y)
    rx = (rx - rx.mean()) / np.sqrt(((rx - rx.mean()) ** 2).sum())
    ry = (ry - ry.mean()) / np.sqrt(((ry - ry.mean()) ** 2).sum())
    rng = np.random.default_rng(0); nperm = 100000
    perm = np.argsort(rng.random((nperm, len(ry))), axis=1)
    p_perm = float((np.sum(np.abs(ry[perm] @ rx) >= abs(rho_ex) - 1e-12) + 1) / (nperm + 1))
    exp_info = res["reliability"]["v5_exp"]
    print(f"  exp calibrated: rho={rho_ex:.4f} p_asym={p_ex:.4f} p_perm={p_perm:.4f} CI=[{ci_lo:.3f},{ci_hi:.3f}]")
    assert abs(rho_ex - 0.2531) < 1e-3, rho_ex

    fig = plt.figure(figsize=(15.8, 10.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.96])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1:])
    covs_mark = [0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    markers = {"v3": "o", "v4E": "s", "v5": "D"}
    zorder = {"v3": 3, "v4E": 4, "v5": 5}

    # (a) selective failure rate
    a = ax_a
    for k in ("v3", "v4E", "v5"):
        cv = curves[k]
        m = cv["cov"] >= 0.05
        a.plot(cv["cov"][m], cv["fail_rate"][m], color=cols[k], lw=2.2 if k == "v5" else 1.7,
               label=labels[k], zorder=zorder[k])
        mx = [_mark_at(cv, c)[0] for c in covs_mark]
        my = [_mark_at(cv, c)[1] for c in covs_mark]
        a.plot(mx, my, ls="none", marker=markers[k], ms=6 if k == "v5" else 5,
               mfc="white", mec=cols[k], mew=1.4, zorder=zorder[k] + 1)
    a.axvline(0.95, color="#888888", ls=":", lw=1.0)
    a.text(0.946, 0.032, "95%", ha="right", fontsize=7.5, color=COL["muted"])
    a.set_xlim(0.05, 1.0)
    a.set_ylim(-0.025, 0.62)
    a.set_xlabel("accepted image coverage (top-scoring fraction)")
    a.set_ylabel("accepted-image failure rate (%)  [F1 < 0.8]")
    a.set_title("(a) Selective failure rate vs coverage (test, n = 4,848)")
    a.grid(axis="y")
    a.legend(loc="upper left", fontsize=8)
    first_txt = ("first accepted failure enters at:\n"
                 f"  v3: {curves['v3']['first_fail_idx'] / curves['v3']['n'] * 100:.1f}% coverage\n"
                 f"  v4-E: {curves['v4E']['first_fail_idx'] / curves['v4E']['n'] * 100:.1f}%\n"
                 f"  v5 cal: {curves['v5']['first_fail_idx'] / curves['v5']['n'] * 100:.1f}%")
    a.text(0.02, 0.77, first_txt, transform=a.transAxes, ha="left", va="top", fontsize=7.3,
           bbox=dict(boxstyle="round,pad=0.28", fc="#f7f7f7", ec="#cccccc", lw=0.6))
    # inset zoom on the tail (98.2-100% coverage), where failures actually enter
    axins = a.inset_axes([0.39, 0.28, 0.59, 0.46])
    for k in ("v3", "v4E", "v5"):
        cv = curves[k]
        m = cv["cov"] >= 0.982
        axins.plot(cv["cov"][m], cv["fail_rate"][m], color=cols[k], lw=1.7 if k == "v5" else 1.4, zorder=zorder[k])
    axins.set_xlim(0.982, 1.0)
    axins.set_ylim(-0.03, 0.60)
    axins.set_xticks([0.985, 0.99, 0.995, 1.0])
    axins.set_xticklabels(["98.5%", "99%", "99.5%", "100%"], fontsize=6.5)
    axins.set_yticks([0.0, 0.25, 0.5])
    axins.tick_params(axis="y", labelsize=6.5)
    axins.grid(axis="y", lw=0.4, alpha=0.5)
    axins.set_title("zoom: coverage 98.2–100%", fontsize=7.4, fontweight="normal", pad=2)
    for sp in axins.spines.values():
        sp.set_visible(True); sp.set_color("#999999"); sp.set_linewidth(0.7)

    # (b) accepted mean F1
    a = ax_b
    f95_txt = []
    for k in ("v3", "v4E", "v5"):
        cv = curves[k]
        m = cv["cov"] >= 0.05
        a.plot(cv["cov"][m], cv["mean_f1"][m], color=cols[k], lw=2.2 if k == "v5" else 1.7,
               label=labels[k], zorder=zorder[k])
        mx = [_mark_at(cv, c)[0] for c in covs_mark]
        my = [_mark_at(cv, c)[2] for c in covs_mark]
        a.plot(mx, my, ls="none", marker=markers[k], ms=6 if k == "v5" else 5,
               mfc="white", mec=cols[k], mew=1.4, zorder=zorder[k] + 1)
        _, _, f95 = _mark_at(cv, 0.95)
        short_k = {"v3": "v3", "v4E": "v4-E", "v5": "v5"}[k]
        f95_txt.append(f"{short_k} {f95:.4f}")
    a.axvline(0.95, color="#888888", ls=":", lw=1.0)
    a.axhline(float(f1.mean()), color="#888888", ls="--", lw=1.0)
    a.text(0.33, float(f1.mean()) + 0.00032, f"full-coverage mean F1 = {f1.mean():.4f}", fontsize=7.3,
           color=COL["muted"])
    a.text(0.985, 0.975, "mean F1 at 95% coverage:  " + " · ".join(f95_txt[::-1]), transform=a.transAxes,
           ha="right", va="top", fontsize=7.4,
           bbox=dict(boxstyle="round,pad=0.28", fc="#f7f7f7", ec="#cccccc", lw=0.6))
    a.set_xlim(0.05, 1.0)
    a.set_ylim(0.9905, 1.0009)
    a.set_xlabel("accepted image coverage (top-scoring fraction)")
    a.set_ylabel("mean per-image F1 of accepted images")
    a.set_title("(b) Accepted mean F1 vs coverage (test)")
    a.grid(axis="y")
    a.legend(loc="lower left", fontsize=8)

    # (c) calibration of delivered score
    a = ax_c
    xp = np.array([b["pred_mean"] for b in cal])
    yt = np.array([b["true_f1"] for b in cal])
    ns = [b["n"] for b in cal]
    fr = [b["fail_rate"] for b in cal]
    a.plot([0.33, 1.04], [0.33, 1.04], ls="--", color="#999999", lw=1.1, label="perfect calibration", zorder=1)
    a.scatter(xp, yt, s=75, color=COL["v5"], edgecolors="white", linewidths=0.9, zorder=3,
              label="delivered score bins (test)")
    offsets = [(14, 8, "left"), (-8, 9, "right"), (8, -17, "left"), (5, -19, "left"),
               (0, -20, "center"), (-12, -8, "right"), (-10, 9, "right")]
    for i in range(len(xp)):
        n_txt = f"n={ns[i]:,}"
        if fr[i] > 0:
            f_txt = f"{fr[i] * 100:.0f}% fail" if fr[i] >= 0.99 else f"{fr[i] * 100:.1f}% fail"
            txt = f"{n_txt}\n{f_txt}"
        else:
            txt = f"{n_txt}\n0 fail"
        dx, dy, ha = offsets[i]
        a.annotate(txt, xy=(xp[i], yt[i]), xytext=(dx, dy), textcoords="offset points", fontsize=7.0,
                   ha=ha, color=COL["ink"])
    a.set_xlim(0.35, 1.04)
    a.set_ylim(0.33, 1.06)
    a.set_xlabel("mean delivered image_confidence in bin")
    a.set_ylabel("mean true per-image F1 (heatmap v3)")
    a.set_title("(c) Calibration of delivered score (test)")
    a.grid(True)
    a.legend(loc="lower right", fontsize=8)

    # (d) histogram of delivered score
    a = ax_d
    bins = np.linspace(0.35, 1.0, 27)
    nf = f1 >= 0.8
    h_ok, _ = np.histogram(scores["v5"][nf], bins=bins)
    h_fail, _ = np.histogram(scores["v5"][~nf], bins=bins)
    centers = 0.5 * (bins[:-1] + bins[1:])
    a.bar(centers, h_ok, width=0.025 * 0.92, color=COL["v5"], alpha=0.85, label="non-failure (F1 ≥ 0.8)")
    a.bar(centers, h_fail, width=0.025 * 0.92, bottom=h_ok, color=COL["fail"], label="failure (F1 < 0.8)")
    a.set_yscale("log")
    a.set_ylim(0.7, 4.0e5)
    a.axvline(0.90, color=COL["ink"], ls="--", lw=1.0)
    a.text(0.892, 3.0e3, "0.90 high-confidence cut", ha="right", fontsize=7.5)
    a.set_xlim(0.35, 1.005)
    a.set_xlabel("delivered image_confidence (v5 calibrated)")
    a.set_ylabel("number of test images (log scale)")
    a.set_title("(d) Distribution of delivered image_confidence (test)")
    a.grid(axis="y", which="major")
    a.legend(loc="upper right", fontsize=8)
    a.text(0.368, 2.6e5, "n = 4,848 test images\n26 failures (0.54%), all delivered score < 0.90\n"
                         "4,793 images score ≥ 0.90 → 0 failures\n12 images score < 0.50 → all 12 fail\n"
                         "(isotonic calibration floor = 0.396)",
           fontsize=7.4, va="top", ha="left",
           bbox=dict(boxstyle="round,pad=0.3", fc="#f7f7f7", ec="#cccccc", lw=0.6))

    # (e) experimental scatter
    a = ax_e
    a.scatter(ex_x, ex_y, s=70, color=COL["v5"], edgecolors="white", linewidths=0.9, zorder=3)
    offs = {"00": (-15, 7), "01": (-16, 5), "06": (5, -13), "02": (4, 5), "04": (4, -11),
            "09": (-16, -10), "03": (-14, 8), "05": (-14, -13), "08": (-16, -7), "07": (6, -1)}
    for xi, yi, lab in zip(ex_x, ex_y, ex_ids):
        dx, dy = offs[lab]
        a.annotate(lab, xy=(xi, yi), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                   color=COL["ink"], ha="right" if dx < 0 else "left")
    a.set_xlim(0.9785, 1.0012)
    a.set_ylim(0.925, 0.994)
    a.set_xlabel("delivered image_confidence (v5 calibrated)")
    a.set_ylabel("true per-image F1 (experimental, approximate references)")
    a.set_title("(e) Experimental transfer (n = 10): ranking is not significant")
    a.grid(True)
    txt = (f"Spearman ρ = +{rho_ex:.2f}  (p = {p_ex:.2f}, n.s.; permutation p = {p_perm:.2f})\n"
           f"Fisher 95% CI [{ci_lo:.2f}, {ci_hi:.2f}]; 0 failures (F1 {exp_info['f1_min']:.3f}–{exp_info['f1_max']:.3f})\n"
           f"delivered scores compressed at {ex_x.min():.3f}–{ex_x.max():.3f}; no transfer claim")
    a.text(0.015, 0.975, txt, transform=a.transAxes, ha="left", va="top", fontsize=8,
           bbox=dict(boxstyle="round,pad=0.35", fc="#f4f8fc", ec="#b8d4ea", lw=0.7))

    fig.suptitle("Reliability v5 on the frozen heatmap v3 detector: selective evaluation, calibration and experimental transfer",
                 fontsize=11.8)
    save(fig, "fig3_reliability_v3.png")

    out = {"first_fail_cov": {k: round(curves[k]["first_fail_idx"] / curves[k]["n"], 4) for k in curves},
           "exp_rho": round(float(rho_ex), 4), "exp_p_asym": round(float(p_ex), 4),
           "exp_p_perm": round(p_perm, 4), "exp_fisher_ci95": [round(ci_lo, 4), round(ci_hi, 4)]}
    for k in curves:
        out[k] = {"cov": {}, "f1": {}}
        for c in covs_mark:
            cc, fr_, mf = _mark_at(curves[k], c)
            out[k]["cov"][f"{c:.2f}"] = {"coverage": round(float(cc), 4), "fail_pct": round(float(fr_), 4),
                                         "mean_f1": round(float(mf), 4)}
    return out


# ----------------------------------------------------------------------------- fig 4
SPARSITY_CACHE = OUT / "fig4_test_sparsity.csv"
FIG4_SUCCESS = "particlelocseg-ladder-00000-noise-06"


def load_test_sparsity(force=False):
    """Per-test-image exact-zero fraction / unique count (cached; scan takes ~40 s)."""
    rows = [r for r in read_csv(DATA_L / "manifest.csv") if r["split"] == "test"]
    ev = {r["image_id"]: r for r in read_csv(EVAL_TEST)}
    if SPARSITY_CACHE.exists() and not force:
        got = {r["image_id"]: r for r in read_csv(SPARSITY_CACHE)}
        if len(got) == len(rows):
            return got
    print(f"  scanning {len(rows)} test .npz files for exact-zero fraction (one-off, cached) ...")
    t0 = time.time()
    out = []
    for r in rows:
        with np.load(DATA_L / r["file"], allow_pickle=False) as d:
            im = np.asarray(d["image"])
        e = ev[r["image_id"]]
        out.append({
            "image_id": r["image_id"], "noise_level": r["noise_level"],
            "zero_frac": f"{float((im == 0).mean()):.6f}", "n_unique": int(np.unique(im).size),
            "f1": f"{float(e['f1']):.6f}", "image_confidence": f"{float(e['image_confidence']):.6f}",
        })
    with open(SPARSITY_CACHE, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        wr.writeheader(); wr.writerows(out)
    print(f"  cached {SPARSITY_CACHE.relative_to(ROOT)} in {time.time() - t0:.1f} s")
    return {r["image_id"]: r for r in out}


def make_fig4():
    print("fig4 ...")
    sp = load_test_sparsity()
    sp_ok = sum(1 for r in sp.values() if float(r["zero_frac"]) >= 0.85)
    sp_fail = sum(1 for r in sp.values() if float(r["zero_frac"]) >= 0.85 and float(r["f1"]) < 0.8)
    out_fail = sum(1 for r in sp.values() if float(r["zero_frac"]) < 0.85 and float(r["f1"]) < 0.8)
    assert sp_ok == 131 and sp_fail == 26 and out_fail == 0, (sp_ok, sp_fail, out_fail)
    print(f"  test sparsity: {sp_ok} images >=85% zeros -> {sp_fail} fail; {len(sp) - sp_ok} others -> {out_fail} fail")

    test_ev = {r["image_id"]: r for r in read_csv(EVAL_TEST)}
    val_ev = {r["image_id"]: r for r in read_csv(EVAL_VAL)}
    test_fails = sorted([r for r in test_ev.values() if float(r["f1"]) < 0.8],
                        key=lambda r: (float(r["f1"]), r["image_id"]))[:6]
    val_fails = sorted([r for r in val_ev.values() if float(r["f1"]) < 0.8],
                       key=lambda r: (float(r["f1"]), r["image_id"]))[:1]
    panels = [("test", r) for r in test_fails] + [("validation", r) for r in val_fails] + [("test", test_ev[FIG4_SUCCESS])]

    test_ids = [r["image_id"] for s, r in panels if s == "test"]
    val_ids = [r["image_id"] for s, r in panels if s == "validation"]
    preds = {}
    preds.update(load_preds_for(PRED_TEST, test_ids))
    if PRED_VAL.exists():
        preds.update(load_preds_for(PRED_VAL, val_ids))
    else:
        if str(ROOT / "submission_v3") not in sys.path:
            sys.path.insert(0, str(ROOT / "submission_v3"))
        import detector_hm as _DH
        for iid in val_ids:
            with np.load(DATA_L / "images" / f"{iid}.npz", allow_pickle=False) as d:
                _im = np.asarray(d["image"], dtype=np.float32)
            preds[iid] = np.asarray(_DH.detect(_im, threads=2)["xy"], float)

    fig, axes = plt.subplots(2, 4, figsize=(17.4, 9.2), constrained_layout=True)
    for ax, (split, r) in zip(axes.ravel(), panels):
        iid = r["image_id"]
        with np.load(DATA_L / "images" / f"{iid}.npz", allow_pickle=False) as d:
            im = np.asarray(d["image"], float)
            R = np.asarray(d["xy"], float)
        h, w = im.shape
        P = preds[iid]
        pairs, _ = match_coordinates(P, R, tolerance=2.0)
        mp = set(pairs[:, 0].tolist())
        ok_mask = np.array([i in mp for i in range(len(P))], bool)
        P_ok = P[ok_mask]; P_fp = P[~ok_mask]
        assert len(P_fp) == int(r["fp"]), (iid, len(P_fp), r["fp"])
        zf = float((im == 0).mean()); nu = int(np.unique(im).size)
        f1 = float(r["f1"]); score = float(r["image_confidence"]); fp_n = int(r["fp"]); fn_n = int(r["fn"])

        disp = disp_scale(im)
        show_image(ax, disp, w, h)
        ax.scatter(R[:, 0], R[:, 1], s=78, facecolors="none", edgecolors=COL["ref"], lw=0.9, zorder=3)
        ax.scatter(P_ok[:, 0], P_ok[:, 1], s=18, c=COL["pred"], edgecolors="none", zorder=4)
        if len(P_fp):
            ax.scatter(P_fp[:, 0], P_fp[:, 1], s=46, marker="x", c=COL["fp"], lw=1.4, zorder=5)

        short = iid.replace("particlelocseg-ladder-", "").replace("-noise-", " · noise-")
        tag = "FAIL" if f1 < 0.8 else "PASS"
        where = "val" if split == "validation" else "test"
        t1 = f"{tag} · {where} {short}"
        t2 = f"F1 {f1:.3f} · score {score:.3f} · zeros {zf * 100:.1f}% ({nu} uniq) · FP {fp_n}, FN {fn_n}"
        ax.set_title(t1 + "\n" + t2, fontsize=8.0, fontweight="normal", pad=5)
        if tag == "FAIL":
            ax.title.set_color("#8a1c00")

    handles = [
        Line2D([0], [0], marker="o", ls="none", markerfacecolor="none", markeredgecolor=COL["ref"], mew=1.2, ms=8, label="reference column"),
        Line2D([0], [0], marker="o", ls="none", markerfacecolor=COL["pred"], markeredgecolor="none", ms=5, label="v3 prediction (matched)"),
        Line2D([0], [0], marker="x", ls="none", color=COL["fp"], mew=1.6, ms=7, label="v3 false positive (unmatched)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=9.5, frameon=False)
    fig.suptitle(
        "Worst v3 failures (six lowest-F1 test images + lowest-F1 validation image) vs a clean noise-06 success\n"
        "Test split (n = 4,848): 131 images have ≥85% exact-zero pixels → 26/131 fail (19.8%); the other 4,717 images have 0 failures. "
        "All seven failures shown have ≥98.9% zero pixels and only 2–3 unique values.",
        fontsize=11.0,
    )
    save(fig, "fig4_failure_gallery_v3.png")
    return {"sparse": sp_ok, "sparse_fail": sp_fail, "other": len(sp) - sp_ok, "other_fail": out_fail,
            "shown": [r["image_id"] for _, r in panels]}


# ----------------------------------------------------------------------------- fig 5
def make_fig5():
    print("fig5 ...")
    refs = load_exp_refs()
    ids = sorted(refs)
    short = [i.split("-")[-2] for i in ids]
    P3 = load_all_exp_preds(PRED_EXP)
    P2 = load_all_exp_preds(ROOT / "legacy_v2" / "submission_outputs" / "predictions_experimental_tuned.csv")
    v3_ev = {r["image_id"]: r for r in read_csv(EVAL_EXP)}
    v2_ev = {r["image_id"]: r for r in read_csv(PRED_V2_EXP)}

    # region metrics: restrict BOTH predictions and references to the region (border dist > 5 px vs <= 5 px)
    THR = 5.0
    reg = {}
    for name, P in (("v2", P2), ("v3", P3)):
        for region in ("interior", "border"):
            tp = fp = fn = 0
            for iid in ids:
                p = P[iid]; r = refs[iid]
                pb = border_dist(p); rb = border_dist(r)
                if region == "interior":
                    pm, rm = pb > THR, rb > THR
                else:
                    pm, rm = pb <= THR, rb <= THR
                pairs, _ = match_coordinates(p[pm], r[rm], tolerance=2.0)
                tp += len(pairs); fp += int(pm.sum()) - len(pairs); fn += int(rm.sum()) - len(pairs)
            p_, r_, f_ = prf(tp, fp, fn)
            reg[(name, region)] = dict(tp=tp, fp=fp, fn=fn, p=p_, r=r_, f1=f_, nP=tp + fp, nR=tp + fn)
            print(f"  exp {name} {region}: nP={tp + fp} nR={tp + fn} tp={tp} fp={fp} fn={fn} P={p_:.4f} R={r_:.4f} F1={f_:.4f}")

    # sanity vs reported numbers
    assert abs(reg[("v2", "interior")]["f1"] - 0.9881) < 1e-3
    assert abs(reg[("v3", "interior")]["f1"] - 0.9978) < 1e-3
    assert abs(reg[("v3", "interior")]["p"] - 1.0) < 1e-9

    # all FPs for v3 (for strip panel)
    fp_bd = []
    for iid in ids:
        P = P3[iid]; R = refs[iid]
        pairs, _ = match_coordinates(P, R, tolerance=2.0)
        mp = set(pairs[:, 0].tolist())
        fp_mask = np.array([i not in mp for i in range(len(P))], bool)
        fp_bd.append(border_dist(P)[fp_mask])
    n_fp_total = sum(len(a) for a in fp_bd)
    max_fp_bd = max(float(a.max()) for a in fp_bd if len(a))
    assert n_fp_total == 36 and max_fp_bd < 6.0, (n_fp_total, max_fp_bd)

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.4), constrained_layout=True)

    # (a) per-image F1 v2 vs v3
    a = axes[0, 0]
    f1_v2 = np.array([float(v2_ev[i]["f1"]) for i in ids])
    f1_v3 = np.array([float(v3_ev[i]["f1"]) for i in ids])
    x = np.arange(len(ids)); wbar = 0.37
    a.bar(x - wbar / 2, f1_v2, wbar, color=COL["baseline"], edgecolor="white", lw=0.6, label="v2 baseline (Gaussian σ=1.5)")
    a.bar(x + wbar / 2, f1_v3, wbar, color=COL["heatmap"], edgecolor="white", lw=0.6, label="v3 heatmap ensemble")
    for xi, v in zip(x, f1_v3):
        a.text(xi + wbar / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6)
    a.set_xticks(x); a.set_xticklabels(short)
    a.set_ylim(0, 1.18)
    a.set_xlabel("experimental image id (particlelocseg-experimental-000XX-original)")
    a.set_ylabel("per-image F1")
    a.set_title("(a) Experimental per-image F1: v2 baseline vs v3 heatmap ensemble (n = 10)")
    a.grid(axis="y")
    a.legend(loc="upper center", ncol=2, fontsize=8)
    n_better = int((f1_v3 > f1_v2 + 1e-9).sum()); n_tie = int((np.abs(f1_v3 - f1_v2) <= 1e-9).sum())
    a.text(0.5, 0.06, f"pooled F1: 0.950 (v2) → 0.974 (v3); v3 higher on {n_better}/10 images, {n_tie} tie, 0 worse",
           transform=a.transAxes, ha="center", fontsize=8,
           bbox=dict(boxstyle="round,pad=0.3", fc="#f4f8fc", ec="#b8d4ea", lw=0.7))

    # (b) region metrics
    a = axes[0, 1]
    keys = [("interior", "P"), ("interior", "R"), ("interior", "F1"), ("border", "P"), ("border", "R"), ("border", "F1")]
    pos = np.array([0, 1, 2, 3.7, 4.7, 5.7])
    bw = 0.36
    v2_vals = [reg[("v2", r)][m.lower()] for r, m in keys]
    v3_vals = [reg[("v3", r)][m.lower()] for r, m in keys]
    a.bar(pos - bw / 2, v2_vals, bw, color=COL["baseline"], edgecolor="white", lw=0.6, label="v2 baseline")
    a.bar(pos + bw / 2, v3_vals, bw, color=COL["heatmap"], edgecolor="white", lw=0.6, label="v3 heatmap ensemble")
    for xi, v in zip(pos - bw / 2, v2_vals):
        a.text(xi, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, color="#444444")
    for xi, v in zip(pos + bw / 2, v3_vals):
        a.text(xi, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, color="#004a78", fontweight="bold")
    a.set_xticks(pos)
    a.set_xticklabels(["P", "R", "F1", "P", "R", "F1"])
    a.set_ylim(0, 1.34)
    a.set_xlim(-0.6, 6.3)
    a.set_ylabel("metric value (pooled over 10 images)")
    a.set_title("(b) v3 experimental accuracy by region (border ring = ≤5 px from frame edge)")
    a.grid(axis="y")
    a.legend(loc="upper right", ncol=2, fontsize=7.5, bbox_to_anchor=(1.0, 1.0))
    # group labels
    a.text(1.0, 1.09, "interior (>5 px)\n677 predictions, 680 references", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    a.text(4.7, 1.09, "border ring (≤5 px)\n59 predictions, 22 references", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    a.axvline(2.85, color="#aaaaaa", ls=":", lw=1.0)
    i3 = reg[("v3", "interior")]
    a.set_xlabel(f"v3: all {n_fp_total} FPs lie in the border ring (max edge distance {max_fp_bd:.2f} px)\n"
                 f"interior precision {i3['p']:.3f} ({i3['tp']}/{i3['nP']}); interior F1 {i3['f1']:.4f}; "
                 f"all {reg[('v3', 'border')]['tp']} border references detected", fontsize=7.6)

    # (c) border-ring illustration on experimental-00007
    a = axes[1, 0]
    iid = "particlelocseg-experimental-00007-original"
    with np.load(DATA_E / "images" / f"{iid}.npz", allow_pickle=False) as d:
        im = np.asarray(d["image"], float)
    h, w = im.shape
    R = refs[iid]; P = P3[iid]
    pairs, _ = match_coordinates(P, R, tolerance=2.0)
    mp = set(pairs[:, 0].tolist())
    ok_mask = np.array([i in mp for i in range(len(P))], bool)
    P_ok = P[ok_mask]; P_fp = P[~ok_mask]
    disp = disp_scale(im)
    show_image(a, disp, w, h)
    yy, xx = np.mgrid[0:h, 0:w]
    ring_mask = np.minimum.reduce([xx, yy, (w - 1) - xx, (h - 1) - yy]) <= THR
    a.imshow(np.ma.masked_where(~ring_mask, np.ones_like(xx, float)), cmap=ListedColormap([COL["ring"]]),
             alpha=0.13, interpolation="nearest", zorder=1)
    a.add_patch(Rectangle((THR, THR), (w - 1) - 2 * THR, (h - 1) - 2 * THR, fill=False,
                          ec=COL["ring"], ls="--", lw=1.5, zorder=2))
    a.scatter(R[:, 0], R[:, 1], s=62, facecolors="none", edgecolors=COL["ref"], lw=0.85, zorder=3)
    a.scatter(P_ok[:, 0], P_ok[:, 1], s=16, c=COL["pred"], edgecolors="none", zorder=4)
    a.scatter(P_fp[:, 0], P_fp[:, 1], s=46, marker="x", c=COL["fp"], lw=1.4, zorder=5)
    fp_d = border_dist(P_fp)
    a.set_title(f"(c) experimental-00007 (worst F1): {len(P_fp)} FPs, all ≤{fp_d.max():.2f} px from edge\n"
                f"F1 {float(v3_ev[iid]['f1']):.3f} · score {float(v3_ev[iid]['image_confidence']):.3f} · 0 FN · gold band = 5 px border ring",
                fontsize=8.6, fontweight="normal")
    a.set_ylim(h - 0.5, -0.5); a.set_xlim(-0.5, w - 0.5)
    handles = [
        Line2D([0], [0], marker="o", ls="none", markerfacecolor="none", markeredgecolor=COL["ref"], mew=1.2, ms=7, label="approx. reference"),
        Line2D([0], [0], marker="o", ls="none", markerfacecolor=COL["pred"], markeredgecolor="none", ms=5, label="v3 prediction"),
        Line2D([0], [0], marker="x", ls="none", color=COL["fp"], mew=1.6, ms=7, label="v3 false positive"),
        Line2D([0], [0], color=COL["ring"], ls="--", lw=1.4, label="5 px border ring"),
    ]
    leg = a.legend(handles=handles, loc="lower left", fontsize=7, frameon=True, facecolor="black",
                   edgecolor="none", framealpha=0.62, labelcolor="white", borderpad=0.4)
    leg.get_frame().set_boxstyle("round,pad=0.2")

    # (d) FP border distance strip plot
    a = axes[1, 1]
    for i, darr in enumerate(fp_bd):
        if len(darr) == 0:
            continue
        jit = np.linspace(-0.18, 0.18, len(darr)) if len(darr) > 1 else np.zeros(1)
        a.scatter(i + jit, darr, s=36, color=COL["fail"], edgecolors="white", linewidths=0.5, zorder=3)
        a.text(i, 2.55 + 0.12 * (len(darr) > 6), f"{len(darr)}", ha="center", va="bottom", fontsize=7.5,
               color=COL["ink"])
    a.axhline(THR, color=COL["ring"], ls="--", lw=1.4, zorder=1)
    a.axhline(6.0, color="#888888", ls=":", lw=1.2, zorder=1)
    a.text(9.35, THR + 0.12, "5 px ring", ha="right", fontsize=7.5, color="#8a6d00")
    a.text(9.35, 6.0 - 0.42, "6 px (summary cut)", ha="right", fontsize=7.5, color=COL["muted"])
    a.annotate(f"max = {max_fp_bd:.2f} px\nall {n_fp_total}/36 FPs < 6 px", xy=(0.98, 0.60), xycoords="axes fraction",
               ha="right", va="top", fontsize=8,
               bbox=dict(boxstyle="round,pad=0.3", fc="#fff1e8", ec="#e6a67a", lw=0.6))
    a.set_xticks(range(len(ids))); a.set_xticklabels(short)
    a.set_xlim(-0.6, len(ids) - 0.4)
    a.set_ylim(0, 6.7)
    a.set_yticks(range(0, 7))
    a.set_xlabel("experimental image id (number above = FP count)")
    a.set_ylabel("border distance of v3 false positive (px from frame edge)")
    a.set_title("(d) Every v3 experimental false positive is within 2.2 px of the frame edge")
    a.grid(axis="y")

    fig.suptitle("Experimental transfer (n = 10): v3 improves F1 on 9/10 images; remaining error is a border-ring annotation effect",
                 fontsize=11.8)
    save(fig, "fig5_experimental_v3.png")
    return {"reg": {f"{k[0]}_{k[1]}": {m: (round(v, 4) if isinstance(v, float) else v) for m, v in val.items()}
                    for k, val in reg.items()},
            "n_fp_total": n_fp_total, "max_fp_bd": round(max_fp_bd, 3),
            "f1_v2": [round(float(v), 4) for v in f1_v2], "f1_v3": [round(float(v), 4) for v in f1_v3]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", default="1,2,3,4,5")
    ap.add_argument("--force-sparsity", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    want = set(args.figs.split(","))
    info = {}
    t0 = time.time()
    if "1" in want:
        info["fig1"] = make_fig1()
    if "2" in want:
        info["fig2"] = make_fig2()
    if "3" in want:
        info["fig3"] = make_fig3()
    if "4" in want:
        if args.force_sparsity and SPARSITY_CACHE.exists():
            SPARSITY_CACHE.unlink()
        info["fig4"] = make_fig4()
    if "5" in want:
        info["fig5"] = make_fig5()
    print(f"done in {time.time() - t0:.1f} s")
    print(json.dumps(info, indent=1)[:6000])


if __name__ == "__main__":
    main()
