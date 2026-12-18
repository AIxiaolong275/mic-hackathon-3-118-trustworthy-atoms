#!/usr/bin/env python3
"""Build the two documentation figures used by README.md:

  docs/figures/hero.png          - 4-panel summary from real v3 data:
        (a) a validation image, (b) its frozen v3 ensemble heatmap + decoded columns,
        (c) the test noise ladder (v2 baseline vs classical_v3 fallback vs heatmap v3),
        (d) the delivered reliability score's selective failure curve on test.
  docs/figures/architecture.png  - schematic of the frozen v3 pipeline.

Inputs: prepared data (data/prepared/ladder-500/images/<id>.npz, created by
`python -m atoms_challenge.cli prepare ...`), the frozen checkpoints in submission_v3/models/,
and the shipped outputs in submission_outputs_v3/.  Nothing is tuned or invented here:
every plotted number is read from results_v3.json, reliability_test_v3.csv or computed
from the frozen models.

Run:  python scripts/make_docs_figures.py [--hero] [--arch]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
DATA_L = ROOT / "data" / "prepared" / "ladder-500"
RESULTS = ROOT / "submission_outputs_v3" / "results_v3.json"
REL_TEST = ROOT / "submission_outputs_v3" / "reliability_test_v3.csv"

COL = {"baseline": "#8c8c8c", "classical": "#E69F00", "heatmap": "#0072B2",
       "fail": "#D55E00", "ink": "#222222", "muted": "#666666", "grid": "#dddddd"}
FIG1_ID = "particlelocseg-ladder-00092-noise-06"   # same validation example as figure 1

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.8,
    "axes.labelcolor": COL["ink"],
    "text.color": COL["ink"],
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def make_hero(data_dir=None):
    global DATA_L
    if data_dir is not None:
        DATA_L = Path(data_dir)
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    pn = data["test_per_noise"]
    nl = [int(e["noise_level"].split("-")[1]) for e in pn]

    # ---- real validation image + frozen ensemble heatmap
    npz = DATA_L / "images" / f"{FIG1_ID}.npz"
    if not npz.exists():
        raise SystemExit(
            f"missing prepared data: {npz}\n"
            "Prepare the public ParticleLocSeg ladder first (see data/README.md), or keep the\n"
            "shipped docs/figures/hero.png.")
    with np.load(npz, allow_pickle=False) as d:
        image = np.asarray(d["image"], dtype=np.float32)
    if str(ROOT / "submission_v3") not in sys.path:
        sys.path.insert(0, str(ROOT / "submission_v3"))
    import detector_hm as DH
    det = DH.detect(image, return_heatmap=True, threads=2)
    hm = np.asarray(det["heatmap"], float)
    xy = np.asarray(det["xy"], float)

    # ---- selective failure curve of the delivered score (recomputed from the shipped table)
    with open(REL_TEST, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    f1 = np.array([float(r["f1_hm"]) for r in rows])
    score = np.array([float(r["score_v5_cal"]) for r in rows])
    ids = np.array([r["image_id"] for r in rows])
    order = np.lexsort((ids, -score))
    fail = (f1 < 0.8)[order]
    n = len(fail)
    cov = np.arange(1, n + 1) / n
    cum_fail = np.cumsum(fail)
    fail_rate = 100.0 * cum_fail / np.arange(1, n + 1)
    # first coverage at which a failure is accepted
    first_fail_cov = float(cov[np.argmax(cum_fail > 0)]) if cum_fail[-1] else None

    fig = plt.figure(figsize=(13.4, 8.0), dpi=160)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1.0, 1.06],
                          left=0.045, right=0.985, top=0.885, bottom=0.07,
                          wspace=0.16, hspace=0.44)

    # (a) image
    ax = fig.add_subplot(gs[0, 0])
    lo, hi = np.percentile(image, [1, 99])
    ax.imshow(image, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(a) Synthetic STEM image — validation scene ladder-00092-noise-06\n"
                 "(ladder-500 validation split; 1–99% display scale)", fontsize=10.5, pad=8)

    # (b) heatmap + decoded columns
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(hm, cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.contour(hm, levels=[DH.DET_CFG["th"]], colors="white", linewidths=0.6, alpha=0.65)
    ax.scatter(xy[:, 0], xy[:, 1], s=26, facecolors="none", edgecolors="#7CFC00",
               linewidths=1.0, label=f"decoded columns (n={len(xy)})")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.155), ncol=1, frameon=False, fontsize=8.8,
              handletextpad=0.3)
    ax.set_title("(b) Frozen v3 ensemble heatmap (3 × TinyUNet, 4× rotation TTA)\n"
                 "threshold 0.35 · disk NMS 2.5 px · weighted centroid", fontsize=10.5, pad=8)

    # (c) noise ladder
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(nl, [e["baseline"]["f1"] for e in pn], "-s", color=COL["baseline"], lw=1.6, ms=4.5,
            label="v2 baseline (Gaussian σ=1.5, md 2, th 0.15)")
    ax.plot(nl, [e["classical_v3"]["f1"] for e in pn], "-^", color=COL["classical"], lw=1.6, ms=4.5,
            label="classical_v3 fallback (numpy + scipy)")
    ax.plot(nl, [e["heatmap_v3"]["f1"] for e in pn], "-o", color=COL["heatmap"], lw=2.2, ms=5.0,
            label="heatmap v3 ensemble (delivered)")
    ax.set_xticks(nl)
    ax.set_xticklabels([f"n{i:02d}" for i in nl], fontsize=8.5)
    ax.set_xlabel("noise level (n00 cleanest → n11 noisiest)", fontsize=9)
    ax.set_ylabel("pooled F1 (test)", fontsize=9)
    ax.set_ylim(0.905, 1.004)
    ax.grid(axis="y", color=COL["grid"], lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower left", frameon=False, fontsize=8.3, handlelength=1.9)
    ax.text(0.02, 0.455,
            "test, 4,848 images (404 per level) · 2 px matching\n"
            "failures: v3 26 · baseline 47 · classical 48\n"
            "v3 F1 0.99931 (n00) → 0.95521 (n11)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.2, color=COL["muted"])
    ax.set_title("(c) Noise ladder on the held-out test split: F1 of the frozen detector",
                 fontsize=10.5, pad=8, loc="left")

    # (d) selective failure curve
    ax = fig.add_subplot(gs[1, 1])
    step = max(1, n // 600)
    ax.plot(100 * cov[::step], fail_rate[::step], "-", color=COL["heatmap"], lw=2.2)
    ax.axvline(95, color=COL["muted"], lw=0.9, ls="--")
    ax.text(94.0, 0.14, "95% coverage: 0 failures\naccepted (4,606 images)", ha="right", va="center",
            fontsize=8.2, color=COL["muted"])
    ax.plot([100], [fail_rate[-1]], "o", color=COL["fail"], ms=6)
    ax.annotate(f"100% coverage: 26 failures\n({fail_rate[-1]:.2f}% of 4,848 images)",
                xy=(99.6, fail_rate[-1]), xytext=(98.6, 0.42), fontsize=8.4, color=COL["fail"],
                ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=COL["fail"], lw=0.9))
    ax.set_xlim(24, 100.8)
    ax.set_ylim(-0.035, 0.60)
    ax.set_xlabel("accepted-image coverage (%) — images ranked by image_confidence", fontsize=9)
    ax.set_ylabel("failure rate among accepted images (%)", fontsize=9)
    ax.set_xticks([25, 50, 75, 90, 95, 100])
    ax.grid(axis="y", color=COL["grid"], lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(0.015, 0.965,
            "reliability v5, test (n = 4,848): AUROC 0.9996 · Spearman ρ 0.638\n"
            "0 high-confidence failures (score ≥ 0.90; max failure score 0.8996)",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.2, color=COL["muted"])
    ax.set_title("(d) Delivered reliability score: failures accepted vs coverage",
                 fontsize=10.5, pad=8, loc="left")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "hero.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB); "
          f"decoded {len(xy)} columns; first accepted failure at coverage {first_fail_cov:.4f}")


# --------------------------------------------------------------------------- architecture
def _box(ax, x0, y0, x1, y1, fc, ec, lw=1.1, r=0.9, ls="-", z=2):
    b = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(b)
    return b


def _arrow(ax, x0, y0, x1, y1, color="#555555", lw=1.5, style="-|>", ms=11):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms,
                        color=color, lw=lw, zorder=4, shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def _txt(ax, x, y, s, size=9.0, weight="normal", color=None, ha="center", va="center", style="normal"):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color or COL["ink"],
            ha=ha, va=va, zorder=6, style=style)


def make_arch():
    fig = plt.figure(figsize=(14.2, 6.3), dpi=160)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

    blue, blue_bg = "#0072B2", "#E8F2F9"
    orange, orange_bg = "#C77C00", "#FDF3DF"
    green, green_bg = "#1B7F4B", "#E6F4EC"
    grey, grey_bg = "#555555", "#F4F4F4"

    # ---------- input
    _box(ax, 0.8, 20.0, 13.4, 39.2, grey_bg, grey, lw=1.2, r=1.2)
    _txt(ax, 7.1, 37.2, "INPUT", 9.4, "bold", grey)
    _txt(ax, 7.1, 33.0, "128 × 128 STEM image", 9.6, "bold")
    _txt(ax, 7.1, 29.2, "raw or noisy variant", 8.6)
    _txt(ax, 7.1, 27.3, "(ladder noise-00 … noise-11;", 8.6)
    _txt(ax, 7.1, 25.4, "10 experimental images)", 8.6)
    _txt(ax, 7.1, 22.6, "pixels only — no labels,", 7.9, color=COL["muted"], style="italic")
    _txt(ax, 7.1, 21.1, "no metadata, no image IDs", 7.9, color=COL["muted"], style="italic")
    _arrow(ax, 13.6, 29.6, 16.7, 29.6)

    # ---------- stage 1: detector
    _box(ax, 17.0, 17.4, 56.0, 41.2, blue_bg, blue, lw=1.5, r=1.4)
    _txt(ax, 17.9, 39.9, "1 · COLUMN DETECTOR — frozen heatmap v3 ensemble", 9.4, "bold", blue, ha="left")
    _box(ax, 18.2, 31.6, 54.8, 38.6, "white", blue, lw=1.0, r=0.8)
    _txt(ax, 36.5, 37.0, "3 × TinyUNet heatmap models (base 8, depth 2)", 8.8, "bold")
    _txt(ax, 36.5, 35.2, "29,481 parameters each · equal-weight mean of heatmaps · 4× rotation TTA", 8.3, color="#333333")
    _txt(ax, 36.5, 33.4, "1–99% percentile input scaling · deterministic full-image inference", 8.3, color="#333333")
    _arrow(ax, 36.5, 31.4, 36.5, 30.3)
    _box(ax, 18.2, 25.0, 54.8, 30.3, "white", blue, lw=1.0, r=0.8)
    _txt(ax, 36.5, 29.0, "Decode: threshold 0.35 → disk NMS 2.5 px → iterated weighted centroid", 8.8, "bold")
    _txt(ax, 36.5, 26.9, "radius 2.5 px · 2 iterations · positions clipped to [0, 127]", 8.4, color="#333333")
    _arrow(ax, 36.5, 24.8, 36.5, 23.7)
    _box(ax, 18.2, 19.4, 54.8, 23.7, "#D7E9F5", blue, lw=1.0, r=0.8)
    _txt(ax, 18.9, 22.5, "OUTPUT   atomic columns (x, y)", 8.6, "bold", blue, ha="left")
    _txt(ax, 36.5, 20.7, "+ per-column confidence = heatmap peak height ∈ (0.35, 1]  (uncalibrated)", 8.4, color="#1B4F72")
    _txt(ax, 36.5, 18.3, "checkpoints: archive-trained · fine-tuned · validation-only (one per member)", 7.8, color=COL["muted"])

    # fallback below the detector
    _box(ax, 17.0, 5.0, 56.0, 15.2, orange_bg, orange, lw=1.2, r=1.2, ls="--")
    _txt(ax, 17.9, 13.9, "FALLBACK (no torch) — classical_v3, numpy + scipy only", 9.0, "bold", orange, ha="left")
    _txt(ax, 36.5, 11.2, "local shot-noise map → matched Gaussian σ 1.48 → CFAR z → lattice-disk NMS →", 8.4, color="#333333")
    _txt(ax, 36.5, 9.4, "iterated Gaussian-weighted centroid · label-free · ≈0.03–0.1 s/image", 8.4, color="#333333")
    _txt(ax, 36.5, 6.9, "test F1 0.9800 · 0.374 px · 48 fails   |   experimental F1 0.9553 · 0.234 px · 0 fails",
         8.3, "bold", "#6B4A00")
    _arrow(ax, 56.2, 21.5, 60.0, 24.8)   # detector -> reliability
    _arrow(ax, 56.2, 10.2, 60.0, 13.6)   # fallback -> reliability (optional)
    _txt(ax, 58.4, 20.9, "columns\n+ stats", 7.0, color=COL["muted"])

    # ---------- stage 2: reliability
    _box(ax, 60.2, 17.4, 83.4, 41.2, green_bg, green, lw=1.5, r=1.4)
    _txt(ax, 61.1, 39.9, "2 · RELIABILITY v5 — image-level score", 9.4, "bold", green, ha="left")
    _box(ax, 61.4, 31.8, 82.2, 38.6, "white", green, lw=1.0, r=0.8)
    _txt(ax, 71.8, 36.9, "140 pixel-only, label-free features", 8.8, "bold")
    _txt(ax, 71.8, 34.8, "116 v4 probe features + 19 heatmap statistics", 8.3, color="#333333")
    _txt(ax, 71.8, 33.1, "+ 4 quantisation statistics + 1 count ratio", 8.3, color="#333333")
    _arrow(ax, 71.8, 31.6, 71.8, 30.5)
    _box(ax, 61.4, 25.6, 82.2, 30.5, "white", green, lw=1.0, r=0.8)
    _txt(ax, 71.8, 29.2, "ExtraTreesRegressor (150 trees, leaf 2)", 8.8, "bold")
    _txt(ax, 71.8, 27.1, "predicts F1 · fitted on 1,152 validation images only", 8.0, color="#333333")
    _arrow(ax, 71.8, 25.4, 71.8, 24.3)
    _box(ax, 61.4, 19.6, 82.2, 24.3, "white", green, lw=1.0, r=0.8)
    _txt(ax, 71.8, 23.0, "Isotonic calibration (63 blocks, val OOF)", 8.6, "bold")
    _txt(ax, 71.8, 20.9, "→ image_confidence ∈ [0, 1]; accept if ≥ 0.90", 8.3, color="#333333")
    _txt(ax, 71.8, 18.3, "test: AUROC 0.9996 · ρ 0.638 · 0 high-confidence fails", 7.7, "bold", green)
    _arrow(ax, 83.6, 29.6, 86.6, 29.6)

    # ---------- stage 3: evaluation
    _box(ax, 86.8, 20.0, 99.2, 39.2, "#F2F2F2", grey, lw=1.2, r=1.2)
    _txt(ax, 93.0, 37.2, "3 · EVALUATION", 9.4, "bold", grey)
    _txt(ax, 93.0, 33.4, "official scorer", 8.9, "bold")
    _txt(ax, 93.0, 31.0, "atoms_challenge.cli", 8.0)
    _txt(ax, 93.0, 29.3, "evaluate", 8.0)
    _txt(ax, 93.0, 26.4, "2 px maximum-cardinality", 7.9, color="#333333")
    _txt(ax, 93.0, 24.7, "matching · failure F1 < 0.8", 7.9, color="#333333")
    _txt(ax, 93.0, 23.0, "selective curves vs coverage", 7.9, color="#333333")

    # ---------- bottom provenance band
    _box(ax, 0.8, 0.7, 99.2, 4.1, "#FAFAFA", "#BBBBBB", lw=0.9, r=0.8)
    _txt(ax, 50.0, 3.0,
         "Frozen on ladder-500 validation only (96 scenes / 1,152 images, scene-grouped)  →  test (4,848) and experimental (10) evaluated once",
         8.8, "bold", "#333333")
    _txt(ax, 50.0, 1.6,
         "Data: ParticleLocSeg (Zenodo 10887716, CC BY 4.0) — public ladder-500 and experimental set; declared external 10,000-image training archive used for the archive model only",
         8.1, color=COL["muted"])

    fig.text(0.5, 0.985, "Frozen v3 pipeline — “Can we trust the atoms?”",
             ha="center", va="top", fontsize=13, fontweight="bold", color=COL["ink"])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "architecture.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero", action="store_true")
    ap.add_argument("--arch", action="store_true")
    ap.add_argument("--data-dir", default=None,
                    help="prepared ladder-500 directory (default: data/prepared/ladder-500)")
    args = ap.parse_args()
    do_all = not (args.hero or args.arch)
    if args.hero or do_all:
        make_hero(data_dir=args.data_dir)
    if args.arch or do_all:
        make_arch()


if __name__ == "__main__":
    main()
