# -*- coding: utf-8 -*-
"""Build and execute notebooks/02_submission_walkthrough.ipynb.

The notebook is plain Python + matplotlib (%matplotlib inline), so it runs in Jupyter/Colab.
This script executes every code cell in this environment, captures stdout and matplotlib
figures as notebook outputs, and writes the executed notebook back to disk.
"""
import base64
import contextlib
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "02_submission_walkthrough.ipynb"

MD = "markdown"
CODE = "code"

cells = []


def md(src):
    cells.append({"cell_type": MD, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


def code(src):
    cells.append({"cell_type": CODE, "metadata": {}, "execution_count": None, "outputs": [],
                  "source": src.strip("\n").splitlines(keepends=True)})


md("""# Challenge 1.18 — executable walkthrough: *Can we trust the atoms?*

This notebook demonstrates our submitted method on the public ParticleLocSeg data and
reproduces the headline numbers from `submission_outputs/results.json`.

**What you need**: this repository (fork of the official starter) with `scikit-learn` installed
(`pip install -e '.[submission]'`), the prepared data (`data/prepared/ladder-500` and
`data/prepared/experimental`, see `docs/REPRODUCIBILITY.md`), and the shipped
`submission_outputs/` (if missing, run `python experiments/build_submission.py --workers 4`, ~5 min).

The notebook is fast (a few seconds): it reads the shipped results and runs the frozen method
live on two test images. It does not tune anything on test or experimental data.""")

code("""%matplotlib inline
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

ROOT = Path.cwd()
if not (ROOT / "submission_outputs" / "results.json").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "submission"))
import method
from atoms_challenge.data import read_sample
from atoms_challenge.metrics import localization_metrics

res = json.loads((ROOT / "submission_outputs" / "results.json").read_text(encoding="utf-8"))
print("Final detector config:", res["metadata"]["final_config"], res["metadata"]["final_config_params"])
print("Reliability features (%d):" % len(method.FEATURES), method.FEATURES)
print("Selection rule:", res["metadata"]["selection_rule"])""")

md("""## 1. Full-coverage detection results (official 2-px matching, F1 >= 0.8 = success)

All configurations are evaluated on validation (96 scenes / 1152 images) and test
(404 scenes / 4848 images). The **final** configuration was selected on validation only
(see `experiments/exp_detector_v2.py`); `tuned_gauss1.2_md3` is an earlier exploration-era
configuration shown for transparency.""")

code("""print(f"{'configuration':22s} | {'val F1':>7s} {'val fail':>8s} | {'test F1':>7s} {'test err':>8s} {'test fail':>9s}")
for name, v in res["detector_comparison"].items():
    a, b = v["validation"]["pooled"], v["test"]["pooled"]
    print(f"{name:22s} | {a['f1']:7.4f} {v['validation']['fail_images']:8d} | "
          f"{b['f1']:7.4f} {b['mean_error_px']:8.4f} {v['test']['fail_images']:9d}")
e = res["final_detector"]["experimental"]["pooled"]
print("\\nExperimental (10 images): F1 %.4f  precision %.4f  recall %.4f  mean error %.4f px  failures %d/10"
      % (e["f1"], e["precision"], e["recall"], e["mean_error_px"], res["final_detector"]["experimental"]["fail_images"]))""")

md("""## 2. Reliability: does confidence identify failures?

The reliability regressor is trained on the 1152 validation images to predict the final detector's
per-image F1 from 19 pixel-only features. Validation is reported **out-of-fold** (scene-grouped
5/10-fold); in-sample is only a fit diagnostic. Test intervals resample **scene groups** (cluster bootstrap).""")

code("""rt = res["reliability"]["test"]; rv = res["reliability"]["validation"]; re_ = res["reliability"]["experimental"]
print("Validation: in-sample %.3f | OOF 5-fold %.3f | OOF 10-fold %.3f"
      % (rv["val_in_sample_spearman"], rv["val_oof5_spearman"], rv["val_oof10_spearman"]))
ci = rt["cluster_bootstrap_spearman_ci95"]
print("Test: learned Spearman %+.3f (scene bootstrap 95%% CI %.3f..%.3f) | heuristic %+.3f | scene-mean %+.3f"
      % (rt["spearman_learned"], ci["p025"], ci["p975"], rt["spearman_heuristic"], rt["scene_mean_spearman"]))
print("Experimental: learned Spearman %+.3f (p=%.3f), heuristic %+.3f, failures %d/10"
      % (re_["spearman_learned"], re_["spearman_learned_p"], re_["spearman_heuristic"], re_["experimental_failures"]))

print("\\nSelective evaluation on test (learned reliability):")
print(f"{'coverage':>9s} {'fail_rate':>10s} {'mean_F1':>8s} {'mean_err_px':>11s} {'reliable_yield':>14s}")
for s in rt["selective_learned"]:
    print(f"{s['coverage']:9.2f} {s['accepted_failure_rate']:10.5f} {s['f1']:8.4f} {s['mean_error_px']:11.4f} {s['reliable_yield']:14.3f}")
print("\\nCalibration bins on test:")
print(f"{'reliability':>14s} {'n':>5s} {'mean_pred':>9s} {'true_F1':>8s} {'fail_rate':>9s}")
for b in res["reliability_calibration_test"]:
    print(f"[{b['lo']:.2f},{b['hi']:.2f}) {b['n']:5d} {b['mean_pred']:9.3f} {b['mean_true_f1']:8.3f} {b['fail_rate']:9.3f}")""")

md("""## 3. Live check on two test images

Run the frozen `method.detect` and `method.reliability_features` on the lowest-F1 test image
and on a high-noise good image, compare with the stored per-image outputs, and visualise
**unreliable regions** (per-column confidence; red rings mark confidence < 0.5).""")

code("""rows = list(csv.DictReader(open(ROOT / "submission_outputs" / "reliability_test.csv", newline="", encoding="utf-8")))
stored = {r["image_id"]: r for r in rows}
with open(ROOT / "data" / "prepared" / "ladder-500" / "manifest.csv", newline="") as fh:
    manifest = {r["image_id"]: r for r in csv.DictReader(fh)}
worst_id = min(stored, key=lambda k: float(stored[k]["f1"]))
good_id = "particlelocseg-ladder-00000-noise-09"
if good_id not in manifest or float(stored[good_id]["f1"]) < 0.9:
    good_id = max((k for k in stored if k.endswith("noise-11")), key=lambda k: float(stored[k]["f1"]))

def load_img(iid):
    return read_sample(ROOT / "data" / "prepared" / "ladder-500", manifest[iid])

for iid in (good_id, worst_id):
    image, xy = load_img(iid)
    r = method.detect(image)
    m = localization_metrics(r["xy"], xy, 2.0)
    f = method.reliability_features(image)
    feat_diff = max(abs(f[k] - float(stored[iid][k])) for k in method.FEATURES)
    print(f"{iid}: live F1 {m['f1']:.4f} (stored {float(stored[iid]['f1']):.4f}) | live n_det {len(r['xy'])} "
          f"| stored reliability {float(stored[iid]['reliability']):.3f} | max feature diff {feat_diff:.2e}")

# unreliable-regions overlay for the worst test image
image, xy = load_img(worst_id)
r = method.detect(image)
lo, hi = np.percentile(image, [1, 99])
enh = gaussian_filter((image - lo) / max(hi - lo, 1e-12), method.DETECTOR_DEFAULT["sigma"])
conf = np.asarray(r["confidence"], float)
fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), constrained_layout=True)
ax[0].imshow(enh, cmap="gray")
ax[0].scatter(xy[:, 0], xy[:, 1], s=60, facecolors="none", edgecolors="lime", lw=0.8, label="reference")
ax[0].scatter(r["xy"][:, 0], r["xy"][:, 1], s=8, c="magenta", label="predicted")
ax[0].set_title(f"{worst_id}\\nF1={float(stored[worst_id]['f1']):.3f}, reliability={float(stored[worst_id]['reliability']):.2f}")
ax[0].legend(fontsize=8, loc="lower left"); ax[0].set_axis_off()
ax[1].imshow(enh, cmap="gray")
sc = ax[1].scatter(r["xy"][:, 0], r["xy"][:, 1], s=14, c=conf, cmap="viridis", vmin=0, vmax=1)
low = conf < 0.5
ax[1].scatter(r["xy"][low, 0], r["xy"][low, 1], s=50, facecolors="none", edgecolors="red", lw=1.0)
ax[1].set_title(f"unreliable regions: per-column confidence\\nred ring: conf < 0.5 (n={int(low.sum())})")
ax[1].set_axis_off(); fig.colorbar(sc, ax=ax[1], shrink=0.7)
plt.show()""")

md("""## 4. Official evaluation outputs: selective curve and error versus coverage

Read directly from the official evaluator outputs (`submission_outputs/eval_ladder_test/selective.csv`).""")

code("""sel = list(csv.DictReader(open(ROOT / "submission_outputs" / "eval_ladder_test" / "selective.csv", newline="")))
cov = [float(s["coverage"]) for s in sel]
fail = [float(s["accepted_failure_rate"]) for s in sel]
err = [float(s["mean_error_px"]) for s in sel]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), constrained_layout=True)
ax[0].plot(cov, fail, "o-", color="#1f77b4"); ax[0].set(xlabel="coverage", ylabel="accepted-image failure rate", title="Selective evaluation (test, 4848)")
ax[1].plot(cov, err, "o-", color="#1f77b4"); ax[1].axhline(float(sel[-1]["mean_error_px"]), color="red", ls=":", label="full coverage")
ax[1].set(xlabel="coverage", ylabel="mean matched error (px)", title="Error versus retained-image coverage"); ax[1].legend(fontsize=8)
plt.show()
print("Official selective.csv (test):", [(round(c, 2), round(f_, 5), round(e_, 4)) for c, f_, e_ in zip(cov, fail, err)])""")

md("""## 5. Experimental transfer (10 images, approximate references)

Detector performance transfers (F1 0.950, 0.26 px, no image below F1 0.8), but the learned
reliability **does not** show a significant ranking correlation (+0.285, p = 0.43, n = 10) and
all images pass — a negative result reported in the write-up. The worst-F1 image (00007, 14 extra
columns) is ranked 8/10 by reliability.""")

code("""exp = res["experimental_per_image"]
print(f"{'image':>8s} {'F1':>6s} {'err_px':>7s} {'FP':>3s} {'FN':>3s} {'reliability':>11s} {'heuristic':>9s}")
for r in sorted(exp, key=lambda x: x["f1"]):
    print(f"{r['image_id'].split('-')[-2]:>8s} {r['f1']:6.3f} {r['mean_error_px']:7.3f} {r['fp']:3d} {r['fn']:3d} "
          f"{r['reliability']:11.3f} {r['heuristic']:9.3f}")
rho = spearmanr([r["reliability"] for r in exp], [r["f1"] for r in exp])[0]
print("\\nSpearman(reliability, F1) on 10 experimental images: %+.3f" % rho)
fig, ax = plt.subplots(figsize=(6.2, 4.4), constrained_layout=True)
ax.scatter([r["reliability"] for r in exp], [r["f1"] for r in exp])
for r in exp:
    ax.annotate(r["image_id"].split("-")[-2], (r["reliability"], r["f1"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set(xlabel="learned reliability (synthetic-trained)", ylabel="true experimental F1", title=f"Experimental transfer: Spearman {rho:+.2f} (n=10)")
plt.show()""")

md("""## 6. Saved figures

`submission_outputs/figures/` contains the five figures used in the write-up
(fig1 reliability, fig2 detector comparison, fig3 examples + unreliable regions, fig4 experimental
transfer, fig5 noise breakdown).""")

code("""for name in ("fig1_reliability.png", "fig2_detector_comparison.png", "fig5_noise_breakdown.png"):
    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    ax.imshow(plt.imread(ROOT / "submission_outputs" / "figures" / name))
    ax.set_title(name); ax.axis("off")
    plt.show()""")

md("""## 7. Failure discussion and scientific interpretation

- **Synthetic failures are noise-dominated.** 33 of 47 failed test images are at noise-11 and 11 at
  noise-10; noise-11 pooled F1 is 0.922 with 2191 missing vs 1614 extra columns, while noise-00 is
  0.992. The lowest-F1 test image (shown live above) is correctly flagged (reliability 0.39), but 11
  of 47 failures still receive reliability >= 0.9.
- **Experimental worst case.** Image 00007 has F1 0.901 with 14 extra columns yet reliability 0.94:
  synthetic-trained confidence misses this failure.
- **Why confidence does not transfer.** Raw contrast is 9.8e3-2.1e4 on experimental images vs <=100
  on synthetic, and near-zero noise produces SNR up to 1e24 in saturated synthetic images. We
  replaced raw contrast by relative contrast and log-SNR; experimental ranking improved from ~0.03
  to +0.28, still non-significant with 10 images.
- **What the data do and do not show.** They show that Gaussian enhancement with frozen settings
  improves pooled detection/localization on synthetic scenes and the 10 experimental images, and
  that a pixel-only reliability score ranks held-out synthetic images and supports selective review.
  They do not show that reliability transfers to experimental images, that ParticleLocSeg has a
  physical per-image calibration, or that matches to approximate references establish exact atomic
  positions (synthetic scenes are procedural Gaussian lattices, not a dose simulation).
- **Disclosure.** An exploration-era configuration (sigma=1.2, md=3, th=0.20) was compared on the
  test split before the final validation-selected configuration (sigma=1.5, md=2, th=0.15); both are
  reported in Section 1, and the final configuration was selected on validation only.""")

md("""## 8. Reproduce everything

```bash
python -m pip install -e '.[synthetic]' && python -m pip install "scikit-learn==1.9.1"
# data preparation: see docs/REPRODUCIBILITY.md (ParticleLocSeg, CC BY 4.0)
python experiments/exp_detector_v2.py        # validation-only detector sweep
python experiments/eval_final_candidates.py  # final candidate evaluation on test/experimental
python experiments/rel_v3_models.py          # reliability model comparison
python experiments/build_submission.py --workers 4   # rebuild submission_outputs (~5 min)
```
See `docs/SUMMARY_1.18.md` (2-page write-up), `docs/VIDEO_SCRIPT_1.18.md`, `docs/REPRODUCIBILITY.md`.""")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.12"}},
          "cells": []}
    ns = {"__name__": "__main__"}
    exec_n = 0
    os.chdir(ROOT)
    for c in cells:
        cell = {"cell_type": c["cell_type"], "metadata": {}, "source": c["source"]}
        if c["cell_type"] == CODE:
            exec_n += 1
            src = "".join("" if line.lstrip().startswith("%matplotlib") else line for line in c["source"])
            buf = io.StringIO()
            imgs = []
            orig_show = plt.show

            def capture_show(*a, **k):
                for num in plt.get_fignums():
                    fig = plt.figure(num)
                    b = io.BytesIO(); fig.savefig(b, format="png", bbox_inches="tight", dpi=110)
                    imgs.append(base64.b64encode(b.getvalue()).decode("ascii"))
                plt.close("all")

            plt.show = capture_show
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(src, f"<cell {exec_n}>", "exec"), ns)
            finally:
                plt.show = orig_show
            outs = []
            text = buf.getvalue()
            if text:
                outs.append({"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)})
            for im in imgs:
                outs.append({"output_type": "display_data", "data": {"image/png": im, "text/plain": ["<Figure>"]},
                             "metadata": {}})
            cell["execution_count"] = exec_n
            cell["outputs"] = outs
            print(f"cell {exec_n}: {len(text)} chars stdout, {len(imgs)} figures")
        nb["cells"].append(cell)
    NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", NB_PATH, "cells", len(nb["cells"]))


if __name__ == "__main__":
    main()
