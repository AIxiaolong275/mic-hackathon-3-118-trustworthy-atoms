# -*- coding: utf-8 -*-
"""Build all submission artifacts for 1.18 from the frozen final method.

Final method (frozen on ladder-500 validation; see experiments/exp_detector_v2.py and
experiments/rel_v3_models.py):
  * detector: sigma=1.5, min_distance=2, threshold=0.15 (validation-selected by pooled F1,
    tie-break failures, then error; an earlier exploration-era sigma=1.2 config is kept
    below only as a disclosed comparison)
  * reliability: ExtraTreesRegressor on 19 scale-invariant pixel features, trained on the
    1152 validation images to predict the final detector's per-image F1.

Outputs (under submission_outputs/):
  predictions_ladder_test_tuned.csv / predictions_experimental_tuned.csv
  eval_ladder_test/{summary.json, per_image.csv, selective.csv}
  eval_experimental/{summary.json, per_image.csv, selective.csv}
  results.json, reliability_test.csv, figures/*.png
Run:  python experiments/build_submission.py [--workers 4]
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "submission"))

DATA500 = ROOT / "data" / "prepared" / "ladder-500"
DATAEXP = ROOT / "data" / "prepared" / "experimental"
OUT = ROOT / "submission_outputs"
FIG = OUT / "figures"

FINAL = "final_gauss1.5_md2"
CONFIGS = {
    "starter_raw": dict(sigma=0.0, min_distance=4, threshold=0.25),
    "starter_gauss1.0": dict(sigma=1.0, min_distance=4, threshold=0.25),
    "tuned_raw": dict(sigma=0.0, min_distance=3, threshold=0.20),
    "tuned_gauss1.2_md3": dict(sigma=1.2, min_distance=3, threshold=0.20),
    "tuned_gauss1.5_md3": dict(sigma=1.5, min_distance=3, threshold=0.15),
    "final_gauss1.5_md2": dict(sigma=1.5, min_distance=2, threshold=0.15),
}
LONG_LABELS = {
    "starter_raw": "starter raw",
    "starter_gauss1.0": "starter gauss 1.0",
    "tuned_raw": "tuned raw (control)",
    "tuned_gauss1.2_md3": "gauss 1.2 md3 th.20\n(exploration)",
    "tuned_gauss1.5_md3": "gauss 1.5 md3 th.15",
    "final_gauss1.5_md2": "FINAL gauss 1.5\nmd2 th.15",
}


# --------------------------------------------------------------------------- workers
def _clean_metrics(m):
    out = {}
    for k, v in m.items():
        if isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating, float)):
            out[k] = float(v) if np.isfinite(v) else None
        elif v is None:
            out[k] = None
        else:
            out[k] = v
    return out


def _process_chunk(args):
    split, rows = args
    import method
    from atoms_challenge.data import read_sample
    from atoms_challenge.metrics import localization_metrics
    data = DATAEXP if split == "experimental" else DATA500
    recs = []
    for r in rows:
        image, xy = read_sample(data, r)
        rec = {"image_id": r["image_id"], "group_id": r["group_id"],
               "noise_level": r["noise_level"], "domain": r.get("domain", ""), "det": {}}
        for name, kw in CONFIGS.items():
            d = method.detect(image, **kw)
            m = _clean_metrics(localization_metrics(d["xy"], xy, 2.0))
            m["image_confidence"] = float(d["image_confidence"])
            rec["det"][name] = m
        rec["features"] = {k: float(v) for k, v in method.reliability_features(image).items()}
        recs.append(rec)
    return recs


def _run_parallel(jobs, workers):
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for recs in ex.map(_process_chunk, jobs):
            out.extend(recs)
    return out


# --------------------------------------------------------------------------- helpers
def pooled(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    return {"n_images": len(rows), "tp": int(tp), "fp": int(fp), "fn": int(fn),
            "precision": tp / (tp + fp) if tp + fp else (1.0 if not fn else 0.0),
            "recall": tp / (tp + fn) if tp + fn else 1.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
            "mean_error_px": (sum(r["matched_distance_sum_px"] for r in rows) / tp) if tp else None}


def sel_curve(rows, score_key, covs=(0.25, 0.5, 0.75, 1.0), minimum_f1=0.8):
    order = sorted(range(len(rows)), key=lambda i: (-rows[i][score_key], rows[i]["image_id"]))
    out = []
    for c in covs:
        n = max(1, int(np.ceil(len(rows) * c)))
        acc = [rows[i] for i in order[:n]]
        fail = sum(r["f1"] < minimum_f1 for r in acc)
        p = pooled(acc)
        out.append({"requested_coverage": c, "coverage": n / len(rows), "accepted_images": n,
                    "total_images": len(rows), "accepted_failure_rate": fail / n,
                    "reliable_yield": (n - fail) / len(rows),
                    "precision": p["precision"], "recall": p["recall"], "f1": p["f1"],
                    "mean_error_px": p["mean_error_px"]})
    return out


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan"), float("nan")
    r = spearmanr(a[ok], b[ok])
    return float(r[0]), float(r[1])


def cluster_bootstrap_spearman(recs, score_key, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    groups = {}
    for i, r in enumerate(recs):
        groups.setdefault(r["group_id"], []).append(i)
    gkeys = list(groups)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(gkeys), size=len(gkeys))
        idx = []
        for g in pick:
            idx.extend(groups[gkeys[g]])
        sc = [recs[i][score_key] for i in idx]; y = [recs[i]["f1"] for i in idx]
        rho = spearmanr(sc, y)[0]
        if np.isfinite(rho):
            vals.append(float(rho))
    return {"mean": float(np.mean(vals)), "p025": float(np.percentile(vals, 2.5)),
            "p975": float(np.percentile(vals, 97.5)), "n_boot": int(len(vals))}


def summarise(recs, name):
    mets = []
    for r in recs:
        m = dict(r["det"][name]); m["image_id"] = r["image_id"]; m["group_id"] = r["group_id"]
        mets.append(m)
    p = pooled(mets)
    errs = [m["mean_error_px"] for m in mets if m["mean_error_px"] is not None]
    return {"pooled": p, "fail_images": int(sum(m["f1"] < 0.8 for m in mets)),
            "n_images": len(mets), "mean_median_error_px": float(np.median(errs)) if errs else None,
            "selective_heuristic": sel_curve(mets, "image_confidence")}


def build_rel_rows(recs, scores, key):
    rows = []
    for r, s in zip(recs, scores):
        m = dict(r["det"][FINAL])
        rows.append({"image_id": r["image_id"], "group_id": r["group_id"], "noise_level": r["noise_level"],
                     "reliability": float(s), "heuristic": m["image_confidence"],
                     "f1": m["f1"], "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
                     "matched_distance_sum_px": m["matched_distance_sum_px"],
                     "mean_error_px": m["mean_error_px"], key: float(s)})
    return rows


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    import csv as _csv
    import method
    from atoms_challenge.data import read_manifest, read_sample
    from atoms_challenge.run import evaluate as official_evaluate, write_csv

    def read_rows(path, split):
        out = []
        with open(path, newline="") as fh:
            for r in _csv.DictReader(fh):
                if r["split"] == split:
                    out.append(r)
        return out

    val_rows = read_rows(DATA500 / "manifest.csv", "validation")
    test_rows = read_rows(DATA500 / "manifest.csv", "test")
    exp_rows = read_rows(DATAEXP / "manifest.csv", "test")
    print("rows", len(val_rows), len(test_rows), len(exp_rows), flush=True)

    jobs = [("validation", val_rows)] + [("test", test_rows[i:i + 120]) for i in range(0, len(test_rows), 120)] \
           + [("experimental", exp_rows)]
    all_recs = _run_parallel(jobs, args.workers)
    n_v, n_t = len(val_rows), len(test_rows)
    val_recs = all_recs[:n_v]; test_recs = all_recs[n_v:n_v + n_t]; exp_recs = all_recs[n_v + n_t:]
    print("detect+features done", round(time.time() - t0), "s", flush=True)

    # ---- detector comparison on validation and test
    res = {"metadata": {
        "final_config": FINAL, "final_config_params": CONFIGS[FINAL],
        "selection_rule": "validation-only: max pooled validation F1; tie-break fewer failed images; then lower mean error",
        "disclosure": "An earlier config (sigma=1.2, md=3, th=0.20) was compared on the test split during "
                      "exploration; the final config was selected on the validation split only and the earlier "
                      "config is reported as 'tuned_gauss1.2_md3 (exploration)'.",
        "hand_labels": LONG_LABELS,
        "n_images": {"validation": n_v, "test": n_t, "experimental": len(exp_rows)},
        "split_note": "ladder-500: validation 96 scenes / 1152 images, test 404 scenes / 4848 images (deterministic "
                      "hash split in the starter data.py). Experimental: 10 images, approximate references."},
        "configs": CONFIGS}
    res["detector_comparison"] = {}
    for name in CONFIGS:
        res["detector_comparison"][name] = {
            "config": CONFIGS[name],
            "validation": summarise(val_recs, name),
            "test": summarise(test_recs, name),
        }
        s_v = res["detector_comparison"][name]["validation"]; s_t = res["detector_comparison"][name]["test"]
        print(f"{name:22s} val F1={s_v['pooled']['f1']:.4f} fail={s_v['fail_images']:3d} | "
              f"test F1={s_t['pooled']['f1']:.4f} err={s_t['pooled']['mean_error_px']:.4f} "
              f"fail={s_t['fail_images']}", flush=True)
    fin_val = res["detector_comparison"][FINAL]["validation"]
    fin_test = res["detector_comparison"][FINAL]["test"]
    res["final_detector"] = {
        "validation": fin_val, "test": fin_test,
        "experimental": summarise(exp_recs, FINAL),
    }
    # per-noise breakdown (final vs starter gauss)
    def by_noise(recs, name):
        out = {}
        for r in recs:
            m = r["det"][name]
            out.setdefault(r["noise_level"], []).append(m)
        return {k: {"n": len(v), "f1": pooled(v)["f1"], "precision": pooled(v)["precision"],
                    "recall": pooled(v)["recall"], "mean_error_px": pooled(v)["mean_error_px"],
                    "fail": int(sum(x["f1"] < 0.8 for x in v)),
                    "fp": int(sum(x["fp"] for x in v)), "fn": int(sum(x["fn"] for x in v))}
                for k, v in sorted(out.items())}
    res["by_noise_test"] = {"final": by_noise(test_recs, FINAL),
                            "starter_gauss1.0": by_noise(test_recs, "starter_gauss1.0"),
                            "tuned_gauss1.2_md3": by_noise(test_recs, "tuned_gauss1.2_md3")}

    # ---- reliability model: features from validation, target = final-detector F1
    Feat = method.FEATURES
    Xv = np.array([[r["features"][k] for k in Feat] for r in val_recs], float)
    Xt = np.array([[r["features"][k] for k in Feat] for r in test_recs], float)
    Xe = np.array([[r["features"][k] for k in Feat] for r in exp_recs], float)
    yv = np.array([r["det"][FINAL]["f1"] for r in val_recs], float)
    yt = np.array([r["det"][FINAL]["f1"] for r in test_recs], float)
    ye = np.array([r["det"][FINAL]["f1"] for r in exp_recs], float)
    groups = np.array([r["group_id"] for r in val_recs])

    # OOF (scene-grouped) for the validation estimate
    from sklearn.model_selection import GroupKFold
    oof = {}
    for nsp in (5, 10):
        o = np.full(len(yv), np.nan)
        for a, b in GroupKFold(n_splits=nsp).split(Xv, groups=groups):
            o[b] = np.clip(method.fit_reliability_model(Xv[a], yv[a]).predict(Xv[b]), 0, 1)
        oof[nsp] = o
    model = method.fit_reliability_model(Xv, yv)
    pv = np.clip(model.predict(Xv), 0, 1)
    pt = np.clip(model.predict(Xt), 0, 1)
    pe = np.clip(model.predict(Xe), 0, 1)
    print(f"reliability: val in-sample {sp(pv, yv)[0]:+.3f} oof5 {sp(oof[5], yv)[0]:+.3f} "
          f"oof10 {sp(oof[10], yv)[0]:+.3f} | test {sp(pt, yt)[0]:+.3f} | exp {sp(pe, ye)[0]:+.3f}",
          flush=True)

    val_rel = build_rel_rows(val_recs, pv, "reliability")
    test_rel = build_rel_rows(test_recs, pt, "reliability")
    exp_rel = build_rel_rows(exp_recs, pe, "reliability")

    def rel_stats(rows, y, oof_scores=None, boot=False):
        rho_l, p_l = sp([r["reliability"] for r in rows], y)
        rho_h, p_h = sp([r["heuristic"] for r in rows], y)
        rec = {"n": len(rows), "spearman_learned": rho_l, "spearman_learned_p": p_l,
               "spearman_heuristic": rho_h, "spearman_heuristic_p": p_h,
               "selective_learned": sel_curve(rows, "reliability"),
               "selective_heuristic": sel_curve(rows, "heuristic"),
               "full_coverage": pooled(rows)}
        if oof_scores is not None:
            rec["val_in_sample_spearman"] = rho_l
            rec["val_oof5_spearman"] = sp(oof[5], y)[0]
            rec["val_oof10_spearman"] = sp(oof[10], y)[0]
            rec["note"] = "OOF = scene-grouped GroupKFold on validation; in-sample is a fit diagnostic only."
        if boot:
            rec["cluster_bootstrap_spearman_ci95"] = cluster_bootstrap_spearman(rows, "reliability", 1000)
            byg = {}
            for r in rows:
                byg.setdefault(r["group_id"], []).append((r["reliability"], r["f1"]))
            rec["scene_mean_spearman"] = sp([np.mean([a for a, _ in v]) for v in byg.values()],
                                            [np.mean([b for _, b in v]) for v in byg.values()])[0]
            rec["per_noise_spearman"] = {}
            for nl in sorted({r["noise_level"] for r in rows}):
                sub = [r for r in rows if r["noise_level"] == nl]
                rec["per_noise_spearman"][nl] = sp([r["reliability"] for r in sub], [r["f1"] for r in sub])[0]
        return rec

    res["reliability"] = {
        "validation": rel_stats(val_rel, yv, oof_scores=True),
        "test": rel_stats(test_rel, yt, boot=True),
        "experimental": {**rel_stats(exp_rel, ye),
                         "experimental_failures": int(sum(ye < 0.8)),
                         "experimental_note": "10 images, approximate references; all images pass F1>=0.8, so the "
                                              "selective curve has no information; Spearman measures ranking only."},
    }
    # calibration bins on test
    edges = [0, 0.8, 0.9, 0.95, 0.98, 0.99, 1.01]
    bins = []
    for a, b in zip(edges[:-1], edges[1:]):
        rr = [r for r in test_rel if a <= r["reliability"] < b]
        if rr:
            bins.append({"lo": a, "hi": b, "n": len(rr),
                         "mean_pred": float(np.mean([r["reliability"] for r in rr])),
                         "mean_true_f1": float(np.mean([r["f1"] for r in rr])),
                         "fail_rate": float(np.mean([r["f1"] < 0.8 for r in rr]))})
    res["reliability_calibration_test"] = bins
    # experimental per-image table
    res["experimental_per_image"] = [{"image_id": r["image_id"], "group_id": r["group_id"],
                                      "f1": r["f1"], "mean_error_px": r["mean_error_px"],
                                      "fp": r["fp"], "fn": r["fn"], "reliability": r["reliability"],
                                      "heuristic": r["heuristic"]} for r in exp_rel]
    res["experimental_detector"] = {name: summarise(exp_recs, name) for name in CONFIGS}

    # ---- prediction CSVs (final detector, image_confidence = learned reliability)
    rel_by_id_test = {r["image_id"]: r["reliability"] for r in test_rel}
    rel_by_id_exp = {r["image_id"]: r["reliability"] for r in exp_rel}
    for data, rows, relmap, split, fname in (
        (DATA500, test_rows, rel_by_id_test, "test", "predictions_ladder_test_tuned.csv"),
        (DATAEXP, exp_rows, rel_by_id_exp, "test", "predictions_experimental_tuned.csv"),
    ):
        out_rows = []
        for row in rows:
            image, _ = read_sample(data, row)
            r = method.detect(image, **CONFIGS[FINAL])
            r["image_confidence"] = float(relmap[row["image_id"]])
            out_rows.extend(method.prediction_rows(row["image_id"], r))
        p = OUT / fname
        write_csv(p, out_rows)
        eval_dir = OUT / f"eval_{'ladder_test' if 'ladder' in fname else 'experimental'}"
        official_evaluate(data, p, eval_dir, split=split, tolerance=2.0)
        print("wrote", p, "and official eval ->", eval_dir, flush=True)

    # ---- reliability CSV for test (all per-image data)
    import csv as csvmod
    with open(OUT / "reliability_test.csv", "w", newline="", encoding="utf-8") as fh:
        cols = ["image_id", "group_id", "noise_level", "reliability", "heuristic", "f1", "mean_error_px",
                "tp", "fp", "fn"] + Feat
        w = csvmod.DictWriter(fh, fieldnames=cols); w.writeheader()
        for rec, rr in zip(test_recs, test_rel):
            row = {"image_id": rec["image_id"], "group_id": rec["group_id"], "noise_level": rec["noise_level"],
                   "reliability": rr["reliability"], "heuristic": rr["heuristic"], "f1": rr["f1"],
                   "mean_error_px": rr["mean_error_px"], "tp": rr["tp"], "fp": rr["fp"], "fn": rr["fn"]}
            row.update({k: rec["features"][k] for k in Feat})
            w.writerow(row)

    make_figures(res, val_recs, test_recs, exp_recs, test_rel, exp_rel, method, read_sample,
                 official_evaluate, write_csv)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("done in %.0fs" % (time.time() - t0), flush=True)


# --------------------------------------------------------------------------- figures
def make_figures(res, val_recs, test_recs, exp_recs, test_rel, exp_rel, method, read_sample,
                 official_evaluate, write_csv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter

    C = CONFIGS; F = FINAL
    rel = np.array([r["reliability"] for r in test_rel]); f1 = np.array([r["f1"] for r in test_rel])
    rho = res["reliability"]["test"]["spearman_learned"]

    # ---- fig1: reliability & selective evaluation (2x2)
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.6), constrained_layout=True)
    ax[0, 0].scatter(rel, f1, s=5, alpha=0.25, c="#1f77b4", edgecolors="none")
    ax[0, 0].axhline(0.8, color="red", lw=1, ls="--")
    ax[0, 0].set(xlabel="Learned reliability (predicted F1)", ylabel="True per-image F1",
                 title=f"Test (4848): reliability vs truth (Spearman {rho:+.2f})")
    s_learn = res["reliability"]["test"]["selective_learned"]
    s_heur = res["reliability"]["test"]["selective_heuristic"]
    s_start = res["detector_comparison"]["starter_gauss1.0"]["test"]["selective_heuristic"]
    ax[0, 1].plot([s["coverage"] for s in s_start], [s["accepted_failure_rate"] for s in s_start], "o--", c="gray", label="starter heuristic (gauss 1.0)")
    ax[0, 1].plot([s["coverage"] for s in s_heur], [s["accepted_failure_rate"] for s in s_heur], "s-", c="#ff7f0e", label="local-prominence heuristic")
    ax[0, 1].plot([s["coverage"] for s in s_learn], [s["accepted_failure_rate"] for s in s_learn], "o-", c="#1f77b4", label="learned reliability")
    ax[0, 1].set(xlabel="Accepted image coverage", ylabel="Accepted-image failure rate (F1 < 0.8)", ylim=(-0.01, 0.45),
                 title="Selective evaluation on test (4848 images)")
    ax[0, 1].legend(fontsize=8)
    bins = res["reliability_calibration_test"]
    x = np.arange(len(bins)); w = 0.38
    ax[1, 0].bar(x - w / 2, [b["mean_pred"] for b in bins], w, label="mean predicted F1", color="#2ca02c")
    ax[1, 0].bar(x + w / 2, [b["mean_true_f1"] for b in bins], w, label="mean true F1", color="#9467bd")
    for i, b in enumerate(bins):
        ax[1, 0].text(i, 1.005, f"n={b['n']}", ha="center", fontsize=7)
    ax[1, 0].set_xticks(x); ax[1, 0].set_xticklabels([f"[{b['lo']:.2f},{b['hi']:.2f})" for b in bins], fontsize=7)
    ax[1, 0].set(ylim=(0.5, 1.06), ylabel="F1", title="Calibration of learned reliability (test)")
    ax[1, 0].legend(fontsize=8)
    # error vs coverage (mean matched error of accepted images)
    for s, lab, col, mk in ((s_learn, "learned reliability", "#1f77b4", "o-"), (s_heur, "heuristic", "#ff7f0e", "s-"),
                            (s_start, "starter heuristic", "gray", "o--")):
        ax[1, 1].plot([d["coverage"] for d in s], [d["mean_error_px"] for d in s], mk, c=col, label=lab)
    full_err = res["reliability"]["test"]["full_coverage"]["mean_error_px"]
    ax[1, 1].axhline(full_err, color="red", ls=":", lw=1, label=f"full coverage ({full_err:.3f} px)")
    ax[1, 1].set(xlabel="Accepted image coverage", ylabel="Mean matched error of accepted images (px)",
                 title="Error versus retained-image coverage")
    ax[1, 1].legend(fontsize=8)
    fig.savefig(FIG / "fig1_reliability.png", dpi=160); plt.close(fig)

    # ---- fig2: detector comparison bars on test
    names = list(CONFIGS)
    dc = res["detector_comparison"]
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)
    cols = ["#7f7f7f", "#ff7f0e", "#8c564b", "#9467bd", "#2ca02c", "#1f77b4"]
    xlabels = ["starter\nraw", "starter\ngauss 1.0", "tuned raw\n(control)", "gauss 1.2 md3\n(exploration)",
               "gauss 1.5 md3\nth.15", "FINAL\ngauss 1.5 md2"]
    ax[0].bar(xlabels, [dc[n]["test"]["pooled"]["f1"] for n in names], color=cols)
    ax[0].set(ylim=(0.6, 1.0), ylabel="Pooled F1", title="Test pooled F1 (4848 images)")
    for i, n in enumerate(names):
        ax[0].text(i, dc[n]["test"]["pooled"]["f1"] + 0.004, f"{dc[n]['test']['pooled']['f1']:.3f}", ha="center", fontsize=7)
    ax[1].bar(xlabels, [dc[n]["test"]["pooled"]["mean_error_px"] for n in names], color=cols)
    ax[1].set(ylabel="Mean matched error (px)", title="Localization error (matched only)")
    for i, n in enumerate(names):
        ax[1].text(i, dc[n]["test"]["pooled"]["mean_error_px"] + 0.01, f"{dc[n]['test']['pooled']['mean_error_px']:.3f}", ha="center", fontsize=7)
    ax[2].bar(xlabels, [dc[n]["test"]["fail_images"] for n in names], color=cols)
    ax[2].set(ylabel="Images with F1 < 0.8", title="Failed images (of 4848)")
    for i, n in enumerate(names):
        ax[2].text(i, dc[n]["test"]["fail_images"] + 12, f"{dc[n]['test']['fail_images']}", ha="center", fontsize=7)
    for a in ax:
        a.tick_params(axis="x", labelsize=6.5, labelrotation=12)
    fig.savefig(FIG / "fig2_detector_comparison.png", dpi=160); plt.close(fig)

    # ---- fig3: qualitative examples on test (good high-noise, worst F1), with unreliable regions
    test_rows = test_recs  # recs carry metrics
    by_id = {r["image_id"]: r for r in test_rows}
    noise_levels = sorted({r["noise_level"] for r in test_rows})
    hard = noise_levels[-1]
    good_rec = max((r for r in test_rows if r["noise_level"] == hard), key=lambda r: r["det"][F]["f1"])
    bad_rec = min(test_rows, key=lambda r: r["det"][F]["f1"])
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.6), constrained_layout=True)
    import csv as _csv
    with open(DATA500 / "manifest.csv", newline="") as fh:
        mrows = {r["image_id"]: r for r in _csv.DictReader(fh)}
    relmap = {r["image_id"]: r for r in test_rel}
    for row_i, rec in enumerate((good_rec, bad_rec)):
        row = mrows[rec["image_id"]]
        image, truth = read_sample(DATA500, row)
        r = method.detect(image, **C[F])
        lo, hi = np.percentile(image, [1, 99])
        scaled = (image - lo) / max(hi - lo, 1e-12)
        enh = gaussian_filter(scaled, C[F]["sigma"])
        conf = np.asarray(r["confidence"], float)
        axes[row_i, 0].imshow(image, cmap="gray"); axes[row_i, 0].set_title(f"original ({rec['noise_level']})")
        axes[row_i, 1].imshow(enh, cmap="gray"); axes[row_i, 1].set_title(f"enhanced (Gaussian sigma={C[F]['sigma']})")
        axes[row_i, 2].imshow(enh, cmap="gray")
        axes[row_i, 2].scatter(truth[:, 0], truth[:, 1], s=60, facecolors="none", edgecolors="lime", lw=0.8, label="reference")
        axes[row_i, 2].scatter(r["xy"][:, 0], r["xy"][:, 1], s=8, c="magenta", label="predicted")
        axes[row_i, 2].set_title(f"F1={rec['det'][F]['f1']:.3f}, err={rec['det'][F]['mean_error_px']:.2f}px\n"
                                 f"reliability={relmap[rec['image_id']]['reliability']:.2f}")
        if row_i == 0:
            axes[row_i, 2].legend(fontsize=7, loc="lower left")
        axes[row_i, 3].imshow(enh, cmap="gray")
        sc = axes[row_i, 3].scatter(r["xy"][:, 0], r["xy"][:, 1], s=12, c=conf, cmap="viridis", vmin=0, vmax=1)
        lowc = conf < 0.5
        if lowc.any():
            axes[row_i, 3].scatter(r["xy"][lowc, 0], r["xy"][lowc, 1], s=60, facecolors="none", edgecolors="red", lw=1.0)
        axes[row_i, 3].set_title(f"unreliable regions: per-column confidence\n(red ring: conf < 0.5, n={int(lowc.sum())})")
        for a in axes[row_i]:
            a.set_axis_off()
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 1)); sm.set_array([])
    fig.colorbar(sm, ax=axes[:, 3], shrink=0.6, label="per-column confidence")
    fig.savefig(FIG / "fig3_examples_synthetic.png", dpi=160); plt.close(fig)

    # ---- fig4: experimental transfer (2x2): best/worst F1 example, bars, scatter
    import csv as _csv2
    with open(DATAEXP / "manifest.csv", newline="") as fh:
        erows = {r["image_id"]: r for r in _csv2.DictReader(fh)}
    ex = sorted(exp_rel, key=lambda r: r["f1"])
    worst, best = ex[0], ex[-1]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), constrained_layout=True)
    for ax_i, rec in enumerate((best, worst)):
        row = erows[rec["image_id"]]
        image, truth = read_sample(DATAEXP, row)
        r = method.detect(image, **C[F])
        lo, hi = np.percentile(image, [1, 99])
        enh = gaussian_filter((image - lo) / max(hi - lo, 1e-12), C[F]["sigma"])
        axes[0, ax_i].imshow(enh, cmap="gray")
        axes[0, ax_i].scatter(truth[:, 0], truth[:, 1], s=55, facecolors="none", edgecolors="lime", lw=0.8, label="approx. reference")
        axes[0, ax_i].scatter(r["xy"][:, 0], r["xy"][:, 1], s=8, c="magenta", label="predicted")
        ax_t = ("best" if rec is best else "worst") + f" F1: exp-{rec['image_id'].split('-')[-2]}"
        axes[0, ax_i].set_title(f"{ax_t}\nF1={rec['f1']:.3f} err={rec['mean_error_px']:.2f}px reliability={rec['reliability']:.2f}")
        axes[0, ax_i].set_axis_off(); axes[0, ax_i].legend(fontsize=7, loc="lower left")
    labels = [r["image_id"].split("-")[-2] for r in ex]
    xs = np.arange(len(ex))
    axes[1, 0].bar(xs - 0.2, [r["f1"] for r in ex], 0.4, label="true F1", color="#9467bd")
    axes[1, 0].bar(xs + 0.2, [r["reliability"] for r in ex], 0.4, label="learned reliability", color="#2ca02c")
    axes[1, 0].set_xticks(xs); axes[1, 0].set_xticklabels(labels, fontsize=7)
    axes[1, 0].set(ylim=(0, 1.05), xlabel="experimental image id (sorted by F1)",
                   title="10 experimental images (synthetic-trained reliability)")
    axes[1, 0].legend(fontsize=8)
    rho_e = res["reliability"]["experimental"]["spearman_learned"]
    axes[1, 1].scatter([r["reliability"] for r in exp_rel], [r["f1"] for r in exp_rel], c="#1f77b4")
    for r in exp_rel:
        axes[1, 1].annotate(r["image_id"].split("-")[-2], (r["reliability"], r["f1"]), fontsize=6, xytext=(2, 2), textcoords="offset points")
    axes[1, 1].set(xlabel="Learned reliability (synthetic-trained)", ylabel="True experimental F1",
                   title=f"Experimental transfer: Spearman {rho_e:+.2f} (n=10; 0 failures at F1<0.8)")
    fig.savefig(FIG / "fig4_experimental_transfer.png", dpi=160); plt.close(fig)

    # ---- fig5: noise breakdown (final vs starter gauss 1.0)
    bn = res["by_noise_test"]
    levels = sorted(bn["final"])
    x = np.arange(len(levels)); w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), constrained_layout=True)
    axes[0].bar(x - w / 2, [bn["final"][k]["f1"] for k in levels], w, label="FINAL", color="#1f77b4")
    axes[0].bar(x + w / 2, [bn["starter_gauss1.0"][k]["f1"] for k in levels], w, label="starter gauss 1.0", color="#ff7f0e")
    axes[0].set_xticks(x); axes[0].set_xticklabels([k.replace("noise-", "n") for k in levels], fontsize=8)
    axes[0].set(ylim=(0.75, 1.01), xlabel="noise level", ylabel="pooled F1", title="Pooled F1 by noise level (test)")
    axes[0].legend(fontsize=8)
    axes[1].bar(x - w / 2, [bn["final"][k]["fp"] for k in levels], w, label="extra (FP)", color="#d62728")
    axes[1].bar(x + w / 2, [bn["final"][k]["fn"] for k in levels], w, label="missing (FN)", color="#8c564b")
    axes[1].set_xticks(x); axes[1].set_xticklabels([k.replace("noise-", "n") for k in levels], fontsize=8)
    axes[1].set(xlabel="noise level", ylabel="count", title="FINAL: extra vs missing columns by noise level")
    axes[1].legend(fontsize=8)
    fig.savefig(FIG / "fig5_noise_breakdown.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
