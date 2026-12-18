#!/usr/bin/env python3
"""Release self-check for the Challenge 1.18 submission (v3).

Runs three groups of checks and exits non-zero if any fails:

  A. Numbers   - the frozen headline tables in submission_outputs_v3/results_v3.json
                 are compared against the constants reported in README / docs;
                 the MD5/size table in the same file is checked against the shipped files.
  B. Artifacts - the shipped evaluation CSVs are cross-checked against the scores
                 (row and class counts, pooled F1 / error recomputed from per-image rows,
                 reliability Spearman / AUROC / selective curves recomputed from the
                 per-image reliability table, sparsity scan, prediction-CSV contract).
                 Needs only the Python standard library + numpy.
  C. Smoke     - the frozen v3 detector + reliability model are executed end to end on a
                 synthetic 128x128 lattice image: 3 checkpoints -> ensemble heatmap ->
                 decode -> 140 reliability features -> calibrated score.
                 Runs only if torch, scikit-learn and joblib are importable; otherwise
                 prints SKIP lines (not a failure).  The NumPy/SciPy-only classical fallback
                 is always executed.

Usage:  python scripts/verify_results.py [--no-model]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "submission_outputs_v3"
SUB = ROOT / "submission_v3"

RESULTS = []


def check(name, cond, detail=""):
    ok = bool(cond)
    RESULTS.append((ok, name, detail))
    line = ("PASS " if ok else "FAIL ") + name
    if detail:
        line += " | " + str(detail)
    print(line, flush=True)
    return ok


def skip(name, why):
    print(f"SKIP {name} | {why}", flush=True)


def near(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_first_col(path, col):
    """Stream one string column from a (large) CSV without holding the whole file."""
    vals = []
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        idx = header.index(col)
        for row in rd:
            vals.append(row[idx])
    return vals


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    ranks = np.empty(len(a), dtype=float)
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    return float((rx * ry).sum() / math.sqrt((rx * rx).sum() * (ry * ry).sum()))


def auroc(y_true, scores):
    """Mann-Whitney AUROC; y_true = 1 for the positive (failure) class."""
    y = np.asarray(y_true, dtype=bool)
    r = rankdata(scores)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pooled_eval(per_image_rows):
    tp = sum(int(r["tp"]) for r in per_image_rows)
    fp = sum(int(r["fp"]) for r in per_image_rows)
    fn = sum(int(r["fn"]) for r in per_image_rows)
    dsum = sum(float(r["matched_distance_sum_px"]) for r in per_image_rows
               if r.get("matched_distance_sum_px", "") != "")
    f1 = 2.0 * tp / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    err = dsum / tp if tp else float("nan")
    n_fail = sum(1 for r in per_image_rows if float(r["f1"]) < 0.8)
    return {"n": len(per_image_rows), "tp": tp, "fp": fp, "fn": fn, "precision": prec,
            "recall": rec, "f1": f1, "mean_error_px": err, "n_fail": n_fail}


# --------------------------------------------------------------------------- A. numbers
def _pick(rows, key):
    hit = [r for r in rows if key in r["method"].lower()]
    assert len(hit) == 1, (key, len(hit))
    return hit[0]


def check_numbers():
    print("\n== A. Reported numbers (submission_outputs_v3/results_v3.json) ==")
    data = json.loads((OUT / "results_v3.json").read_text(encoding="utf-8"))
    head = data["headline"]

    def table(rows, label, key, exp):
        r = _pick(rows, key)
        for field, want in exp.items():
            if field == "n_fail":
                check(f"{label} {r['method'].split(':')[0]}: n_fail == {want}",
                      int(r[field]) == want, f"got {r[field]}")
            else:
                tol = 5e-7 if abs(want) > 1 else 5e-5
                check(f"{label} {r['method'].split(':')[0]}: {field} == {want:.6f}",
                      near(r[field], want, tol), f"got {r[field]:.6f}")

    # ---- ladder-500 test, 4,848 images
    table(head["test_4848"], "test", "heatmap v3",
          {"f1": 0.992117, "precision": 0.991811, "recall": 0.992424,
           "mean_error_px": 0.278338, "n_fail": 26})
    table(head["test_4848"], "test", "v2 baseline",
          {"f1": 0.978258, "precision": 0.988196, "recall": 0.968519,
           "mean_error_px": 0.407826, "n_fail": 47})
    table(head["test_4848"], "test", "classical_v3",
          {"f1": 0.980005, "precision": 0.985456, "recall": 0.974614,
           "mean_error_px": 0.373641, "n_fail": 48})
    # ---- validation, 1,152 images
    table(head["validation_1152"], "val", "heatmap v3",
          {"f1": 0.991931, "precision": 0.992094, "recall": 0.991768,
           "mean_error_px": 0.274070, "n_fail": 7})
    table(head["validation_1152"], "val", "v2 baseline",
          {"f1": 0.979224, "precision": 0.989366, "recall": 0.969288,
           "mean_error_px": 0.399584, "n_fail": 14})
    table(head["validation_1152"], "val", "classical_v3",
          {"f1": 0.981261, "precision": 0.987114, "recall": 0.975476,
           "mean_error_px": 0.360840, "n_fail": 12})
    # ---- experimental, 10 images
    table(head["experimental_10"], "exp", "heatmap v3",
          {"f1": 0.973574, "precision": 0.951087, "recall": 0.997151,
           "mean_error_px": 0.165577, "n_fail": 0})
    table(head["experimental_10"], "exp", "v2 baseline",
          {"f1": 0.950207, "precision": 0.923387, "recall": 0.978632,
           "mean_error_px": 0.260404, "n_fail": 0})
    table(head["experimental_10"], "exp", "classical_v3",
          {"f1": 0.955326, "precision": 0.922975, "recall": 0.990028,
           "mean_error_px": 0.233912, "n_fail": 0})

    # ---- controls (starter raw / starter Gaussian 1.0 / raw control)
    ctl = data["controls_and_fallbacks"]
    for key, label, exp_test, exp_exp in [
        ("starter_raw", "starter raw", (0.828818, 0.738385, 1327), (0.943554, 0.410285, 0)),
        ("starter_gauss1.0", "starter Gaussian 1.0", (0.955824, 0.460918, 126), (0.927350, 0.260934, 0)),
        ("tuned_raw", "raw control (md3, th0.20)", (0.658850, 0.739660, 2111), (0.943604, 0.414653, 0)),
    ]:
        t = ctl[key]["test"]; e = ctl[key]["experimental"]
        check(f"control {label}: test f1 / err / fails",
              near(t["f1"], exp_test[0]) and near(t["err"], exp_test[1]) and t["n_fail"] == exp_test[2],
              f"got {t['f1']:.6f} / {t['err']:.6f} / {t['n_fail']}")
        check(f"control {label}: experimental f1 / err / fails",
              near(e["f1"], exp_exp[0]) and near(e["err"], exp_exp[1]) and e["n_fail"] == exp_exp[2],
              f"got {e['f1']:.6f} / {e['err']:.6f} / {e['n_fail']}")

    # ---- noise ladder (test)
    pn = data["test_per_noise"]
    v3_f1 = [0.99931, 0.99919, 0.99891, 0.99889, 0.99821, 0.99762,
             0.99682, 0.99571, 0.99361, 0.98948, 0.98251, 0.95521]
    v3_fail = [0] * 10 + [4, 22]
    check("noise ladder: 12 levels x 404 test images",
          len(pn) == 12 and all(e["n"] == 404 for e in pn),
          f"{len(pn)} levels, n per level {sorted({e['n'] for e in pn})}")
    check("noise ladder: heatmap v3 per-noise F1 matches README table",
          all(near(e["heatmap_v3"]["f1"], want, 1e-5) for e, want in zip(pn, v3_f1)),
          "max dev %.2e" % max(abs(e["heatmap_v3"]["f1"] - want) for e, want in zip(pn, v3_f1)))
    check("noise ladder: heatmap v3 failures 0x10 + 4 + 22 = 26",
          [e["heatmap_v3"]["fail"] for e in pn] == v3_fail
          and sum(e["heatmap_v3"]["fail"] for e in pn) == 26)
    check("noise ladder: control failure totals 47 (v2 baseline) / 48 (classical_v3)",
          sum(e["baseline"]["fail"] for e in pn) == 47
          and sum(e["classical_v3"]["fail"] for e in pn) == 48)

    # ---- reliability
    rel = data["reliability"]
    comp = rel["comparison_test"]
    cal = comp["v5_calibrated_delivered"]; raw = comp["v5_raw"]
    check("reliability test: calibrated Spearman == 0.6378", near(cal["spearman"], 0.6378, 1e-4),
          f"got {cal['spearman']}")
    check("reliability test: raw Spearman == 0.6311", near(raw["spearman"], 0.6311, 1e-4),
          f"got {raw['spearman']}")
    check("reliability test: AUROC(failure) == 0.9996 (raw and calibrated)",
          near(cal["auc_fail"], 0.9996, 1e-4) and near(raw["auc_fail"], 0.9996, 1e-4),
          f"cal {cal['auc_fail']}, raw {raw['auc_fail']}")
    check("reliability test: AP 0.9484 / MAE 0.0042 (calibrated); AP 0.9505 / MAE 0.0041 (raw)",
          near(cal["ap_fail"], 0.9484, 1e-4) and near(cal["mae_f1"], 0.0042, 1e-5)
          and near(raw["ap_fail"], 0.9505, 1e-4) and near(raw["mae_f1"], 0.0041, 1e-5))
    check("reliability test: high-confidence (>=0.90) failures == 0 calibrated, 1 raw",
          cal["hc_fail_total"] == 0 and raw["hc_fail_total"] == 1)
    check("reliability test: exactly one raw hc failure, 00301-noise-11 at 0.9017 -> 0.8996",
          len(rel["test_hc_failures"]["v5_raw"]) == 1
          and rel["test_hc_failures"]["v5_raw"][0]["image_id"] == "particlelocseg-ladder-00301-noise-11"
          and near(rel["test_hc_failures"]["v5_raw"][0]["score"], 0.9017, 1e-4)
          and rel["test_hc_failures"]["v5_calibrated"] == [])
    sel = rel["per_model_detail"]["v5_calibrated_delivered"]["selective"]
    sel95 = [s for s in sel if s["cov"] < 1.0]
    check("reliability test: selective failure rate 0 at 25/50/75/90/95% coverage",
          len(sel95) == 5 and all(s["failures"] == 0 for s in sel95)
          and [s["accepted"] for s in sel95] == [1212, 2424, 3636, 4364, 4606]
          and sel[-1]["failures"] == 26,
          "coverage " + ",".join(f"{s['cov']:.2f}" for s in sel)
          + " failures " + ",".join(str(s["failures"]) for s in sel))
    sc = rel["delivered_selective_official_cli"]
    check("reliability test (official CLI): 0 fails at 25/50/75%, 0.536% at 100%, yield 0.9946",
          all(near(s["accepted_failure_rate"], 0.0) for s in sc[:3])
          and near(sc[3]["accepted_failure_rate"], 0.005363, 1e-5)
          and near(sc[3]["reliable_yield"], 0.9946, 1e-4))
    check("reliability: tie diagnostic 79.39% F1==1.0 and continuous Spearman ceiling 0.7068 (test)",
          near(rel["tie_diagnostic"]["test"]["frac_f1_exact_one"], 0.7939, 1e-4)
          and near(rel["tie_diagnostic"]["test"]["continuous_ceiling_spearman"], 0.7068, 1e-4))
    check("reliability experimental: calibrated rho +0.2531 (n=10, n.s.); raw +0.2364 (p=0.51)",
          near(cal["exp_spearman"], 0.2531, 1e-4)
          and near(rel["v5_exp"]["spearman"], 0.2364, 1e-4)
          and rel["v5_exp"]["spearman_p_asym"] > 0.05
          and rel["v5_exp"]["n_fail"] == 0)
    cc = rel["column_confidence_validation"]
    check("per-column confidence (heatmap peak height): AUROC 0.9913; matched frac 0.449 -> 1.000",
          near(cc["auroc_peak_height_for_matched"], 0.9913, 1e-4)
          and near(cc["bins"][0]["matched_frac"], 0.4494, 1e-3)
          and near(cc["bins"][-1]["matched_frac"], 1.0, 1e-6))
    ap = data["archive_provenance"]
    check("declared external archive: 10,000 images, MD5 475a89a9..., holdout F1 0.997594 / 0.205739 px",
          ap["n_images"] == 10000
          and ap["source_md5"] == "475a89a994b175cf422228c4970fd1f2"
          and near(ap["archive_holdout_500_best_pt_step4501"]["f1"], 0.997594, 1e-6)
          and near(ap["archive_holdout_500_best_pt_step4501"]["mean_error_px"], 0.205739, 1e-6))

    # ---- provenance hashes: every shipped file matches the table in results_v3.json
    bad = []
    for relpath, meta in data["files"].items():
        p = ROOT / relpath
        if not p.exists():
            bad.append(f"{relpath}: missing")
            continue
        raw_bytes = p.read_bytes()
        if len(raw_bytes) != meta["bytes"] or hashlib.md5(raw_bytes).hexdigest() != meta["md5"]:
            bad.append(f"{relpath}: hash mismatch")
    check(f"provenance: MD5 + size of all {len(data['files'])} files in results_v3.json match shipped copies",
          not bad, "; ".join(bad))


# ------------------------------------------------------------------------- B. artifacts
def check_artifacts():
    print("\n== B. Shipped artifacts (CSV cross-checks) ==")
    data = json.loads((OUT / "results_v3.json").read_text(encoding="utf-8"))

    # ---- test split (4,848 images)
    per_test = read_csv_rows(OUT / "eval_ladder_test" / "per_image.csv")
    s_test = json.loads((OUT / "eval_ladder_test" / "summary.json").read_text(encoding="utf-8"))
    allm = s_test["methods"]["participant"]["all_images"]
    m = pooled_eval(per_test)
    check("test per_image.csv: 4,848 rows, 26 images with F1 < 0.8",
          m["n"] == 4848 and m["n_fail"] == 26, f"n={m['n']} fails={m['n_fail']}")
    check("test pooled counts: TP 295,512 / FP 2,440 / FN 2,256",
          (m["tp"], m["fp"], m["fn"]) == (295512, 2440, 2256), f"{m['tp']}/{m['fp']}/{m['fn']}")
    check("test pooled from per_image.csv: F1 0.992117, P 0.991811, R 0.992424, err 0.278338 px",
          near(m["f1"], 0.992117, 5e-7) and near(m["precision"], 0.991811, 5e-7)
          and near(m["recall"], 0.992424, 5e-7) and near(m["mean_error_px"], 0.278338, 5e-6),
          f"F1 {m['f1']:.6f} P {m['precision']:.6f} R {m['recall']:.6f} err {m['mean_error_px']:.6f}")
    check("test summary.json (official CLI) agrees with the recomputation",
          all(near(m[k], allm[k], 5e-7) for k in ("precision", "recall", "f1", "mean_error_px"))
          and (m["tp"], m["fp"], m["fn"]) == (allm["tp"], allm["fp"], allm["fn"]))
    frac_one = sum(1 for r in per_test if float(r["f1"]) == 1.0) / len(per_test)
    check("test: 79.39% of images have F1 == 1.000",
          near(frac_one, 0.7939, 5e-4), f"got {100 * frac_one:.2f}%")

    # predictions CSV contract (21 MB; streaming read of the two needed columns)
    pred_test = OUT / "predictions_ladder_test_v3.csv"
    ids = read_first_col(pred_test, "image_id")
    confs = read_first_col(pred_test, "image_confidence")
    check("predictions_ladder_test_v3.csv: 297,952 rows over 4,848 images",
          len(ids) == 297952 and len(set(ids)) == 4848, f"{len(ids)} rows, {len(set(ids))} images")
    check("predictions_ladder_test_v3.csv: same image set as eval per_image.csv",
          set(ids) == {r["image_id"] for r in per_test})
    c0 = float(confs[0])
    per_img = {}
    for i, c in zip(ids, confs):
        per_img.setdefault(i, c)
        if per_img[i] != c:
            per_img[i] = None
    const = all(v is not None for v in per_img.values())
    vals = [float(v) for v in per_img.values() if v is not None]
    finite = all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals)
    check("predictions_ladder_test_v3.csv: image_confidence constant per image, finite, in [0, 1]",
          const and finite, f"{len(vals)} images, range [{min(vals):.6f}, {max(vals):.6f}]")
    empty_rows = sum(1 for i in range(len(ids)) if i > 0 and ids[i] == ids[i - 1])  # sanity only
    del empty_rows
    check("predictions CSV rows == TP + FP of the official evaluation (no rows dropped)",
          len(ids) == m["tp"] + m["fp"], f"{len(ids)} vs {m['tp'] + m['fp']}")

    # ---- experimental (10 images)
    per_exp = read_csv_rows(OUT / "eval_experimental" / "per_image.csv")
    s_exp = json.loads((OUT / "eval_experimental" / "summary.json").read_text(encoding="utf-8"))
    allexp = s_exp["methods"]["participant"]["all_images"]
    e = pooled_eval(per_exp)
    check("experimental per_image.csv: 10 rows, 0 failures, TP 700 / FP 36 / FN 2",
          e["n"] == 10 and e["n_fail"] == 0 and (e["tp"], e["fp"], e["fn"]) == (700, 36, 2),
          f"n={e['n']} fails={e['n_fail']} TP/FP/FN {e['tp']}/{e['fp']}/{e['fn']}")
    check("experimental pooled from per_image.csv: F1 0.973574, P 0.951087, R 0.997151, err 0.165577 px",
          near(e["f1"], 0.973574, 5e-7) and near(e["precision"], 0.951087, 5e-7)
          and near(e["recall"], 0.997151, 5e-7) and near(e["mean_error_px"], 0.165577, 5e-6),
          f"F1 {e['f1']:.6f} P {e['precision']:.6f} R {e['recall']:.6f} err {e['mean_error_px']:.6f}")
    check("experimental summary.json agrees with the recomputation",
          all(near(e[k], allexp[k], 5e-7) for k in ("precision", "recall", "f1", "mean_error_px"))
          and (e["tp"], e["fp"], e["fn"]) == (allexp["tp"], allexp["fp"], allexp["fn"]))
    exp_ids = read_first_col(OUT / "predictions_experimental_v3.csv", "image_id")
    check("predictions_experimental_v3.csv: 736 rows over the 10 experimental images",
          len(exp_ids) == 736 and len(set(exp_ids)) == 10
          and set(exp_ids) == {r["image_id"] for r in per_exp},
          f"{len(exp_ids)} rows, {len(set(exp_ids))} images")
    check("experimental: predictions rows == TP + FP (736 == 700 + 36)",
          len(exp_ids) == e["tp"] + e["fp"])
    all_f1 = [float(r["f1"]) for r in per_exp]
    check("experimental per-image F1 range 0.9324..0.9868 (all pass)",
          near(min(all_f1), 0.9324, 1e-4) and near(max(all_f1), 0.9868, 1e-4),
          f"{min(all_f1):.4f}..{max(all_f1):.4f}")

    # ---- validation (1,152 images)
    per_val = read_csv_rows(OUT / "eval_validation" / "per_image.csv")
    v = pooled_eval(per_val)
    check("validation per_image.csv: 1,152 rows, 7 failures, F1 0.991931, err 0.274070 px",
          v["n"] == 1152 and v["n_fail"] == 7 and near(v["f1"], 0.991931, 5e-7)
          and near(v["mean_error_px"], 0.274070, 5e-6),
          f"n={v['n']} fails={v['n_fail']} F1 {v['f1']:.6f} err {v['mean_error_px']:.6f}")

    # ---- reliability table (test)
    rel_rows = read_csv_rows(OUT / "reliability_test_v3.csv")
    f1 = np.array([float(r["f1_hm"]) for r in rel_rows])
    sc = np.array([float(r["score_v5_cal"]) for r in rel_rows])
    sraw = np.array([float(r["score_v5"]) for r in rel_rows])
    fail = f1 < 0.8
    check("reliability_test_v3.csv: 4,848 rows, 26 failures", len(f1) == 4848 and int(fail.sum()) == 26)
    rho_cal = spearman(sc, f1); rho_raw = spearman(sraw, f1)
    check("recomputed Spearman(score, F1): calibrated 0.6378, raw 0.6311",
          near(rho_cal, 0.6378, 5e-4) and near(rho_raw, 0.6311, 5e-4),
          f"cal {rho_cal:.4f}, raw {rho_raw:.4f}")
    auc_cal = auroc(fail, -sc); auc_raw = auroc(fail, -sraw)  # lower score => more likely to fail
    check("recomputed AUROC(failure): calibrated 0.9996, raw 0.9996",
          near(auc_cal, 0.9996, 5e-4) and near(auc_raw, 0.9996, 5e-4),
          f"cal {auc_cal:.4f}, raw {auc_raw:.4f}")
    hc = int((fail & (sc >= 0.9)).sum())
    check("high-confidence failures (score >= 0.90 & F1 < 0.80) == 0 (calibrated)",
          hc == 0, f"count {hc}; max failure score {sc[fail].max():.4f}")
    check("all 26 failure scores < 0.90 and the 4,793 images >= 0.90 contain none",
          bool((sc[fail] < 0.9).all()) and int((sc >= 0.9).sum()) == 4793,
          f"n>=0.90 {int((sc >= 0.9).sum())}")
    order = np.lexsort((np.array([r["image_id"] for r in rel_rows]), -sc))
    sel_ok = True
    sel_desc = []
    for cov in (0.25, 0.50, 0.75, 0.90, 0.95):
        k = int(math.ceil(len(sc) * cov))
        keep = order[:k]
        nf = int(fail[keep].sum())
        sel_ok &= (nf == 0)
        sel_desc.append(f"{int(cov * 100)}%:{nf}")
    check("recomputed selective failure count at 25/50/75/90/95% coverage == 0",
          sel_ok, " ".join(sel_desc))
    check("recomputed reliable yield at 100% == 0.9946 (26 failures / 4,848)",
          near(1.0 - fail.mean(), 0.9946, 1e-4), f"{1.0 - fail.mean():.4f}")

    # ---- sparsity scan cache and failure taxonomy
    sp = read_csv_rows(OUT / "figures" / "fig4_test_sparsity.csv")
    z = np.array([float(r["zero_frac"]) for r in sp]); sf1 = np.array([float(r["f1"]) for r in sp])
    sparse = z >= 0.85
    check("sparsity scan: 131/4,848 test images have >=85% exact-zero pixels",
          len(sp) == 4848 and int(sparse.sum()) == 131, f"{int(sparse.sum())}")
    check("all 26 failures are sparse images; 26/131 sparse fail, 0/4,717 others fail",
          int((sf1 < 0.8).sum()) == 26 and int((sparse & (sf1 < 0.8)).sum()) == 26
          and int((~sparse & (sf1 < 0.8)).sum()) == 0,
          f"sparse fail {int((sparse & (sf1 < 0.8)).sum())}/131, others fail {int((~sparse & (sf1 < 0.8)).sum())}")

    # ---- experimental reliability table (n = 10; non-significant ranking, no transfer claim)
    er = read_csv_rows(OUT / "reliability_experimental_v3.csv")
    ef1 = np.array([float(r["f1_hm"]) for r in er]); esc = np.array([float(r["score_v5_cal"]) for r in er])
    check("reliability_experimental_v3.csv: 10 images, all pass (F1 0.932-0.987)",
          len(er) == 10 and bool((ef1 >= 0.8).all()) and near(ef1.min(), 0.9324, 1e-3)
          and near(ef1.max(), 0.9868, 1e-3), f"F1 {ef1.min():.4f}..{ef1.max():.4f}")
    rho_e = spearman(esc, ef1)
    check("experimental reliability ranking: Spearman +0.2531 (NOT significant at n = 10)",
          near(rho_e, 0.2531, 5e-3), f"got {rho_e:+.4f}")

    # ---- verification summary shipped with the predictions
    vp = json.loads((OUT / "verification_predictions.json").read_text(encoding="utf-8"))
    check("verification_predictions.json: contract passed for both prediction files",
          vp["all_passed"] is True
          and vp["predictions"][0]["n_rows"] == 297952 and vp["predictions"][0]["n_images"] == 4848
          and vp["predictions"][1]["n_rows"] == 736 and vp["predictions"][1]["n_images"] == 10
          and vp["predictions"][0]["missing_ids"] == 0 and vp["predictions"][1]["missing_ids"] == 0)

    # ---- starter harness still works (NumPy/SciPy) and the classical fallback runs
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(SUB))
    from atoms_challenge.metrics import match_coordinates, localization_metrics
    pairs, errs = match_coordinates([[0.4, 0], [-0.5, 0]], [[0, 0], [1.2, 0]], 1.0)
    lm = localization_metrics([[2, 0]], [[1, 0]])
    check("starter scorer atoms_challenge.metrics: max-cardinality matching + metrics work",
          len(pairs) == 2 and near(lm["mean_error_px"], 1.0), f"pairs {len(pairs)}")
    img = synthetic_lattice()
    import classical_v3_fallback as CF
    t0 = time.time()
    xy_c = CF.find_atoms(img)
    ok_c = (xy_c.ndim == 2 and xy_c.shape[1] == 2 and len(xy_c) >= 20
            and np.isfinite(xy_c).all() and xy_c.min() >= 0 and xy_c.max() <= 127)
    check("classical_v3 fallback (NumPy/SciPy only) detects the synthetic lattice",
          ok_c, f"{len(xy_c)} columns in {time.time() - t0:.2f} s")


# ----------------------------------------------------------------------------- C. smoke
def synthetic_lattice(seed=0):
    """Deterministic 128x128 synthetic lattice for smoke testing (not challenge data)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:128, 0:128].astype(float)
    img = np.zeros((128, 128), dtype=float)
    for cy in (14.0, 25.0, 36.0, 47.0, 58.0, 69.0, 80.0, 91.0, 102.0, 113.0):
        for cx in (16.0, 27.0, 38.0, 49.0, 60.0, 71.0, 82.0, 93.0, 104.0, 115.0):
            img += 0.8 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 1.2 ** 2))
    img += 0.03 * rng.standard_normal((128, 128))
    return img


def check_model_smoke(no_model=False):
    print("\n== C. End-to-end model smoke test (synthetic 128x128 lattice) ==")
    if no_model:
        skip("model smoke test", "--no-model requested")
        return
    missing = []
    for mod in ("torch", "sklearn", "joblib"):
        try:
            __import__(mod)
        except Exception as exc:  # pragma: no cover - depends on environment
            missing.append(f"{mod} ({type(exc).__name__})")
    if missing:
        skip("model smoke test", "optional packages not installed: " + ", ".join(missing)
             + "; install with: pip install -r submission_v3/requirements.txt")
        return

    sys.path.insert(0, str(SUB))
    import torch
    import detector_hm as DH
    import method as M

    img = synthetic_lattice()
    t0 = time.time()
    det = DH.detect(img, return_heatmap=True)
    t_det = time.time() - t0
    hm = det["heatmap"]; xy = np.asarray(det["xy"], float); conf = np.asarray(det["confidence"], float)
    check("heatmap ensemble: 128x128 heatmap, finite, non-trivial",
          hm.shape == (128, 128) and np.isfinite(hm).all() and float(hm.max()) > 0.35,
          f"range [{hm.min():.3f}, {hm.max():.3f}] in {t_det:.2f} s")
    check("decode: column coordinates (N,2) finite, inside [0,127], N >= 20",
          xy.ndim == 2 and xy.shape[1] == 2 and len(xy) >= 20 and np.isfinite(xy).all()
          and xy.min() >= 0.0 and xy.max() <= 127.0, f"N={len(xy)}")
    check("decode: per-column confidence (heatmap peak height) in (0.35, 1]",
          conf.shape == (len(xy),) and bool(((conf > 0.35) & (conf <= 1.0 + 1e-9)).all()),
          f"range [{conf.min():.3f}, {conf.max():.3f}]")
    check("decode: n_det == len(xy)", int(det["n_det"]) == len(xy))

    t0 = time.time()
    res = M.detect(img)
    t_full = time.time() - t0
    check("method.detect (frozen v3 entry point): n_det matches detector_hm.detect",
          int(res["n_det"]) == len(xy) and np.array_equal(np.asarray(res["xy"]), xy)
          and np.array_equal(np.asarray(res["confidence"]), conf),
          f"n_det={res['n_det']}, full call {t_full:.2f} s including feature extraction")
    check("method.detect: image_confidence finite and in [0, 1]",
          math.isfinite(res["image_confidence"]) and 0.0 <= res["image_confidence"] <= 1.0,
          f"image_confidence={res['image_confidence']:.6f}")

    feats = M.reliability_features(img, det=det)
    check("reliability features: 140 pixel-only features, all finite",
          len(feats) == 140 and all(math.isfinite(v) for v in feats.values()), f"n={len(feats)}")
    raw_score = M.reliability_score(img, det=det, features=feats)
    cfg = json.loads((SUB / "models" / "v5_config.json").read_text(encoding="utf-8"))
    rel_cfg = cfg.get("reliability", cfg)
    all_names = list(rel_cfg.get("all_v5_names", []))
    req_names = list(rel_cfg.get("feature_names", []))
    check("model config: v5_config.json feature layout matches method.V5_NAMES (140)",
          len(all_names) == 140 and all_names == list(M.V5_NAMES) and req_names == all_names)
    check("reliability score: calibrated output finite, in [0, 1], deterministic vs method.detect",
          math.isfinite(raw_score) and 0.0 <= raw_score <= 1.0
          and near(raw_score, res["image_confidence"], 1e-12),
          f"residual score={raw_score:.6f}, method.detect={res['image_confidence']:.6f}")
    check("3 checkpoints loaded, 29,481 parameters each",
          len(DH._models) == 3
          and all(sum(p.numel() for p in m.parameters()) == 29481 for m, _ck, _cfg in DH._models),
          f"params {[sum(p.numel() for p in m.parameters()) for m, _ck, _cfg in DH._models]}")
    del torch


def main():
    ap = argparse.ArgumentParser(description="Verify the frozen v3 results and artifacts.")
    ap.add_argument("--no-model", action="store_true", help="skip the optional torch/sklearn smoke test")
    args = ap.parse_args()
    t0 = time.time()
    print("verify_results.py - Challenge 1.18 'Can we trust the atoms?' (v3)")
    print(f"repository root: {ROOT.name}/  (python {sys.version.split()[0]}, numpy {np.__version__})")
    check_numbers()
    check_artifacts()
    check_model_smoke(no_model=args.no_model)
    n_fail = sum(1 for ok, _n, _d in RESULTS if not ok)
    n_pass = len(RESULTS) - n_fail
    print("\n" + "=" * 72)
    print(f"SUMMARY: {n_pass} passed, {n_fail} failed  ({time.time() - t0:.1f} s)")
    if n_fail:
        print("FAILED checks:")
        for ok, name, detail in RESULTS:
            if not ok:
                print(f"  - {name} | {detail}")
        print("RESULT: FAIL")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
