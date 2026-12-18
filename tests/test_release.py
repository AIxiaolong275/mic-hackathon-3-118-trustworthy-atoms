"""Release-integrity tests for the Challenge 1.18 v3 submission.

Fast, data-free checks on the shipped artifacts (stdlib + numpy). The optional end-to-end model test
is skipped when torch / scikit-learn / joblib are not installed. Full verification (all 108 checks)
lives in scripts/verify_results.py.
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "submission_outputs_v3"
SUB = ROOT / "submission_v3"


def _rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_results_json_is_valid_and_has_no_local_paths():
    text = (OUT / "results_v3.json").read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["metadata"]["matching_tolerance_px"] == 2.0
    assert data["metadata"]["failure_threshold_f1"] == 0.8
    bs = chr(92)
    for bad in ("D:" + bs, "C:" + bs, "Microscopy Hackathon 3", "attack/"):
        assert bad not in text, bad


def test_headline_numbers_match_frozen_constants():
    head = json.loads((OUT / "results_v3.json").read_text(encoding="utf-8"))["headline"]

    def pick(rows, key):
        hit = [r for r in rows if key in r["method"].lower()]
        assert len(hit) == 1
        return hit[0]

    t = pick(head["test_4848"], "heatmap v3")
    assert (t["f1"], t["precision"], t["recall"], t["mean_error_px"], t["n_fail"]) == pytest.approx(
        (0.992117, 0.991811, 0.992424, 0.278338, 26), abs=5e-6)
    b = pick(head["test_4848"], "v2 baseline")
    assert (b["f1"], b["mean_error_px"], b["n_fail"]) == pytest.approx((0.978258, 0.407826, 47), abs=5e-6)
    e = pick(head["experimental_10"], "heatmap v3")
    assert (e["f1"], e["mean_error_px"], e["n_fail"]) == pytest.approx((0.973574, 0.165577, 0), abs=5e-6)
    v = pick(head["validation_1152"], "heatmap v3")
    assert (v["f1"], v["mean_error_px"], v["n_fail"]) == pytest.approx((0.991931, 0.274070, 7), abs=5e-6)


def test_files_table_hashes_match_shipped_files():
    files = json.loads((OUT / "results_v3.json").read_text(encoding="utf-8"))["files"]
    assert len(files) == 10
    for rel, meta in files.items():
        raw = (ROOT / rel).read_bytes()
        assert len(raw) == meta["bytes"], rel
        assert hashlib.md5(raw).hexdigest() == meta["md5"], rel


def test_evaluation_csvs_agree_with_pooled_scores():
    for name, n, fails, f1, err in [
        ("eval_ladder_test", 4848, 26, 0.992117, 0.278338),
        ("eval_experimental", 10, 0, 0.973574, 0.165577),
        ("eval_validation", 1152, 7, 0.991931, 0.274070),
    ]:
        rows = _rows(OUT / name / "per_image.csv")
        assert len(rows) == n
        assert sum(float(r["f1"]) < 0.8 for r in rows) == fails
        tp = sum(int(r["tp"]) for r in rows)
        fp = sum(int(r["fp"]) for r in rows)
        fn = sum(int(r["fn"]) for r in rows)
        assert 2 * tp / (2 * tp + fp + fn) == pytest.approx(f1, abs=1e-5)
        dsum = sum(float(r["matched_distance_sum_px"]) for r in rows if r["matched_distance_sum_px"] != "")
        assert dsum / tp == pytest.approx(err, abs=1e-5)


def test_prediction_files_cover_every_image_and_fail_loudly():
    ids_test = [r["image_id"] for r in _rows(OUT / "eval_ladder_test" / "per_image.csv")]
    with open(OUT / "predictions_ladder_test_v3.csv", newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        seen = {}
        n = 0
        for row in rd:
            n += 1
            seen.setdefault(row["image_id"], set()).add(row["image_confidence"])
    assert n == 297952
    assert set(seen) == set(ids_test)
    assert all(len(v) == 1 for v in seen.values())
    assert all(math.isfinite(float(next(iter(v)))) and 0.0 <= float(next(iter(v))) <= 1.0
               for v in seen.values())
    ids_exp = [r["image_id"] for r in _rows(OUT / "eval_experimental" / "per_image.csv")]
    with open(OUT / "predictions_experimental_v3.csv", newline="", encoding="utf-8") as fh:
        exp_ids = {r["image_id"] for r in csv.DictReader(fh)}
    assert exp_ids == set(ids_exp) and len(ids_exp) == 10


def test_reliability_table_reproduces_key_claims():
    rows = _rows(OUT / "reliability_test_v3.csv")
    assert len(rows) == 4848
    f1 = np.array([float(r["f1_hm"]) for r in rows])
    sc = np.array([float(r["score_v5_cal"]) for r in rows])
    fail = f1 < 0.8
    assert int(fail.sum()) == 26
    # no failure at or above 0.90, and the best-scoring 95 % contain no failure
    assert int((fail & (sc >= 0.9)).sum()) == 0
    order = np.lexsort((np.array([r["image_id"] for r in rows]), -sc))
    k95 = int(math.ceil(len(sc) * 0.95))
    assert int(fail[order[:k95]].sum()) == 0
    assert int(fail[order].sum()) == 26
    # Spearman of the calibrated score with true F1 (tie-aware)
    def rank(a):
        o = np.argsort(a, kind="mergesort")
        r = np.empty(len(a))
        sa = a[o]
        i = 0
        while i < len(a):
            j = i
            while j + 1 < len(a) and sa[j + 1] == sa[i]:
                j += 1
            r[o[i:j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return r
    rs = np.corrcoef(rank(sc), rank(f1))[0, 1]
    assert abs(rs - 0.6378) < 5e-4


def test_sparse_failure_taxonomy_from_scan_cache():
    rows = _rows(OUT / "figures" / "fig4_test_sparsity.csv")
    assert len(rows) == 4848
    z = np.array([float(r["zero_frac"]) for r in rows])
    f = np.array([float(r["f1"]) for r in rows])
    sparse = z >= 0.85
    assert int(sparse.sum()) == 131
    assert int((sparse & (f < 0.8)).sum()) == 26
    assert int((~sparse & (f < 0.8)).sum()) == 0


def test_release_documents_and_figures_exist():
    for rel in ["README.md", "LICENSE", "NOTICE_ATTRIBUTION.md", "CITATION.cff", "requirements.txt",
                "submission_v3/method.py", "submission_v3/detector_hm.py", "submission_v3/decode.py",
                "submission_v3/model.py", "submission_v3/features_v4.py",
                "submission_v3/classical_v3_fallback.py",
                "submission_v3/models/reliability_v5.joblib", "submission_v3/models/v5_config.json",
                "submission_v3/models/arch_unet8d2_a_latest_step6000.pt",
                "submission_v3/models/ft_unet8d2_a_best_step601.pt",
                "submission_v3/models/unet8d2_a_best_step1738.pt",
                "docs/Final_Report.pdf", "docs/SUMMARY_1.18_v3.md", "docs/REPRODUCIBILITY.md",
                "docs/FIGURES.md", "docs/figures/hero.png", "docs/figures/architecture.png",
                "submission_outputs_v3/figures/fig1_example_v3.png",
                "submission_outputs_v3/figures/fig2_noise_ladder_v3.png",
                "submission_outputs_v3/figures/fig3_reliability_v3.png",
                "submission_outputs_v3/figures/fig4_failure_gallery_v3.png",
                "submission_outputs_v3/figures/fig5_experimental_v3.png",
                "scripts/verify_results.py", "scripts/make_figures_v3.py", "scripts/make_docs_figures.py"]:
        assert (ROOT / rel).is_file(), rel
    data = json.loads((OUT / "results_v3.json").read_text(encoding="utf-8"))
    assert len(data["archive_provenance"]["checkpoints"]) == 3


def test_classical_fallback_is_deterministic():
    if str(SUB) not in sys.path:
        sys.path.insert(0, str(SUB))
    import classical_v3_fallback as CF
    yy, xx = np.mgrid[0:128, 0:128].astype(float)
    img = np.zeros((128, 128))
    for cy in range(14, 120, 11):
        for cx in range(16, 120, 11):
            img += 0.8 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 1.2 ** 2))
    a = CF.find_atoms(img)
    b = CF.find_atoms(img)
    assert a.shape[1] == 2 and len(a) >= 50
    assert np.array_equal(a, b)
    assert np.isfinite(a).all() and a.min() >= 0 and a.max() <= 127


def test_v3_pipeline_smoke_if_dependencies_available():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")
    if str(SUB) not in sys.path:
        sys.path.insert(0, str(SUB))
    import method as M
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:128, 0:128].astype(float)
    img = np.zeros((128, 128))
    for cy in range(14, 120, 11):
        for cx in range(16, 120, 11):
            img += 0.8 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 1.2 ** 2))
    img += 0.03 * rng.standard_normal((128, 128))
    res = M.detect(img)
    assert res["n_det"] >= 20 and res["xy"].shape == (res["n_det"], 2)
    assert np.isfinite(res["xy"]).all()
    assert (res["confidence"] > 0.35).all() and (res["confidence"] <= 1.0 + 1e-9).all()
    assert math.isfinite(res["image_confidence"]) and 0.0 <= res["image_confidence"] <= 1.0
