# -*- coding: utf-8 -*-
"""Follow-up on cached reliability features: choose a principled model by scene-grouped
OOF on validation, then report held-out test + experimental transfer, selective curves,
and calibration. Does NOT tune on experimental.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from exp_rel_v2 import load_split, feature_matrix, spearman  # noqa: E402


def select_curve(rows, scores, covs=(0.25, 0.5, 0.75, 1.0), thr=0.8):
    order = sorted(range(len(rows)), key=lambda i: (-scores[i], rows[i]["image_id"]))
    out = []
    for c in covs:
        n = max(1, int(np.ceil(len(order) * c)))
        acc = order[:n]
        fail = sum(rows[i]["f1"] < thr for i in acc)
        out.append(dict(cov=round(n / len(order), 3), fail_rate=round(fail / n, 5),
                        yield_=round((n - fail) / len(order), 4),
                        mean_f1=round(float(np.mean([rows[i]["f1"] for i in acc])), 4)))
    return out


def calibrate(rows, scores, edges=(0, 0.8, 0.9, 0.95, 0.98, 0.99, 1.01)):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        idx = [i for i, s in enumerate(scores) if a <= s < b]
        if idx:
            out.append(dict(lo=a, hi=b, n=len(idx), pred=round(float(np.mean([scores[i] for i in idx])), 3),
                            true_f1=round(float(np.mean([rows[i]["f1"] for i in idx])), 3),
                            fail=round(float(np.mean([rows[i]["f1"] < 0.8 for i in idx])), 3)))
    return out


def main():
    tr = load_split("validation"); te = load_split("test"); ex = load_split("experimental")
    ytr = np.array([r["f1"] for r in tr]); yte = np.array([r["f1"] for r in te]); yex = np.array([r["f1"] for r in ex])
    groups = np.array([r["group_id"] for r in tr])

    MODES = ("orig", "log", "rel", "rel2")
    out = []
    for mode in MODES:
        Xtr = feature_matrix(tr, mode); Xte = feature_matrix(te, mode); Xex = feature_matrix(ex, mode)
        for depth in (2, 3):
            for msl in (20, 40):
                def mk():
                    return make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
                        max_iter=200, max_depth=depth, learning_rate=0.05,
                        min_samples_leaf=msl, random_state=0))
                oofs = {}
                for nsp in (5, 10):
                    oof = np.full(len(ytr), np.nan)
                    for a, b in GroupKFold(n_splits=nsp).split(Xtr, groups=groups):
                        oof[b] = np.clip(mk().fit(Xtr[a], ytr[a]).predict(Xtr[b]), 0, 1)
                    oofs[nsp] = oof
                m = mk().fit(Xtr, ytr)
                pte = np.clip(m.predict(Xte), 0, 1); pex = np.clip(m.predict(Xex), 0, 1)
                rec = dict(mode=mode, depth=depth, msl=msl,
                           val_oof5=spearman(oofs[5], ytr), val_oof10=spearman(oofs[10], ytr),
                           val_in=spearman(np.clip(m.predict(Xtr), 0, 1), ytr),
                           test=spearman(pte, yte), exp=spearman(pex, yex))
                out.append(rec)
                print(rec)
    # pick by val_oof10 (mean of 5/10 ranking check)
    out.sort(key=lambda r: -(r["val_oof5"] + r["val_oof10"]))
    print("\nTop by OOF:")
    for r in out[:6]:
        print(r)
    best = out[0]
    # report details for a chosen candidate set
    for choice in [(r["mode"], r["depth"], r["msl"]) for r in out[:3]] + [("log", 2, 20), ("orig", 3, 20)]:
        mode, depth, msl = choice
        Xtr = feature_matrix(tr, mode); Xte = feature_matrix(te, mode); Xex = feature_matrix(ex, mode)
        m = make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
            max_iter=200, max_depth=depth, learning_rate=0.05, min_samples_leaf=msl, random_state=0)).fit(Xtr, ytr)
        pte = np.clip(m.predict(Xte), 0, 1); pex = np.clip(m.predict(Xex), 0, 1)
        print(f"\n=== choice {choice} test_sp={spearman(pte,yte):.4f} exp_sp={spearman(pex,yex):.4f}")
        print("  test selective:", select_curve(te, pte))
        print("  test calib:", calibrate(te, pte))
        print("  exp range:", [round(float(x), 3) for x in (pex.min(), pex.max())])
    (ROOT / "experiments" / "rel_v2_followup.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
