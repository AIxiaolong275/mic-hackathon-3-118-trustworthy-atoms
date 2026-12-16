# -*- coding: utf-8 -*-
"""Model family comparison for the reliability regressor on the chosen detector's F1
(validation-trained, scene-grouped OOF; held-out test reported; experimental not used
for selection)."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from rel_v3_final import enc, RAW_FEATURES  # noqa: E402

CACHE = ROOT / "experiments" / "cache_rel_v2"


def sp(a, b):
    return float(spearmanr(a, b)[0])


def main():
    val = json.load(open(CACHE / "validation.json", encoding="utf-8"))
    test = json.load(open(CACHE / "test.json", encoding="utf-8"))
    exp = json.load(open(CACHE / "experimental.json", encoding="utf-8"))
    yv = np.array([r["f1"] for r in json.load(open(ROOT / "experiments" / "val_f1_final_det.json", encoding="utf-8"))])
    fct = json.load(open(ROOT / "experiments" / "final_candidate_test.json", encoding="utf-8"))
    bt = {r["image_id"]: r["f1"] for r in fct["test"]["chosen_s1.5_md2_th0.15"]["per_image"]}
    be = {r["image_id"]: r["f1"] for r in fct["experimental"]["chosen_s1.5_md2_th0.15"]["per_image"]}
    yt = np.array([bt[r["image_id"]] for r in test]); ye = np.array([be[r["image_id"]] for r in exp])
    Xv = np.array([enc(r["features"], r["extra"]) for r in val], float)
    Xt = np.array([enc(r["features"], r["extra"]) for r in test], float)
    Xe = np.array([enc(r["features"], r["extra"]) for r in exp], float)
    groups = np.array([r["group_id"] for r in val])

    def mk_models():
        return {
            "hgb_d2_m40": lambda: make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
                max_iter=200, max_depth=2, learning_rate=0.05, min_samples_leaf=40, random_state=0)),
            "hgb_d2_m20": lambda: make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
                max_iter=200, max_depth=2, learning_rate=0.05, min_samples_leaf=20, random_state=0)),
            "hgb_d3_m20": lambda: make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
                max_iter=200, max_depth=3, learning_rate=0.05, min_samples_leaf=20, random_state=0)),
            "hgb_leaf15": lambda: make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
                max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                l2_regularization=1.0, random_state=0)),
            "hgb_leaf7": lambda: make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
                max_iter=250, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=20,
                l2_regularization=1.0, random_state=0)),
            "rf_d8": lambda: RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=4,
                                                   random_state=0, n_jobs=2),
            "et_dNone": lambda: ExtraTreesRegressor(n_estimators=400, min_samples_leaf=4, random_state=0, n_jobs=2),
            "gbr_d2": lambda: GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05,
                                                        subsample=0.8, random_state=0),
            "gbr_d1": lambda: GradientBoostingRegressor(n_estimators=300, max_depth=1, learning_rate=0.05,
                                                        subsample=0.8, random_state=0),
        }

    rows = []
    for name, mk in mk_models().items():
        oof = {}
        for nsp in (5, 10):
            o = np.full(len(yv), np.nan)
            for a, b in GroupKFold(n_splits=nsp).split(Xv, groups=groups):
                o[b] = np.clip(mk().fit(Xv[a], yv[a]).predict(Xv[b]), 0, 1)
            oof[nsp] = o
        m = mk().fit(Xv, yv)
        pt = np.clip(m.predict(Xt), 0, 1); pe = np.clip(m.predict(Xe), 0, 1)
        rec = dict(name=name, oof5=sp(oof[5], yv), oof10=sp(oof[10], yv), test=sp(pt, yt), exp=sp(pe, ye),
                   val_in=sp(np.clip(m.predict(Xv), 0, 1), yv))
        rows.append(rec); print(rec, flush=True)
    print("\nranked by (oof5+oof10):")
    for r in sorted(rows, key=lambda x: -(x["oof5"] + x["oof10"]))[:5]:
        print(r)


if __name__ == "__main__":
    main()
