"""Which copies stay, and which partial repeats go? Two LightGBM classifiers.

python -m dedup.models   ->   models/dedup.pkl  and the out-of-fold probabilities of b12 for both routes  dedup/b12_VERSION_oof.pkl
The models learn from the tables with the routes v1; for the counts of a second map (cd_*) the folds have no network of their own."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold

from common import FOLDS, load_pickle, run_pool, save_pickle, well_ids
from router.tracks import IMAGE_TYPES

SOURCES, MAPS = ("B", "D", "T"), ("cp", "cd")
COPIES = (["n"] + [f"src_{s}" for s in SOURCES] + ["len_rep", "len_min", "len_mean", "len_ratio", "x_rel", "x_range", "x_std", "tort", "y_top",
          "y_bot", "w", "depth_rel", "win_n_final", "win_n_groups", "win_n_extra", "win_K", "trk_final"]
          + [f"{f}_{s}" for f in ("win_n", "near", "trk") for s in SOURCES] + ["near_alt_max", "near_alt_min", "n_near_alt_max"]
          + [f"{m}_{f}" for m in MAPS for f in ("med", "mean", "max", "cov", "ge_n", "tm", "n_tm", "ge2", "q10", "q25", "q75", "q90")]
          + ["ink_mean", "ink_lo", "band_med", "band_mean", "band_q90", "wide_mean", "n_above", "d_above", "n_below", "d_below", "nb_max"]
          + list(IMAGE_TYPES) + ["fn_med", "fn_mean", "fn_max", "fn_gt_n"] + [f"nr_{s}_{f}" for s in SOURCES for f in ("med", "mean")]
          + ["nr_alt_max", "nr_alt_min", "n_nr_alt_max"] + [f"{m}_{f}" for m in MAPS for f in ("sur_mean", "sur_pos", "sur_med")]
          + ["j", "j_rel", "n_after", "len_j", "len_j_rel", "dx_mean", "dx_max", "dx_le1", "dx_eq", "com_rel", "cp_ge_j", "cp_j_tm", "cd_ge_j",
             "cd_j_tm", "cp_sur_j", "cd_sur_j"])
PARTIAL = ([f"src_{s}" for s in SOURCES] + ["rows", "cover_any", "cover_best", "n_part50", "p_rows", "len_rel", "p_cover", "p_ingroup", "unc_rows",
           "unc_run", "trim_parts", "trim_rows", "x_rel", "x_range", "tort", "y_top", "y_bot", "depth_rel", "w", "n_final", "n_groups", "win_K",
           "trk_final", "trk_pred", "trk_switched", "nn_med", "nn_mean"] + [f"win_n_{s}" for s in SOURCES]
           + ["ink_mean", "ink_min", "ink_q10", "ink_lo", "dark", "chroma", "R", "G", "B", "curv"]
           + [f"{a}_{s}" for s in SOURCES for a in ("ag4", "ag2")] + ["p_ink_mean", "p_ink_lo", "p_dark", "p_curv"]
           + [f"{m}_{f}" for m in MAPS for f in ("med", "mean", "q10", "q90", "cov", "sur_pos", "sur_mean", "drop_ok")] + list(IMAGE_TYPES))
COLUMNS = dict(copies=COPIES, partial=PARTIAL)


def read(task):
    """{copies, partial: table} of a well, task: (SET_VERSION, id)"""
    name, wid = task
    out = dict(zip(COLUMNS, load_pickle(f"dedup/{name}/{wid}.pkl")))
    if name[:-3] in FOLDS and len(out["partial"]):
        out["partial"][[c for c in PARTIAL if c.startswith("cd_")]] = np.nan
    return out


def load(name):
    """the tables of all wells of a set"""
    tables = run_pool(read, [(name, wid) for wid in well_ids(name[:-3])])
    return {k: pd.concat([t[k] for t in tables if len(t[k])], ignore_index=True) for k in COLUMNS}


def fit(tables, columns):
    d = pd.concat(tables)
    d = d[d.label.notna()]
    settings = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=8)
    return [LGBMClassifier(random_state=seed, **settings).fit(d[columns].to_numpy(float), d.label.astype(int), sample_weight=d.weight)
            for seed in range(3)]


def probability(models, d, columns):
    """mean of the models; a list of lists is averaged inside the lists first"""
    if isinstance(models[0], list):
        return np.mean([probability(m, d, columns) for m in models], 0)
    return np.mean([m.predict_proba(d[columns].to_numpy(float))[:, 1] for m in models], 0) if len(d) else np.zeros(0)


def main():
    folds, b12 = [load(f"{f}_v1") for f in FOLDS], {v: load(f"b12_{v}") for v in ("v1", "v2")}
    folds = {k: [t[k] for t in folds] for k in COLUMNS}
    on_folds = fit(folds["copies"], COPIES)
    models = dict(copies=[fit([b12["v1"]["copies"]], COPIES), on_folds], partial=fit([b12["v1"]["partial"]] + folds["partial"], PARTIAL))
    save_pickle("models/dedup.pkl", models)
    for version, tables in b12.items():
        oof = {}
        for kind, d in tables.items():
            p = np.zeros(len(d))
            for train, held in GroupKFold(5).split(d, groups=d.id):
                part = d.iloc[held]
                if kind == "copies":
                    p[held] = probability([fit([d.iloc[train]], COPIES), on_folds], part, COPIES)
                else:
                    p[held] = probability(fit([d.iloc[train]] + folds["partial"], PARTIAL), part, PARTIAL)
            for wid, i in d.groupby("id").indices.items():
                oof.setdefault(wid, {})[kind] = p[i]
        save_pickle(f"dedup/b12_{version}_oof.pkl", oof)


if __name__ == "__main__":
    main()
