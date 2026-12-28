"""Second stage of the judge: gradient boosting models decide which edits are made in the answer.

    python -m judge.decide fit     models/judge.pkl                  from the edits of f1 .. f4 and b12
    python -m judge.decide test    answers/test/edited.csv.zip       with the sources of the new pieces in judge/test/edited.pkl"""
import argparse

import numpy as np
import pandas as pd
import xgboost as xgb

from common import FOLDS, load_model, load_pickle, save_pickle
from judge.removal import removed
from judge.trials import NOT_INPUTS, best, same_curve, write_edited

SETTINGS = dict(objective="binary:logistic", tree_method="hist", device="cuda", eta=0.03, min_child_weight=2.0, subsample=0.7, colsample_bytree=0.3,
                reg_lambda=20.0, max_bin=256, nthread=8)
LEAST = dict(swap=0.6, add=0.7)


def fit_models(d, columns, use, weight, depth, rounds):
    X, y = d[columns].to_numpy(np.float32)[use], (d.gain > 0).to_numpy()[use].astype(int)
    return [xgb.train(dict(SETTINGS, seed=seed, max_depth=depth), xgb.QuantileDMatrix(X, y, weight=weight[use]), rounds) for seed in range(3)]


def fit():
    d, model = pd.concat([load_pickle(f"judge/{s}/evidence.pkl").assign(b12=s == "b12") for s in [*FOLDS, "b12"]], ignore_index=True), {}
    for kind in LEAST:
        g = d[(d.trial == "add") == (kind == "add")]
        inputs = [c for c in g.columns if c not in [*NOT_INPUTS, "trial", "gain", "windows", "b12"] and g[c].notna().any()]
        evidence = inputs[inputs.index("pA"):]  # the first inputs are those of the first stage
        use, b12 = (g.gain.abs() > 1e-9).to_numpy(), g.b12.to_numpy()
        weight = np.where(use, g.gain.abs() / g.windows, 0)
        weight = weight / weight[use & ~b12].mean() * np.where(b12, 3, 1)
        model[kind] = [(evidence, fit_models(g, evidence, use, weight, 5, 440)), (inputs, fit_models(g, inputs, use, weight, 6, 660))]
    save_pickle("models/judge.pkl", model)


def choose(d, gone):
    """the most certain swap and addition of every window; no swap of a piece that is removed anyway, no addition of the curve that is swapped in"""
    swap, add = (best(d[(d.trial == "add") == (kind == "add")], "p", least) for kind, least in LEAST.items())
    swap = swap[[(ya, k) not in gone.get(w, ()) for w, ya, k in zip(swap.id, swap.ya, swap.oi)]]
    add = add.reset_index(drop=True)
    other = add[["id", "ya"]].merge(swap[["id", "ya", "ci", "x", "n"]], on=["id", "ya"], how="left")
    return pd.concat([swap, add[~same_curve(add, other)]]).sort_values(["id", "ya", "oi"], ascending=[True, True, False], kind="stable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fit", "test"])
    if ap.parse_args().what == "fit":
        return fit()
    d, p = load_pickle("judge/test/evidence.pkl"), []
    for kind, models in load_model("judge").items():
        g = d[(d.trial == "add") == (kind == "add")]
        p.append(pd.Series(np.mean([m.inplace_predict(g[columns].to_numpy(np.float32)) for columns, ms in models for m in ms], 0), g.index))
    edits = choose(d.assign(p=pd.concat(p)), removed("test"))
    print(f"{(edits.oi >= 0).sum()} swaps and {(edits.oi < 0).sum()} additions in {edits.id.nunique()} wells")
    write_edited("test", "edited", edits, everything=True)


if __name__ == "__main__":
    main()
