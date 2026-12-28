"""Edits the curves where they changed onto another line, in two passes.

python -m identity.apply SET   ->   answers/SET/identity.csv.zip   (SET: test or b12)"""
import argparse
from functools import partial

import cv2
import numpy as np
import pandas as pd

from common import WORK, curves_to_json, load_families, load_model, load_pickle, run_pool, well_ids, write_answers
from identity.features import features
from identity.models import evidence, well_windows
from identity.swaps import Lines
from maps import Images
from pieces.extract import pack_windows
from router.route import load_route


def probabilities(lines, candidates, info, images, wid, model):
    d, p = pd.DataFrame(features(evidence(lines, images), candidates, info, load_families().get(wid))), np.zeros(len(candidates))
    for kind, (columns, models) in load_model(model).items():
        if model == "identity_b12":
            models = next((m for wells, m in models if wid in wells), models[-1][1])
        i = np.flatnonzero([c["kind"] == kind for c in candidates])
        if len(i):
            p[i] = np.mean([m.predict_proba(d.iloc[i][columns].to_numpy(np.float32))[:, 1] for m in models], 0)
    return p


def well(task, name):
    wid, route, drops = task
    cv2.setNumThreads(1)
    images, out = Images(wid, name), []
    for ya, pieces, lines, info in well_windows(wid, name, "v2", route, drops):
        curves = lines.curves
        for _ in range(2):
            found = lines.candidates(2000)
            new = lines.apply(found, probabilities(lines, found, info, images, wid, "identity" if name == "test" else "identity_b12")) if found else None
            if new is None:
                break
            curves = new
            lines = Lines(ya, curves, lines.parts[lines.K:])
        new = iter(curves)
        out.append([(x, length, next(new) if parts else parts) for x, length, parts, _ in pieces])
    return curves_to_json(pack_windows(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["test", "b12"])
    name = ap.parse_args().set
    ids, route = well_ids(name), load_route(f"{name}_v2")
    drops = load_pickle(f"dedup/{name}_v2_drops.pkl")
    cells = run_pool(partial(well, name=name), [(wid, route.get(wid, {}), drops[wid]) for wid in ids])
    write_answers(f"{WORK}/answers/{name}/identity.csv.zip", dict(zip(ids, cells)))


if __name__ == "__main__":
    main()
