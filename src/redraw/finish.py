"""Writes the curves in their final form: every segment as often as its weight says, then the extra lines and the connectors.

    python -m redraw.finish   ->   submission.csv.zip   from the answer `edited` of the test wells, without the pieces of the removal model"""
from functools import partial

import numpy as np
import pandas as pd

from chain.lines import off_the_border
from common import WORK, curves_to_json, load_families, load_meta, load_sources, parse_curves, read_answers, run_pool, write_answers
from judge.removal import removed
from matching import WINDOW, window_of
from redraw.connectors import Page, find_connectors
from redraw.drawing import Drawing
from redraw.extras import copies_in_gaps, near_gaps, stretches
from redraw.weights import repeated, weights


def load_gaps():
    """{id: rows (first, last) of its page breaks}"""
    d = pd.read_csv(f"{WORK}/wells/gaps.csv", dtype={"id": str})
    return {w: g[["first", "last"]].values for w, g in d.groupby("id")}


def finished(d, q, family, sources, gaps=(), connectors=()):
    """d, q: the drawing of an answer and the rating of its segments; connectors: rows (curve, row, first column, last column, ..)"""
    k = weights(d, q, family)
    if len(gaps):
        k[near_gaps(d, gaps)] = 1
    curves = repeated(d, k)
    for extra in stretches(d, k, sources), copies_in_gaps(d, gaps):
        for c, lines in extra.items():
            curves[c] += lines
    for c, y, x0, x1, *_ in np.asarray(connectors).astype(int):
        curves[c].append(np.array([[x0, y], [x1, y]]))
    return [off_the_border(c, side=True) for c in curves]


def well(task, gaps):
    wid, cell, gone = task
    d, q = Drawing(parse_curves(cell)), np.load(f"{WORK}/quality/test/edited/{wid}.npy")[0]
    connectors = find_connectors(wid, Page(load_meta().path[wid]), np.load(f"{WORK}/maps/test/{wid}.npy", mmap_mode="r"), d.curves)
    curves = finished(d, q, load_families()[wid], load_sources("test", wid), gaps.get(wid, ()), connectors)
    curves = [[a for a in c if (window_of(a) * WINDOW, k) not in gone] for k, c in enumerate(curves)]
    return curves_to_json([c for c in curves if c])


def main():
    cells, gone = read_answers(f"{WORK}/answers/test/edited.csv.zip"), removed("test")
    out = run_pool(partial(well, gaps=load_gaps()), [(w, c, gone.get(w, ())) for w, c in cells.items()])
    write_answers(f"{WORK}/submission.csv.zip", dict(zip(cells, out)))


if __name__ == "__main__":
    main()
