"""Fast swings: in drawn images a curve can cross many columns within one row. Every row of such a piece is widened along the ink on both
sides, and the piece becomes a zigzag between the ends of its rows. First the pieces of the ink maps, then dense ones of the other sources.

python -m chain.fill SET   ->   answers/SET/filled.csv.zip

test and b12: the answers after the second copies; f1 .. f4: the routed curves of the wells of b06 .. b11, whose images are like those of
the test set. The models of the last steps learn from them."""
import argparse
from functools import partial

import numpy as np

from chain.lines import DRAWN, by_window, extent, length, piece_sources, split_long
from common import FOLDS, WORK, curves_to_json, load_families, load_meta, load_sources, parse_curves, read_answers, run_pool, well_ids, write_answers
from dedup.windows import RoutedWindow, routed_curves
from matching import WINDOW, window_of
from router.route import load_route

FAR = 400  # columns


def lonely(pieces):
    """{index of the curve: length / height} of the pieces of a window that have no other piece within 10 columns in the same rows"""
    box = {k: (*np.concatenate(parts).min(0), *np.concatenate(parts).max(0)) for k, parts in pieces.items()}
    return {k: length(pieces[k]) / (y1 - y0 + 1) for k, (x0, y0, x1, y1) in box.items()
            if not any(b[1] <= y1 and b[3] >= y0 and b[0] <= x1 + 10 and b[2] >= x0 - 10 for i, b in box.items() if i != k)}


def reach(ink, start, step):
    """last column of the ink that begins within 2 columns after `start`, None without ink"""
    for s in (start, start + step, start + 2 * step):
        if 0 <= s < len(ink) and ink[s]:
            run = ink[s:s + FAR + 1] if step > 0 else ink[max(0, s - FAR):s + 1][::-1]
            return s + step * ((len(run) if run.all() else int(run.argmin())) - 1)
    return None


def widened(a, prob):
    """[a], or the zigzag in one or more parts"""
    (y0, lo, hi), (H, W) = extent(a), prob.shape
    n = len(lo)
    left, right = max(0, int(np.floor(lo.min())) - FAR - 3), min(W, int(np.ceil(hi.max())) + FAR + 4)
    top = max(0, y0 - 1)
    ink, new_lo, new_hi = np.asarray(prob[top:y0 + n + 1, left:right]) >= 128, lo.copy(), hi.copy()
    for i in np.flatnonzero(lo <= hi):
        if 0 <= y0 + i < H:
            near = ink[max(0, y0 + i - 1 - top):y0 + i + 2 - top].any(0)
            a0, a1 = reach(near, int(np.floor(lo[i])) - left, -1), reach(near, int(np.ceil(hi[i])) - left, 1)
            new_lo[i] = lo[i] if a0 is None else min(lo[i], left + a0)
            new_hi[i] = hi[i] if a1 is None else max(hi[i], left + a1)
    known = np.isfinite(lo)
    if (lo - new_lo)[known].sum() + (new_hi - hi)[known].sum() < 1:
        return [a]
    points, x = [], a[0, 0] if a[0, 1] <= a[-1, 1] else a[-1, 0]
    for i in np.flatnonzero(known):
        ends = sorted((np.round(new_lo[i]), np.round(new_hi[i])), key=lambda e: abs(e - x))
        points += [(e, y0 + i) for e in dict.fromkeys(ends)]
        x = ends[1]
    return split_long(np.array(points))


def fill(curves, routed, prob, sources, density):
    out = [list(c) for c in curves]
    for w, pieces in by_window(curves).items():
        found = {k: pieces[k] for k, d in lonely(pieces).items() if d >= density}
        source = piece_sources(found, routed.get(w * WINDOW)) if found else {}
        for k in found:
            if source[k] and source[k] in sources:
                out[k] = [q for a in out[k] for q in (widened(a, prob) if window_of(a) == w else [a])]
    return out


def well(task, name):
    wid, cell, route = task
    curves = routed_curves(wid, name, "v2", route) if cell is None else parse_curves(cell)
    if load_families()[wid] in DRAWN:
        prob = np.load(f"{WORK}/maps/{name}/{wid}.npy", mmap_mode="r")
        routed = {ya: RoutedWindow(s, ya, route) for ya, s in load_sources(name, wid).items()}
        curves = fill(fill(curves, routed, prob, "B", 0), routed, prob, "DT", 3)
    return curves_to_json(curves)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["test", "b12", *FOLDS])
    name = ap.parse_args().set
    route, part = load_route(f"{name}_v2"), load_meta().part
    cells = {w: None for w in well_ids(name) if w in route and part[w] >= "b06"} if name in FOLDS else read_answers(
        f"{WORK}/answers/{name}/copies.csv.zip")
    out = run_pool(partial(well, name=name), [(wid, cell, route.get(wid, {})) for wid, cell in cells.items()])
    write_answers(f"{WORK}/answers/{name}/filled.csv.zip", dict(zip(cells, out)))


if __name__ == "__main__":
    main()
