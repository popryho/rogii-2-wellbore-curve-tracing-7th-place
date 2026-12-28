"""Four repairs of the lines: gaps with ink are closed, zigzag pieces become one point per row, all curves are cut at the borders between
sections of the log, and points that lie exactly on the border of two windows move into their own window.

python -m chain.lines SET   ->   answers/SET/lines.csv.zip"""
import argparse
from functools import partial

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from chain.sections import cut_at, section_borders
from common import WORK, curves_to_json, load_families, load_sources, parse_curves, read_answers, run_pool, well_ids, write_answers
from dedup.windows import RoutedWindow
from matching import WINDOW, window_of
from pieces.extract import pack_windows
from router.route import load_route

DRAWN = ("rgb_render_color", "rgb_render_mono", "rgb_noisy")  # images without a palette or bilevel scan
MAIN = (*DRAWN, "bw_scan")  # the frequent image types; the others are scans with colour tables and grey scans


def by_window(curves):
    """{window: {index of the curve: parts}}"""
    out = {}
    for k, parts in enumerate(curves):
        for a in parts:
            out.setdefault(window_of(a), {}).setdefault(k, []).append(a)
    return out


def length(parts):
    return sum(np.hypot(*np.diff(np.asarray(a, float), axis=0).T).sum() for a in parts)


def dense(a, step=1.0):
    """points every pixel along a polyline"""
    a = np.asarray(a, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
    t = np.append(np.arange(0.0, s[-1], step), s[-1])
    return np.column_stack([np.interp(t, s, a[:, 0]), np.interp(t, s, a[:, 1])])


def extent(a):
    """first row of a line, and its smallest and largest column in every row from there on (inf, -inf without a point)"""
    p = dense(a, 0.5)
    row = np.round(p[:, 1]).astype(np.int64)
    y0 = int(row.min())
    lo, hi = np.full(row.max() - y0 + 1, np.inf), np.full(row.max() - y0 + 1, -np.inf)
    np.minimum.at(lo, row - y0, p[:, 0])
    np.maximum.at(hi, row - y0, p[:, 0])
    return y0, lo, hi


def split_long(p):
    """parts of at most 1.5 million pixels; the scoring refuses parts longer than 2 million"""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(np.asarray(p, float), axis=0).T))]) // 1.5e6
    if s[-1] == 0:
        return [p]
    parts = [p[max(0, i[0] - 1):i[-1] + 1] for c in range(int(s[-1]) + 1) if len(i := np.flatnonzero(s == c))]
    return [q for q in parts if len(q) >= 2]


def join_gaps(curves, prob):
    """connects two parts of a piece, at least 8 columns and at most 5 rows apart, if 80 % of the way between them is ink"""
    windows, joined = [], False
    for w, pieces in sorted(by_window(curves).items()):
        near, out = None, []
        for parts in pieces.values():
            if len(parts) > 1:
                parts = sorted((a if a[0, 1] <= a[-1, 1] else a[::-1] for a in parts), key=lambda a: (a[0, 1], a[-1, 1]))
            new = parts[:1]
            for b in parts[1:]:
                p, q = new[-1][-1], b[0]
                (dx, dy), ink = np.abs(q - p), 0
                if q[1] >= p[1] and dy <= 5 and dx >= 8:
                    near = near if near is not None else maximum_filter(np.asarray(prob[w * WINDOW:(w + 1) * WINDOW]), size=5)
                    x, y = (np.linspace(p[i], q[i], int(np.ceil(np.hypot(dx, dy))) + 1) for i in (0, 1))
                    ink = (near[np.clip(np.round(y).astype(int) - w * WINDOW, 0, len(near) - 1),
                                np.clip(np.round(x).astype(int), 0, near.shape[1] - 1)] >= 128).mean()
                if ink >= 0.8:
                    new[-1], joined = np.concatenate([new[-1], b]), True
                else:
                    new.append(b)
            out.append((np.mean([a[:, 0].mean() for a in new]), length(new), new))
        windows.append(sorted(out, key=lambda t: t[0]))
    return pack_windows(windows) if joined else curves


def piece_sources(pieces, routed):
    """source of every piece {k: parts} of a window: that of the routed curve on which most of its points lie, None below one half
    routed: the RoutedWindow, None for a piece on the border of a window that has no curves"""
    chosen = zip(routed.chosen, routed.curves) if routed else ()
    trees = [(s, cKDTree(np.concatenate([dense(a) for a in c if len(a) > 1]))) for (s, _), c in chosen]
    out = {}
    for k, parts in pieces.items():
        q = np.concatenate([dense(a) for a in parts])
        share = [np.isfinite(t.query(q, distance_upper_bound=2 + 1e-9)[0]).mean() for _, t in trees]
        out[k] = trees[int(np.argmax(share))][0] if share and max(share) >= 0.5 else None
    return out


def sort_zigzags(curves, routed):
    """a piece from the ink maps, eight times longer than high, without a neighbour: its points from top to bottom"""
    out = [list(c) for c in curves]
    for w, pieces in by_window(curves).items():
        points = {k: np.concatenate([dense(a) for a in parts]) for k, parts in pieces.items()}
        box = {k: (p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()) for k, p in points.items()}
        found = {}
        for k, parts in pieces.items():
            x0, x1, y = *box[k][:2], np.concatenate(parts)[:, 1]
            y0, y1 = y.min(), y.max()
            if (any((np.diff(a[:, 1]) < 0).any() for a in parts) and length(parts) / max(1.0, y1 - y0) >= 8
                    and not any(b[1] >= x0 - 10 and b[0] <= x1 + 10 and b[3] >= y0 and b[2] <= y1 for i, b in box.items() if i != k)):
                found[k] = parts
        source = piece_sources(found, routed.get(w * WINDOW)) if found else {}
        for k in found:
            if source[k] == "B":
                out[k] = [a[np.argsort(a[:, 1], kind="stable")] if window_of(a) == w else a for a in out[k]]
    return out


def off_the_border(parts, side=False):
    """moves runs of points on the border of two windows by one row into the window of their part; side: a part that lies
    completely on a border goes to the window above if the rest of the curve is there"""
    out = []
    for i, a in enumerate(parts):
        a, w = np.array(a), window_of(a)
        for line, step in ((w * WINDOW, 1), ((w + 1) * WINDOW, -1)):
            on = np.r_[False, a[:, 1] == line, False]
            if side and step == 1 and on[1:-1].all():
                rest = [dense_middle(b) for j, b in enumerate(parts) if not on_border(b)]
                above = sum(n[(y >= line - WINDOW) & (y < line)].sum() for y, n in rest)
                below = sum(n[(y > line) & (y <= line + WINDOW)].sum() for y, n in rest)
                step = -1 if above > 0 and below == 0 else 1
            a[on[1:-1] & (on[:-2] | on[2:]), 1] += step
        out.append(a)
    return out


def on_border(a):
    return a[0, 1] % WINDOW == 0 and (a[:, 1] == a[0, 1]).all()


def dense_middle(a):
    """middle row and length of every segment"""
    return 0.5 * (a[:-1, 1] + a[1:, 1]), np.hypot(*np.diff(a, axis=0).T)


def well(task, name):
    wid, cell, route = task
    routed = {ya: RoutedWindow(s, ya, route) for ya, s in load_sources(name, wid).items()}
    curves = join_gaps(parse_curves(cell), np.load(f"{WORK}/maps/{name}/{wid}.npy", mmap_mode="r"))
    if load_families()[wid] in DRAWN:
        curves = sort_zigzags(curves, routed)
    curves = cut_at(curves, section_borders(wid, curves))
    return curves_to_json([off_the_border(c) for c in curves])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["test", "b12"])
    name = ap.parse_args().set
    ids, cells, route = well_ids(name), read_answers(f"{WORK}/answers/{name}/identity.csv.zip"), load_route(f"{name}_v2")
    out = run_pool(partial(well, name=name), [(wid, cells[wid], route.get(wid, {})) for wid in ids])
    write_answers(f"{WORK}/answers/{name}/lines.csv.zip", dict(zip(ids, out)))


if __name__ == "__main__":
    main()
