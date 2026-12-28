"""The alternatives of the judge: every curve of the three sources that the answer does not contain. It is described by its relation to the pieces of
the answer (the most similar one is its partner) and to the other sources, and by its shape.

    python -m judge.versions SET   ->   judge/SET/versions.pkl

For labelled wells the table has the change of the score when the curve is added, and when it takes the place of its partner."""
import argparse
from collections import namedtuple
from functools import partial

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from chain.lines import by_window, length, off_the_border
from common import FOLDS, WORK, load_annotation, load_pickle, load_sources, parse_curves, read_answers, run_pool, save_pickle, well_ids
from dedup.windows import routed_curves
from matching import WINDOW, Sampled, clip_all, f_rows, near_curves, score, shares, windows
from router.route import load_route

Version = namedtuple("Version", "source parts points p kept k length")
NEAR = np.nextafter(4.0, 0.0)
SHAPE = ("np", "tort", "jmax", "j95", "jmean", "gap", "r0", "r1")


def samples(parts, w):
    """points every two pixels along a curve, those in window w"""
    out = [np.zeros((0, 2))]
    for a in parts:
        a = np.asarray(a, float)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
        if s[-1] >= 1:
            t = np.arange(0, s[-1] + 1e-9, 2.0)
            out.append(np.column_stack([np.interp(t, s, a[:, 0]), np.interp(t, s, a[:, 1])]))
    p = np.concatenate(out)
    return p[(p[:, 1] >= w * WINDOW - 0.5) & (p[:, 1] <= (w + 1) * WINDOW + 0.5)]


def source_curves(wid, name):
    """{window: curves of the decoder, of the tracer, and all groups of ink pieces, also the removed ones}"""
    groups, out = {ya: w["groups"] for ya, w in load_pickle(f"pieces/{name}/{wid}.pkl").items()}, {}
    for ya, s in load_sources(name, wid).items():
        w = ya // WINDOW
        found = [Version(n, c, samples(c, w), np.nan, 1.0, np.nan, np.nan) for n in "DT" for c in s[n]]
        found += [Version("B", g["parts"], samples(g["parts"], w), g["p"], float(g["status"] == "kept"), g["k"], g["length"]) for g in groups[ya]]
        out[w] = [v for v in found if len(v.points) >= 25]
    return out


def f_score(a, b):
    return 2 * a * b / np.maximum(a + b, 1e-9)


def column_per_bin(p, w):
    """median column in each of the 200 bins of 8 rows of a window, nan without a point"""
    b = np.clip((p[:, 1] - w * WINDOW) // 8, 0, 199).astype(int)
    x, n = p[np.lexsort((p[:, 0], b)), 0], np.bincount(b, minlength=200)
    first, out, ok = np.cumsum(n) - n, np.full(200, np.nan), n > 0
    out[ok] = (x[(first + (n - 1) // 2)[ok]] + x[(first + n // 2)[ok]]) / 2
    return out


def shape(parts, x):
    """parts, length per row, largest, 95 % and mean step between bins, gaps, first and last bin"""
    at = np.flatnonzero(np.isfinite(x))
    step = np.abs(np.diff(x[at])) if len(at) > 1 else np.zeros(1)
    parts = [a for a in parts if len(a) > 1]
    return (len(parts), length(parts) / max(8 * len(at), 8), step.max(), np.quantile(step, 0.95), step.mean(), (np.diff(at) > 1).sum(),
            *((at[0], at[-1]) if len(at) else (-1, -1)))


def ends(p, w):
    """median column at the upper and at the lower border of the window, nan if the curve does not reach it"""
    at = p[p[:, 1] <= w * WINDOW + 25, 0], p[p[:, 1] >= (w + 1) * WINDOW - 25, 0]
    return [np.median(x) if len(x) else np.nan for x in at]


def nearest(x, others):
    return min((abs(x - o) for o in others), default=99.0) if np.isfinite(x) else 99.0


def describe(w, found, pieces, parts, above, below):
    """
    One row for every source curve of a window, None for a curve that the answer has already.
    found: source curves; pieces, parts: {curve of the answer: points}, {curve: parts}; above, below: columns where pieces of the next windows end
    """
    V, P, source, kept = [v.points for v in found], list(pieces.values()), np.array([v.source for v in found]), np.array([v.kept for v in found])
    (on_pieces, on_versions), pieces_together = near_curves(V, P, NEAR), near_curves(P, P, NEAR)[0]
    a, b, among = shares(on_pieces, V), shares(on_versions, P).T, shares(near_curves(V, V, NEAR)[0], V)  # a, b: (version, piece)
    tree = cKDTree(np.concatenate(P)) if P else None
    f, partner_f = f_score(a, np.where(a > 0.02, b, 0)), f_score(b, np.where(b > 0.05, a, 0))
    of_v, of_p, bins, out = np.repeat(np.arange(len(V)), [len(v) for v in V]), np.repeat(np.arange(len(P)), [len(p) for p in P]), \
        [column_per_bin(p, w) for p in P], []
    for i, v in enumerate(found):
        if len(P) and f[i].max() >= 0.93:
            out.append(None)
            continue
        x, q = column_per_bin(v.points, w), v.points
        gap = [np.abs(x - y)[np.isfinite(x) & np.isfinite(y)] for y in bins]
        dx = np.array([np.median(g) if len(g) >= 5 else 999.0 for g in gap])
        j = -1 if not len(P) else f[i].argmax() if f[i].max() >= 0.1 else dx.argmin()
        r = dict(n=len(q), rows=np.isfinite(x).sum(), x=np.median(q[:, 0]), xr=np.ptp(q[:, 0]), pb=v.p, kept=v.kept, nF=len(P),
                 **{f"n{s}": ((source == s) & (kept > 0)).sum() for s in "DTB"}, cov_fin=on_pieces[of_v == i].any(1).mean(),
                 cov8=np.isfinite(tree.query(q, distance_upper_bound=8.0)[0]).mean() if len(P) else 0.0, f1_2=np.sort(f[i])[-2] if len(P) > 1 else 0.0)
        for s in "DTB":  # the most similar other curve of every source
            others = [(f_score(among[i, z], among[z, i]), among[i, z], among[z, i], found[z].p if np.isfinite(found[z].p) else -1.0, kept[z])
                      for z in np.flatnonzero((source == s) & (among[i] > 0.05)) if z != i]
            r.update(zip((f"s{s}_{c}" for c in ("f1", "a", "b", "p", "k")), max(others, default=(0.0, 0.0, 0.0, np.nan, np.nan))))
        top, bottom = ends(q, w)
        r.update(c_up=nearest(top, above), c_dn=nearest(bottom, below), c_t=np.isfinite(top), c_b=np.isfinite(bottom))
        if j < 0:
            r.update(oi=-1, f1=0.0, a=0.0, b=0.0, dx=999.0, nco=0, n_j=0, rows_j=0, x_j=np.nan, lost=0.0, new_rest=1.0, j_up=99.0, j_dn=99.0, jD_f1=0.0,
                     jT_f1=0.0, jB_f1=0.0, **dict(zip((f"c_{s}" for s in SHAPE), shape(v.parts, x))))
        else:
            others, (top, bottom) = np.arange(len(P)) != j, ends(P[j], w)
            r.update(oi=list(pieces)[j], f1=f[i, j], a=a[i, j], b=np.where(a[i, j] > 0.02, b[i, j], 0), dx=dx[j], nco=len(gap[j]), n_j=len(P[j]),
                     rows_j=np.isfinite(bins[j]).sum(), x_j=np.median(P[j][:, 0]),
                     lost=1 - (pieces_together[of_p == j][:, others].any(1) | on_versions[of_p == j, i]).mean(),
                     new_rest=1 - on_pieces[of_v == i][:, others].any(1).mean(), j_up=nearest(top, above), j_dn=nearest(bottom, below),
                     **{f"j{s}_f1": partner_f[(source == s) & (kept > 0), j].max(initial=0) for s in "DTB"},
                     **dict(zip((f"c_{s}" for s in SHAPE), shape(v.parts, x))), **dict(zip((f"j_{s}" for s in SHAPE), shape(parts[list(pieces)[j]], bins[j]))))
            g = gap[j] if len(gap[j]) else np.array([999.0])
            r.update(dx_q90=np.quantile(g, 0.9), dx_max=g.max(), same=(g <= 4).mean(),
                     dx_oth=min((d for d, n, o in zip(dx, map(len, gap), others) if o and n >= 5), default=999.0))
        out.append(r)
    return out


def score_changes(rows, found, curves, wid):
    """fills g_add, g_swap and the number of scored windows"""
    (annotated, zone), n = load_annotation(wid), 0
    annotated = [Sampled(c) for c in annotated if c]
    for ya, rects in windows(zone):
        G = [g for _, g in clip_all(annotated, rects)]
        n += len(G) > 0
        here = [r for r in rows if r["ya"] == ya] if G else []
        if here:
            answer = f_rows(curves, G, rects)
            for r, f in zip(here, f_rows([[a for a in found[ya // WINDOW][r["ci"]].parts if len(a) > 1] for r in here], G, rects)):
                if f is not None:
                    r["g_add"] = score(answer + [f]) - score(answer)
                    if r["oi"] >= 0 and answer[r["oi"]] is not None:
                        r["g_swap"] = score(answer[:r["oi"]] + [f] + answer[r["oi"] + 1:]) - score(answer)
    for r in rows:
        r["nw"] = n


def base_curves(wid, name, cell, route):
    """the answer on which the judge works; the wells of b01 .. b05 have none, their routed curves are only used for training"""
    return parse_curves(cell) if cell is not None else [off_the_border(c) for c in routed_curves(wid, name, "v2", route)]


def well(task, name):
    wid, cell, route = task
    curves, found, rows = base_curves(wid, name, cell, route), source_curves(wid, name), []
    parts = by_window(curves)
    pieces = {w: {k: p for k, c in v.items() if len(p := samples(c, w)) >= 10} for w, v in parts.items()}
    border = {w: np.array([ends(p, w) for p in v.values()]).reshape(-1, 2).T for w, v in pieces.items()}
    above, below = ({w: x[i][np.isfinite(x[i])] for w, x in border.items()} for i in (1, 0))
    for w, v in found.items():
        for i, r in enumerate(describe(w, v, pieces.get(w, {}), parts.get(w, {}), above.get(w - 1, []), below.get(w + 1, [])) if v else ()):
            if r is not None:
                rows.append(dict(id=wid, ya=w * WINDOW, ci=i, src=v[i].source, g_add=np.nan, g_swap=np.nan, **r))
    if name != "test":
        score_changes(rows, found, curves, wid)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["test", "b12", *FOLDS])
    name = ap.parse_args().set
    cells, route = read_answers(f"{WORK}/answers/{name}/filled.csv.zip"), load_route(f"{name}_v2")
    out = run_pool(partial(well, name=name), [(w, cells.get(w), route.get(w, {})) for w in well_ids(name)])
    save_pickle(f"judge/{name}/versions.pkl", pd.concat(out, ignore_index=True))


if __name__ == "__main__":
    main()
