"""Second stage of the judge, inputs: what does an edit change in the finished answer?

    python -m judge.evidence SET   ->   judge/SET/evidence.pkl

One row per edit of judge/SET/trials.pkl: the replaced and the new piece with their ratings, weights, extra stretches and connectors, where the two
run apart, and for labelled wells the change of the score of the window in the finished answer."""
import argparse
from collections import defaultdict
from functools import partial

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from chain.lines import length
from common import FOLDS, WORK, load_annotation, load_families, load_meta, load_pickle, load_sources, parse_curves, read_answers, run_pool, save_pickle
from judge.removal import removed
from judge.trials import TRIALS
from matching import WINDOW, Sampled, clip_all, f_rows, score, window_of, windows
from redraw.connectors import Page, find_connectors
from redraw.drawing import CURVE, Drawing
from redraw.extras import stretches
from redraw.finish import finished, load_gaps
from redraw.weights import square_root_rule

FAR = 6  # pixels between two different lines
FAMILIES = ["bw_scan", "gray", "pal24_scan", "pal_other", "pal_scanB", "rgb_noisy", "rgb_render_color", "rgb_render_mono"]
PIECE = ("A", "P0", "crit", "tab", "P1", "c", "share", "nseg", "q10", "q50", "lowq", "lowc", "nst", "Lst")
SUMS = ("L", "q", "c", "Sq", "Sc", "bad", "h")
LINES = [f"{x}{y}_{s}" for x in "no" for y, sums in ((x, SUMS), ("c", SUMS), (x, ("dup",))) for s in sums]
BOTH = ["n_dup", "n_rows", "n_h", "o_dup", "o_rows", "o_h", "d_mean", "d_x"]
NOTHING = np.zeros((0, 2))


def quantile(v, w, p):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return v[o][min(np.searchsorted(c, p * c[-1]), len(v) - 1)]


class Answer:
    """an answer of a well with everything that the last step adds to it"""

    def __init__(self, cell, quality, sources, connectors):
        self.d, (self.q, critic) = Drawing(parse_curves(cell)), quality
        self.critic, self.connectors, self.parts = np.nan_to_num(critic), connectors(self.d.curves), defaultdict(list)
        for i, (k, a) in enumerate(self.d.parts):
            if len(a) > 1:
                self.parts[k, window_of(a)].append(i)
        self.pieces = self.describe(sources)
        self.joins = defaultdict(list)
        for k, y, x0, x1, p, *_ in self.connectors:
            self.joins[int(k), int(y) // WINDOW].append((abs(x1 - x0), p))

    def describe(self, sources):
        """{(curve, window): PIECE}: length, expected precision, critic score, twice the first minus the second, precision with the repeats, repeated
        length, share of repeated segments, segments, quantiles, shares below 0.5, extra stretches"""
        d, ok = self.d, self.d.piece >= 0
        k = square_root_rule(d, self.q, 1e-9, 8)
        extra = defaultdict(list)
        for c, lines in stretches(d, k, sources).items():
            for line in lines:
                extra[c, int(line[:, 1].mean() // WINDOW)].append(length([line]))
        u, of = np.unique(d.piece[ok], return_inverse=True)
        q, critic, n, k = self.q[ok], self.critic[ok], d.length[ok], k[ok].astype(float)

        def total(v):
            return np.bincount(of, v, len(u))

        A = np.maximum(total(n), 1e-9)
        P0, C = total(q * n) / A, total(critic * n) / A
        rows = np.column_stack([total(n), P0, C, 2 * P0 - C, total(k * q * n) / np.maximum(total(k * n), 1e-9), total((k - 1) * n) / A, total((k > 1) * n) / A,
                                total(np.ones(len(n)))])
        order, ends, out = np.argsort(of, kind="stable"), np.cumsum(np.bincount(of, minlength=len(u))), {}
        for piece, i, j, row in zip(u, np.r_[0, ends], ends, rows):
            at, key = order[i:j], divmod(int(piece), CURVE)
            if row[0] > 0:
                out[key] = np.array([*row, quantile(q[at], n[at], 0.1), quantile(q[at], n[at], 0.5), n[at][q[at] < 0.5].sum() / n[at].sum(),
                                     n[at][critic[at] < 0.5].sum() / n[at].sum(), len(extra[key]), sum(extra[key])])
        return out

    def window(self, w):
        """sums over the pieces of a window: precision with the repeats, number, expected precision"""
        rows = [r for (_, v), r in self.pieces.items() if v == w and r[0] >= 50]
        return [sum(r[4] for r in rows), len(rows), sum(r[1] for r in rows)] if rows else [np.nan] * 3

    def segments(self, k, w):
        """rows (x and y of the middle, length, rating, critic score, horizontal length) of a piece"""
        out = []
        for i in self.parts.get((k, w), ()):
            a, at = self.d.parts[i][1], slice(self.d.first[i], self.d.first[i + 1] - 1)
            out.append(np.column_stack([(a[:-1] + a[1:]) / 2, self.d.length[at], np.nan_to_num(self.q[at]), self.critic[at], np.abs(np.diff(a[:, 0]))]))
        return np.concatenate(out) if out else None

    def points(self, k, w):
        """points on a piece, at most 3 pixels apart"""
        out = [NOTHING]
        for i in self.parts.get((k, w), ()):
            a = self.d.parts[i][1]
            step = np.diff(a, axis=0)
            n = np.maximum(1, np.ceil(np.hypot(*step.T) / 3)).astype(int)
            of = np.repeat(np.arange(len(n)), n)
            out += [a[of] + step[of] * ((np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / n[of])[:, None], a[-1:]]
        return np.concatenate(out)

    def connected(self, k, w):
        """connectors of a piece: number, length, largest probability; length of all in the window"""
        own = self.joins.get((k, w), [])
        return [len(own), sum(n for n, _ in own), max((p for _, p in own), default=0.0), sum(n for (_, v), c in self.joins.items() if v == w for n, _ in c)]


# ------------------------------------------------------------------------------------------------------- one row per edit
def gap(segments, points):
    return cKDTree(points).query(segments[:, :2], distance_upper_bound=40.0)[0] if len(points) else np.full(len(segments), np.inf)


def part_of(s, prefix):
    """length, mean rating and critic score, their sums, length with a rating below 0.5 and horizontal share of some segments"""
    n = s[:, 2]
    t, q, c = n.sum(), (s[:, 3] * n).sum(), (s[:, 4] * n).sum()
    return dict(zip([prefix + x for x in SUMS],
                    (t, q / t if t else np.nan, c / t if t else np.nan, q, c, n[s[:, 3] < 0.5].sum(), s[:, 5].sum() / t if t else np.nan)))


def apart(new, old, others, mine, theirs):
    """
    Two groups of numbers about the lines that only one of the two pieces has.
    new, old: segments; others: points of the other pieces of the window, mine of the new piece, theirs of the old one
    """
    r, g = dict.fromkeys(LINES, np.nan), dict.fromkeys(BOTH, np.nan)
    if new is not None:
        for s, line, x in ((new, theirs, "n"), (old, mine, "o")):
            if s is not None:
                n, far, doubled = s[:, 2], gap(s, line) > FAR, gap(s, others) <= FAR
                r.update(part_of(s[far], f"{x}{x}_") | part_of(s[~far], f"{x}c_") | {f"{x}{x}_dup": n[far & doubled].sum()})
                g.update({f"{x}_dup": n[doubled].sum() / max(n.sum(), 1e-9), f"{x}_rows": len(np.unique(s[:, 1].astype(int))),
                          f"{x}_h": s[:, 5].sum() / max(n.sum(), 1e-9)})
        if old is not None:
            g.update(d_mean=np.average(np.minimum(gap(new, theirs), 40), weights=new[:, 2] + 1e-9), d_x=np.median(new[:, 0]) - np.median(old[:, 0]))

    def z(key, d=r):
        return np.nan_to_num(d[key])

    net, critic = (2 * z(f"nn_S{x}") - z("nn_L") - (2 * z(f"oo_S{x}") - z("oo_L")) for x in "qc")
    both = z("nc_L") + z("nn_L") + z("oo_L") + 1
    r.update(e_Sq=z("nn_Sq") - z("oo_Sq"), e_Sc=z("nn_Sc") - z("oo_Sc"), e_L=z("nn_L") - z("oo_L"), e_net=net, e_netc=critic, e_rel=net / both,
             e_relc=critic / both, **{f"e_{x}": z(f"n_{x}", g) - z(f"o_{x}", g) for x in ("dup", "rows", "h")}, e_frac=z("nn_L") / (z("nc_L") + z("nn_L") + 1))
    return r, g


def compare(e, base, trial, family):
    """e: row of the table of trials"""
    w, none = e.ya // WINDOW, np.full(len(PIECE), np.nan)
    k = e.oi if e.oi >= 0 else trial.new[w]
    old, new, before, after = base.pieces.get((e.oi, w), none), trial.pieces.get((k, w), none), base.window(w), trial.window(w)
    r = {f"{x}{c}": v for x, row in (("o_", old), ("d", new - old), ("n_", new)) for c, v in zip(PIECE, row)}
    r.update(W0=before[0], N0=before[1], L0=before[2], W1=after[0], N1=after[1], L1=after[2])
    kept = 1 - (e.p0 if np.isfinite(e.p0) else 0.1)
    r.update(ctx=(after[0] - np.nan_to_num(new[4])) - (before[0] - np.nan_to_num(old[4])), rA=new[0] / np.maximum(old[0], 1), u_old=old[4] * kept,
             u_new=new[4] * kept, second=e.trial == "second", famc=FAMILIES.index(family))
    others = np.concatenate([NOTHING] + [base.points(i, v) for i, v in base.parts if v == w and i != e.oi])
    for x in apart(trial.segments(k, w), base.segments(e.oi, w), others, trial.points(k, w), base.points(e.oi, w)):
        r.update(x)
    for c, o, n in zip(("jn", "jL", "jp", "jW"), base.connected(e.oi, w), trial.connected(k, w)):
        r.update({f"o_{c}": o, f"n_{c}": n, f"d{c}": n - o})
    return r


# ----------------------------------------------------------------------------------------------- change of the final score
def score_changes(wid, edits, answers, finish, gone):
    """(change of the score of the window, NaN if nothing is annotated there; number of annotated windows) for every edit"""
    annotated, zone = load_annotation(wid)
    annotated, out, scored, final = [Sampled(c) for c in annotated if c], [], {}, {}
    for ya, rects in windows(zone):
        if G := [g for _, g in clip_all(annotated, rects)]:
            scored[ya] = G, rects

    def rows(step, ya):
        """rows of the F matrix"""
        if step not in final:
            final[step] = finish(answers[step])
        G, rects = scored[ya]
        low, high = rects[:, 1].min(), rects[:, 3].max()
        near = [[a for a in c if a[:, 1].max() >= low and a[:, 1].min() <= high] for c in final[step]]
        return f_rows(near, G, rects)

    for e in edits:
        gain = np.nan
        if e.ya in scored:
            removed_too = gone.get(wid, set()) - {(e.ya, e.oi)}
            gain = np.subtract(*(score([r for k, r in enumerate(rows(step, e.ya)) if (e.ya, k) not in removed_too]) for step in (e.trial, "filled")))
        out.append((gain, len(scored)))
    return out


def well(task, name, gone, gaps):
    wid, edits, cells = task
    page, prob, family = Page(load_meta().path[wid]), np.load(f"{WORK}/maps/{name}/{wid}.npy", mmap_mode="r"), load_families()[wid]
    sources, answers = load_sources(name, wid), {}
    for step, (cell, new) in cells.items():
        answers[step] = Answer(cell, np.load(f"{WORK}/quality/{name}/{step}/{wid}.npy"), sources,
                               lambda curves: find_connectors(wid, page, prob, curves, name in FOLDS))
        answers[step].new = {w: k for k, w in new}
    edits = list(edits.itertuples(index=False))
    d = pd.DataFrame([compare(e, answers["filled"], answers[e.trial], family) for e in edits])
    if name != "test":
        d["gain"], d["windows"] = zip(*score_changes(
            wid, edits, answers, lambda a: finished(a.d, a.q, family, sources, gaps.get(wid, ()), a.connectors), gone))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["test", "b12", *FOLDS])
    name = ap.parse_args().set
    trials, cells = load_pickle(f"judge/{name}/trials.pkl").sort_values("id", kind="stable"), defaultdict(dict)
    for step in ("filled", *TRIALS):
        new = {}
        if step != "filled":
            new = load_pickle(f"judge/{name}/{step}.pkl")
        for wid, cell in read_answers(f"{WORK}/answers/{name}/{step}.csv.zip").items():
            cells[wid][step] = cell, new.get(wid, {})
    rows = run_pool(partial(well, name=name, gone=removed(name), gaps=load_gaps()), [(w, g, cells[w]) for w, g in trials.groupby("id")])
    save_pickle(f"judge/{name}/evidence.pkl", pd.concat([trials.reset_index(drop=True), pd.concat(rows, ignore_index=True)], axis=1))


if __name__ == "__main__":
    main()
