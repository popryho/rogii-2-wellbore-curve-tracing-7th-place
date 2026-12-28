"""An answer as one list of segments, and what is known about every segment before the last step decides how often it is drawn."""
from collections import defaultdict
from functools import cached_property

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.spatial import cKDTree

from matching import REACH, WINDOW, Sampled, assign, clip_all, f_matrix, window_of, windows

SOURCES = {"B": 0, "D": 1, "T": 2}
FAMILIES = {"rgb_render_color": 0, "bw_scan": 1, "pal24_scan": 2, "rgb_render_mono": 3, "rgb_noisy": 4}
CURVE = 1_000_000  # number of a piece = CURVE * index of its curve + window


class Drawing:
    """
    parts    [(curve, points)]; a part of n points has n places in the list of segments, the last one stays empty
    first    place of the first segment of every part          xy, length, piece    point, length and piece of every place
    """

    def __init__(self, curves):
        self.curves = curves
        self.parts = [(k, a) for k, parts in enumerate(curves) for a in parts]
        self.first = np.cumsum([0] + [len(a) for _, a in self.parts])
        n = self.first[-1]
        self.xy, self.length, self.piece = np.zeros((n, 2), np.int64), np.zeros(n), np.full(n, -1, np.int64)
        for (k, a), o in zip(self.parts, self.first):
            i = slice(o, o + len(a) - 1)
            self.xy[o:o + len(a)] = a
            self.length[i] = np.hypot(*np.diff(a, axis=0).T)
            self.piece[i] = k * CURVE + np.floor(0.5 * (a[:-1, 1] + a[1:, 1]) / WINDOW)

    @cached_property
    def samples(self):
        """a point per pixel for every curve, None for an empty one"""
        return [Sampled(c) if c else None for c in self.curves]

    def segment_of(self, k):
        """place of the segment of every sampled point of curve k"""
        return self.first[next(i for i, (c, _) in enumerate(self.parts) if c == k)] + self.samples[k].segment

    def unchanged(self, old, first, old_first):
        """[(range of a part, its range in another drawing)] in the windows where both have the same parts with equally long ranges;
        first, old_first: the ends of the ranges"""
        here, there = ([(window_of(a), (k, a.tobytes(), j - i), slice(i, j)) for (k, a), i, j in zip(d.parts, f[:-1], f[1:])]
                       for d, f in ((self, first), (old, old_first)))
        now, before = defaultdict(set), defaultdict(set)
        for keys, parts in (now, here), (before, there):
            for w, key, _ in parts:
                keys[w].add(key)
        place = {key: at for _, key, at in there}
        return [(at, place[key]) for w, key, at in here if now[w] == before[w]]


def rate(d, annotated, zone):
    """(right, counted) for every sampled point of every curve: is it within reach of the annotated curve that the matching gives to its curve?"""
    G = [Sampled(c) for c in annotated if c]
    counts = [None if s is None else np.zeros((2, len(s.pts)), int) for s in d.samples]
    for _, rects in windows(zone):
        g = [p for _, p in clip_all(G, rects)]
        P = [(k, i) for k, s in enumerate(d.samples) if s is not None and (i := s.inside(rects)) is not None] if g else []
        for i, j in zip(*assign(f_matrix([d.samples[k].pts[i] for k, i in P], g))[1:]) if P else ():
            k, idx = P[i]
            counts[k][0, idx] += np.isfinite(cKDTree(g[j]).query(d.samples[k].pts[idx], distance_upper_bound=REACH)[0])
            counts[k][1, idx] += 1
    return counts


def run_width(profile):
    """length of the run of ink through the middle of 21 pixels"""
    on = profile >= 128
    return np.where(on[:, 10], np.cumprod(on[:, 10::-1], 1).sum(1) + np.cumprod(on[:, 10:], 1).sum(1) - 1, 0)


def crop(a, y0, y1, x0, x1):
    """a[y0:y1, x0:x1] with zeros outside of the image"""
    out = np.zeros((y1 - y0, x1 - x0), a.dtype)
    b = a[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    out[max(0, -y0):max(0, -y0) + b.shape[0], max(0, -x0):max(0, -x0) + b.shape[1]] = b
    return out


def distances(a, others):
    """distance from every point to the nearest and the second nearest of the other curves (at most 64), and the side of the nearest"""
    if not others:
        return np.full(len(a), 64.0), np.full(len(a), 64.0), np.zeros(len(a))
    D, side, i = np.full((len(a), len(others)), 64.0), np.zeros((len(a), len(others))), np.arange(len(a))
    for c, tree in enumerate(others):
        d, j = tree.query(a, distance_upper_bound=64.0)
        ok = np.isfinite(d)
        D[ok, c], side[ok, c] = d[ok], tree.data[j[ok], 0] - a[ok, 0]
    o = np.argsort(D, axis=1)
    d1 = D[i, o[:, 0]]
    return d1, D[i, o[:, 1]] if len(others) > 1 else np.full(len(a), 64.0), np.sign(side[i, o[:, 0]]) * (d1 < 64)


def segment_features(d, prob, sources, family):
    """one row for every segment, in the order of the list; sources: {(curve, window): source of the piece}"""
    H, W = prob.shape
    lines, near, pieces, total = [], {}, {}, {}
    for k, a in d.parts:
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
        t = np.append(np.arange(0.0, s[-1]), s[-1])
        p = np.column_stack([np.interp(t, s, a[:, 0]), np.interp(t, s, a[:, 1])])  # a point per pixel
        lines.append((k, a, s, p, np.clip(np.searchsorted(s, t, "right") - 1, 0, len(a) - 2)))
        for w in range(int(p[:, 1].min() // WINDOW), int(p[:, 1].max() // WINDOW) + 1):
            inside = (p[:, 1] >= w * WINDOW - 50) & (p[:, 1] <= (w + 1) * WINDOW + 50)
            if inside.any():
                near.setdefault(w, {}).setdefault(k, []).append(p[inside])
        q, flat = pieces.setdefault((k, window_of(a)), [0.0, np.inf, -np.inf, 0.0]), np.diff(a[:, 1]) == 0
        q[:] = q[0] + s[-1], min(q[1], a[:, 1].min()), max(q[2], a[:, 1].max()), q[3] + np.diff(s)[flat].sum()
        total[k] = total.get(k, 0.0) + s[-1]
    trees = {w: {k: cKDTree(np.concatenate(v)) for k, v in c.items()} for w, c in near.items()}
    return np.concatenate([part_features(*line, prob, trees, dict(
        curve_length=total[line[0]], curve_parts=len(d.curves[line[0]]), curves=sum(len(c) > 0 for c in d.curves), H=H, W=W,
        family=FAMILIES.get(family, 5), piece=pieces[line[0], w := window_of(line[1])], source=SOURCES.get(sources.get((line[0], w)), 3)))
        for line in lines]) if lines else np.zeros((0, 45), np.float32)


def part_features(k, a, s, p, segment, prob, trees, well):
    n, m, L, of_vertex = len(a), len(p), s[-1], np.clip(np.floor(s).astype(np.int64), 0, len(p) - 1)
    (xp, yp), (xv, yv) = np.round(p).astype(np.int64).T, np.round(a).astype(np.int64).T
    x0, y0, x1, y1 = min(xp.min(), xv.min()) - 12, min(yp.min(), yv.min()) - 12, max(xp.max(), xv.max()) + 13, max(yp.max(), yv.max()) + 13
    ink = crop(prob, y0, y1, x0, x1)
    around = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    ip, iv, o = around[yp - y0, xp - x0], around[yv - y0, xv - x0], np.arange(-10, 11)
    across, along = ink[yv[:, None] - y0, xv[:, None] - x0 + o], ink[yv[:, None] - y0 + o, xv[:, None] - x0]

    def rolling(v, i, r):
        """mean of v within r places of i"""
        c, lo, hi = np.concatenate([[0.0], np.cumsum(v)]), np.maximum(i - r, 0), np.minimum(i + r, len(v) - 1)
        return (c[hi + 1] - c[lo]) / (hi - lo + 1)

    d1, d2, side = np.full(n, 64.0), np.full(n, 64.0), np.zeros(n)
    window = np.floor(a[:, 1] / WINDOW).astype(int)
    for w in np.unique(window):
        i = window == w
        d1[i], d2[i], side[i] = distances(a[i], [t for c, t in trees.get(w, {}).items() if c != k])
    step, turn = np.diff(a, axis=0), np.zeros(n)
    if n > 2:
        u, v = step[:-1], step[1:]
        norm = np.hypot(*u.T) * np.hypot(*v.T)
        turn[1:-1] = np.arccos(np.clip(np.where(norm > 0, (u * v).sum(1) / np.where(norm > 0, norm, 1.0), 1.0), -1, 1))
    length, end, count = np.hypot(*step.T), np.minimum(s, L - s), np.bincount(segment, minlength=n - 1)
    lowest, weakest = np.full(n - 1, 255.0), np.minimum(iv[:-1], iv[1:])
    np.minimum.at(lowest, segment, ip.astype(float))

    def per_segment(v, otherwise):
        return np.where(count > 0, np.bincount(segment, weights=v, minlength=n - 1) / np.maximum(count, 1), otherwise)

    def ends(v, f):
        return f(v[:-1], v[1:])

    span, (x, y) = np.ptp(a[:, 1]) + 1, 0.5 * (a[:-1] + a[1:]).T
    piece, up = well["piece"], np.mod(y, WINDOW)
    curves_here = {w: len(c) for w, c in trees.items()}
    ranges = [maximum_filter1d(p[:, i], 81, mode="nearest") - minimum_filter1d(p[:, i], 81, mode="nearest") for i in (0, 1)]
    f = [length, np.arctan2(np.abs(step[:, 1]), np.abs(step[:, 0])), np.sign(step[:, 1]), ends(turn, np.maximum), weakest,
         ends(iv, np.maximum), per_segment(ip, weakest), np.where(count > 0, lowest, weakest), per_segment(ip >= 200, weakest >= 200),
         rolling(ip < 128, of_vertex, 10)[:-1], rolling(ip < 128, of_vertex, 40)[:-1], rolling(ip.astype(float), of_vertex, 40)[:-1],
         ((np.minimum(of_vertex + 40, m - 1) - np.maximum(of_vertex - 40, 0) + 1) / (ranges[1][of_vertex] + 1.0))[:-1], ranges[0][of_vertex][:-1],
         0.5 * ends(run_width(across), np.add), 0.5 * ends(run_width(along), np.add),
         ends(np.abs(across[:, 7:14].argmax(1) - 3), np.maximum),
         ends(np.maximum(across[:, :6].max(1), across[:, 15:].max(1)), np.maximum),
         ends(np.maximum(along[:, :6].max(1), along[:, 15:].max(1)), np.maximum),
         ends(d1, np.minimum), ends(d1, np.maximum), ends(d2, np.minimum), side[:-1], rolling(d1, np.arange(n), 5)[:-1], ends(end, np.minimum),
         L, span, L / span, length[step[:, 1] == 0].sum() / max(L, 1e-9), n / max(L, 1.0),
         piece[0], piece[2] - piece[1] + 1, piece[0] / (piece[2] - piece[1] + 1), piece[3] / max(piece[0], 1e-9), well["source"],
         well["curve_length"], well["curve_parts"], [curves_here.get(w, 0) for w in np.floor(y / WINDOW)], well["curves"],
         np.minimum(up, WINDOW - up), x / well["W"], y / well["H"], well["H"], well["W"], well["family"]]
    return np.column_stack([np.broadcast_to(v, n - 1) for v in f]).astype(np.float32)
