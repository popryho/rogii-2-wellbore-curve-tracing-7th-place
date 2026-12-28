"""How often every segment is drawn. The precision of a curve counts every pass of the line, so a good part of a curve that is drawn many
times back and forth outweighs its bad parts. The file may hold at most five million points per well, so the passes go where they pay most."""
import cv2
import numpy as np

from chain.lines import MAIN, split_long
from redraw.drawing import CURVE

POINTS = 4_500_000  # of a well


def thinned(line, tolerance=2.0):
    return line if len(line) <= 2 else cv2.approxPolyDP(line.astype(np.int32).reshape(-1, 1, 2), tolerance, False).reshape(-1, 2).astype(np.int64)


def runs(d, k):
    """first and last place of the runs of segments with the same number of passes above 1"""
    at = np.flatnonzero((k > 1) & (d.piece >= 0))
    cut = np.diff(at, prepend=-9) != 1
    cut[1:] |= np.diff(k[at]) != 0
    first = np.flatnonzero(cut)
    return at[first], at[np.r_[first[1:], len(at)][:len(first)] - 1]


def fixed_rule(d, q, passes):
    """the segments that are better than the mean of their piece (between 0.90 and 0.99) get the same number of passes"""
    ok, k = d.piece >= 0, np.ones(len(q), np.int64)
    of = np.unique(d.piece[ok], return_inverse=True)[1]
    mean = np.bincount(of, q[ok] * d.length[ok]) / np.maximum(np.bincount(of, d.length[ok]), 1e-9)
    k[ok] = np.where(q[ok] >= np.clip(mean[of], 0.90, 0.99), passes, 1)
    return k


def square_root_rule(d, q, price, density):
    """
    A piece has the length A and the expected precision P0. If its segments with quality above P (length S, mean quality Q) get K passes, its precision
    becomes P = (A P0 + (K - 1) S Q) / (A + (K - 1) S). The gain, times the weight w of the piece in the score of the well, minus the price of the
    added points is largest for  1 + (K - 1) S / A = sqrt(w Q (Q - P0) v / (A price)),  v = length per added point. P and K are found in turns.
    Runs with less than `density` pixels per point get one pass.
    """
    ok = d.piece >= 0
    u, of = np.unique(d.piece[ok], return_inverse=True)
    if len(u) == 0:
        return np.ones(len(q), np.int64)
    good, length, along = q[ok], d.length[ok], np.concatenate([[0.0], np.cumsum(d.length)])

    def total(v, use=slice(None)):
        return np.bincount(of[use], v[use], len(u))

    def passes(P, K):
        k = np.ones(len(q), np.int64)
        k[ok] = np.where((good >= P[of]) & (K[of] > 1), K[of], 1)
        first, last = runs(d, k)
        cost = np.zeros(len(q))  # points per pixel of a further pass
        for a, b in zip(first, last):
            line = thinned(d.xy[a:b + 2])
            if np.hypot(*np.diff(line.astype(float), axis=0).T).sum() < density * (len(line) - 1):
                k[a:b + 1] = 1
            else:
                cost[a:b + 1] = (len(line) - 1) / max(along[b + 1] - along[a], 1e-9)
        return k, cost

    A = total(length)
    P0, window, counts = total(good * length) / np.maximum(A, 1e-9), u % CURVE, A >= 50
    w = np.where(counts, 1 / (np.maximum(np.bincount(window, counts)[window], 1) * max(1, len(np.unique(window[counts])))), 0)
    P, K = P0, np.full(len(u), 129)
    for _ in range(100):
        k = np.where(good >= P[of], 129.0, 1.0)
        P, before = total(k * good * length) / np.maximum(total(k * length), 1e-9), P
        if np.allclose(P, before, rtol=0, atol=1e-7):
            break
    for _ in range(5):
        k, cost = passes(P, np.maximum(K, 3))
        use = k[ok] > 1
        S, SQ, points = total(length, use), total(good * length, use), total(cost[ok] * length, use)
        Q, v = SQ / np.maximum(S, 1e-9), S / np.maximum(points, 1e-9)
        c = np.sqrt(np.maximum(w * np.clip(Q, 0, 1) * np.maximum(Q - P0, 0) * v / (np.maximum(A, 1e-9) * price), 0)) - 1
        K = np.floor(1 + np.where((S > 0) & (c > 0), c, 0) * A / np.maximum(S, 1e-9)).astype(np.int64)
        K = np.clip(K - (K % 2 == 0), 1, 1025)
        P = np.where(K > 1, (A * P0 + (K - 1) * SQ) / np.maximum(A + (K - 1) * S, 1e-9), P0)
    return passes(P, K)[0]


def weights(d, q, family):
    """number of passes of every segment, always odd; fewer in a well that would get too many points"""
    for j in range(41):
        if family == "pal24_scan":
            k = fixed_rule(d, q, max(33 - 2 * j, 1))
        else:
            k = square_root_rule(d, q, 1e-9 * 2 ** (j / 2), 8 if family in MAIN else 4)
        if len(d.xy) + sum((k[a] - 1) * (len(thinned(d.xy[a:b + 2])) - 1) for a, b in zip(*runs(d, k))) <= 0.98 * POINTS:
            break
    return k


def repeated(d, k):
    """the curves with all their passes; the first pass keeps every point"""
    out = [[] for _ in d.curves]
    for (c, a), o in zip(d.parts, d.first):
        n = k[o:o + len(a) - 1]
        cut, a = np.r_[0, np.flatnonzero(np.diff(n)) + 1, len(n)], a.astype(np.int64)
        line = [a[:1]]
        for i, j in zip(cut[:-1], cut[1:]):
            back = thinned(a[i:j + 1])[::-1] if n[i] > 1 else None
            line += [a[i + 1:j + 1]] + ([back[1:], back[::-1][1:]] * (n[i] // 2) if n[i] > 1 else [])
        out[c] += split_long(np.concatenate(line)) if (n > 1).any() else [a]
    return out
