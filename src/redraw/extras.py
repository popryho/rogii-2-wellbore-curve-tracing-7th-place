"""Lines that are added to a curve once: other versions of its uncertain stretches, and copies into the page breaks of the image."""
import numpy as np
from scipy.spatial import cKDTree

from matching import TAU, WINDOW, Sampled
from redraw.weights import thinned


def stretches(d, k, sources):
    """{curve: lines}: the source curves T, D and B follow a curve for the most part; where one of them runs 1 to 50 pixels beside it, its
    version is added, if the curve itself has many passes. The new line costs little precision and can add much recall."""
    out, curves = {}, {i: (s.pts, k[d.segment_of(i)], np.floor(s.pts[:, 1] / WINDOW)) for i, s in enumerate(d.samples) if s is not None}
    for w in np.unique(np.concatenate([c[2] for c in curves.values()])).astype(int) if curves else []:
        found = [Sampled([a.astype(int) for a in c]) for source in "TDB" for c in sources.get(w * WINDOW, {}).get(source, []) if c]
        found = [(s, at) for s in found if len(at := np.flatnonzero(np.floor(s.pts[:, 1] / WINDOW) == w)) >= 50]
        for i, (pts, passes, window) in curves.items():
            mine = window == w
            if mine.sum() < 50 or passes[mine].mean() < 12:
                continue
            tree, added, left, right = cKDTree(pts[mine]), [], pts[mine, 0].min() - TAU, pts[mine, 0].max() + TAU
            for s, at in found:
                p = s.pts[at]
                if ((p[:, 0] >= left) & (p[:, 0] <= right)).mean() < 0.5:
                    continue
                gap = tree.query(p, distance_upper_bound=50 + 1e-9)[0]
                if (gap <= TAU).mean() < 0.5:
                    continue
                new = (gap > 1) & (gap <= 50)
                if added:
                    new &= np.isinf(cKDTree(np.concatenate(added)).query(p, distance_upper_bound=2.0)[0])
                for a, b in long_runs(new, (np.diff(at) != 1) | (np.diff(s.part[at]) != 0)):
                    added.append(p[a:b])
                    out.setdefault(i, []).append(piece_of(s, at[a], at[b - 1]))
    return {i: [x for x in lines if len(x) > 1] for i, lines in out.items()}


def long_runs(new, cut, least=20, length=52):
    """runs of at least 20 new points, made longer up to 52 points inside their part"""
    ends = np.r_[0, np.flatnonzero(cut) + 1, len(new)]
    for lo, hi in zip(ends[:-1], ends[1:]):
        e = np.diff(np.r_[0, new[lo:hi].astype(np.int8), 0])
        for a, b in zip(np.flatnonzero(e == 1) + lo, np.flatnonzero(e == -1) + lo):
            if b - a >= least and hi - lo >= length:
                need = max(length - (b - a), 0)
                before = min(need // 2, a - lo)
                after = min(need - before, hi - b)
                yield a - min(need - after, a - lo), b + after


def piece_of(s, i, j):
    """line from the sampled point i to j of a curve, through its own points"""
    line = np.concatenate([s.pts[i:i + 1], s.points[s.segment[i] + 1:s.segment[j] + 1], s.pts[j:j + 1]])
    line = np.round(line).astype(np.int64)
    line = line[np.r_[True, (np.diff(line, axis=0) != 0).any(1)]]
    short = thinned(line)
    return short if np.hypot(*np.diff(short, axis=0).T).sum() >= 51 else line


def near_gaps(d, gaps):
    """segments within 300 rows of a page break"""
    y = d.xy[:, 1]
    end = np.where(d.piece >= 0, np.r_[y[1:], 0], y)
    return np.any([(np.maximum(y, end) >= a - 300) & (np.minimum(y, end) <= b + 300) for a, b in gaps], axis=0)


def copies_in_gaps(d, gaps):
    """{curve: lines}: the annotated curves run on through the empty strip of a page break, nobody knows how. The 280 rows on both sides are
    stretched into the strip by 30, 60 and 90 % of its height."""
    out = {}
    for first, last in gaps:
        for c, a in d.parts:
            for y0, y1, line, sign in ((first - 280, first, first, 1), (last, last + 280, last, -1)):
                for p in between(a, y0, y1) if a[:, 1].max() >= y0 and a[:, 1].min() <= y1 else ():
                    for share in (0.3, 0.6, 0.9):
                        b = p.copy()
                        b[:, 1] += sign * share * (last - first + 1) * (1 - np.abs(line - p[:, 1]) / 280)
                        b = np.round(b).astype(np.int64)
                        b = b[np.r_[True, (np.diff(b, axis=0) != 0).any(1)]]
                        if len(b) > 1:
                            out.setdefault(c, []).append(b)
    return out


def between(a, y0, y1):
    """the pieces of a line between two rows"""
    pieces = [[]]
    for p, q in zip(a[:-1], a[1:]):
        dy = q[1] - p[1]
        t0, t1 = sorted(((y0 - p[1]) / dy, (y1 - p[1]) / dy)) if dy else (0, 1) if y0 <= p[1] <= y1 else (1, 0)
        t0, t1 = max(t0, 0), min(t1, 1)
        if t0 > 0:
            pieces.append([])
        if t0 <= t1:
            pieces[-1] += [p + t1 * (q - p)] if pieces[-1] else [p + t0 * (q - p), p + t1 * (q - p)]
        if t1 < 1:
            pieces.append([])
    return [np.array(p, float) for p in pieces if len(p) > 1]
