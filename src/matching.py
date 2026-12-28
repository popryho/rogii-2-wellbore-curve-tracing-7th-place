"""The matching rule of the competition: curves are sampled every pixel and cut to windows of 1,600 rows inside the annotated
rectangles; predicted and annotated curves are paired one to one by the F score of the points that lie within 4 pixels of the other
curve; a window scores (sum of F) / (pairs + half of the curves without partner)."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

TAU, WINDOW, MIN_POINTS, F_MIN = 4.0, 1600, 50, 0.5
REACH = TAU + 1e-9


class Sampled:
    """a curve (list of parts) with one point per pixel of its length
    pts, part    the sampled points and their parts     points, segment    the given points and the index of the last one before a sample"""

    def __init__(self, parts):
        n = np.array([len(a) for a in parts])
        self.points = p = np.concatenate(parts).astype(float)
        of = np.repeat(np.arange(len(parts)), n)
        step = np.where(of[1:] == of[:-1], np.hypot(*np.diff(p, axis=0).T), 2.0)
        s = np.concatenate([[0.0], np.cumsum(step)])
        last = np.cumsum(n) - 1
        first = last - n + 1
        m = np.ceil(s[last] - s[first]).astype(np.int64) + 1
        self.part = np.repeat(np.arange(len(parts)), m)
        j = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)
        t = np.where(j == m[self.part] - 1, s[last][self.part], s[first][self.part] + j)
        self.pts = np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])
        self.segment = np.clip(np.searchsorted(s, t, "right") - 1, first[self.part], last[self.part] - 1)
        self.order = np.argsort(self.pts[:, 1], kind="stable")
        self.y = self.pts[self.order, 1]

    def inside(self, rects):
        """indices of the points inside the rectangles in runs of at least 50, None if there are fewer than 50"""
        lo, hi = np.searchsorted(self.y, rects[:, 1].min(), "left"), np.searchsorted(self.y, rects[:, 3].max(), "right")
        if hi - lo < MIN_POINTS:
            return None
        idx = np.sort(self.order[lo:hi])
        x, y = self.pts[idx].T
        idx = idx[np.any([(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) for x0, y0, x1, y1 in rects], axis=0)]
        if len(idx) == 0:
            return None
        run = np.cumsum(np.concatenate([[True], (np.diff(idx) != 1) | (np.diff(self.part[idx]) != 0)])) - 1
        idx = idx[np.bincount(run)[run] >= MIN_POINTS]
        return idx if len(idx) else None

    def clip(self, rects):
        """the same points"""
        idx = self.inside(rects)
        return None if idx is None else self.pts[idx]


def window_rects(zone, ya):
    """the annotated rectangles inside the window that begins at row ya"""
    z = zone.copy()
    z[:, 1], z[:, 3] = np.maximum(z[:, 1], ya), np.minimum(z[:, 3], ya + WINDOW)
    return z[z[:, 3] > z[:, 1]]


def windows(zone):
    for ya in range(int(zone[:, 1].min() // WINDOW) * WINDOW, int(np.ceil(zone[:, 3].max())), WINDOW):
        rects = window_rects(zone, ya)
        if len(rects):
            yield ya, rects


def window_of(part):
    """number of the window in which a part of a curve lies"""
    return int(np.floor(np.asarray(part, float)[:, 1].mean() / WINDOW))


def clip_all(curves, rects):
    """[(index, points)] of the sampled curves that have points in the rectangles"""
    c = [(i, s.clip(rects)) for i, s in enumerate(curves)]
    return [(i, p) for i, p in c if p is not None]


def share_near(pts, tree, reach=REACH):
    return float(np.isfinite(tree.query(pts, distance_upper_bound=reach)[0]).mean())


def near_curves(P, Q, reach=REACH):
    """matrices (points of the curves P, curves Q) and (points of the curves Q, curves P): is the point near the curve?"""
    n_p, n_q = [len(p) for p in P], [len(q) for q in Q]
    of_q, of_p = np.zeros((sum(n_p), len(Q)), bool), np.zeros((sum(n_q), len(P)), bool)
    if P and Q:
        trees = [cKDTree(np.concatenate(c), balanced_tree=False, compact_nodes=False) for c in (P, Q)]
        m = trees[0].sparse_distance_matrix(trees[1], reach, output_type="ndarray")
        of_q[m["i"], np.repeat(np.arange(len(Q)), n_q)[m["j"]]] = True
        of_p[m["j"], np.repeat(np.arange(len(P)), n_p)[m["i"]]] = True
    return of_q, of_p


def shares(near, P):
    """matrix (curves P, columns of `near`): mean over the points of a curve"""
    n = np.array([len(p) for p in P], int)
    return np.add.reduceat(near, np.cumsum(n) - n, axis=0, dtype=np.int64) / n[:, None] if len(n) else np.zeros((0, near.shape[1]))


def precision_recall(P, G, reach=REACH):
    """matrices (predicted, annotated) of the shares of points near the other curve"""
    near_g, near_p = near_curves(P, G, reach)
    return shares(near_g, P), shares(near_p, G).T


def f_matrix(P, G):
    precision, recall = precision_recall(P, G)
    total = precision + recall
    return np.where(total > 0, 2 * precision * recall / np.where(total > 0, total, 1.0), 0.0)


def assign(F):
    """(score of the window, predicted curves of the pairs, their annotated curves)"""
    n_p, n_g = F.shape
    Fm = np.where(F >= F_MIN, F, 0.0)
    r, c = linear_sum_assignment(-Fm)
    ok = Fm[r, c] >= F_MIN
    r, c = r[ok], c[ok]
    return float(Fm[r, c].sum() / (len(r) + 0.5 * (n_g - len(r)) + 0.5 * (n_p - len(r)))) if n_p else 0.0, r, c


def f_rows(curves, G, rects):
    """row of the F matrix for every curve (list of parts), None for a curve without points in the rectangles"""
    P, out = [(i, p) for i, c in enumerate(curves) if c and (p := Sampled(c).clip(rects)) is not None], [None] * len(curves)
    for k in range(0, len(P), 100):
        for (i, _), row in zip(P[k:k + 100], f_matrix([p for _, p in P[k:k + 100]], G)):
            out[i] = row
    return out


def score(rows):
    """score of a window from the rows of its curves"""
    rows = [r for r in rows if r is not None]
    return assign(np.array(rows))[0] if rows else 0.0
