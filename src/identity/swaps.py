"""Curves that touch may continue on each other's line. A candidate is a stretch of rows between two such places, or between one of them
and the end of the window, with two possible edits:

X  the curves a and b exchange the stretch
R  curve a takes the stretch of line b; b is another curve of the answer or a curve of a source that the answer does not contain"""
import numpy as np

from dedup.windows import on_one_line
from matching import WINDOW

NEAR, TOUCH, MIN_ROWS, JOIN = 4.0, 2.5, 6, 12.0


def interpolated(parts, ya):
    """column of a curve in every row of the window, also between its points; gaps of up to 3 rows are closed"""
    x = np.full(WINDOW, np.nan)
    for a in parts:
        a = np.asarray(a, float)
        a = a[np.argsort(a[:, 1], kind="stable")]
        r = np.arange(max(int(np.ceil(a[0, 1] - ya)), 0), min(int(np.floor(a[-1, 1] - ya)), WINDOW - 1) + 1)
        x[r] = np.interp(r + ya, a[:, 1], a[:, 0])
    rows = np.flatnonzero(np.isfinite(x))
    for i in np.flatnonzero(np.diff(rows) > 1):
        a, b = rows[i], rows[i + 1]
        if b - a <= 4:
            r = np.arange(a + 1, b)
            x[r] = np.interp(r, [a, b], [x[a], x[b]])
    return x


# ----------------------------------------------------------------------------------------------------------------- edits
def cut(a, y):
    """a polyline in the pieces between its crossings of row y"""
    out, cur = [], [a[0]]
    for p, q in zip(a[:-1], a[1:]):
        if (p[1] - y) * (q[1] - y) < 0:
            m = p + (y - p[1]) / (q[1] - p[1]) * (q - p)
            out.append(np.array(cur + [m]))
            cur = [m]
        cur.append(q)
    return [s for s in out + [np.array(cur)] if len(s) >= 2]


def split(parts, y0, y1):
    """the lines above y0, between y0 and y1, and below y1, each from top to bottom; None: no limit"""
    lines, out = [np.asarray(a, float) for a in parts if len(a) >= 2], ([], [], [])
    for y in (y0, y1):
        lines = lines if y is None else [s for a in lines for s in cut(a, y)]
    for s in lines:
        middle = 0.5 * (s[:, 1].min() + s[:, 1].max())
        k = 0 if y0 is not None and middle < y0 else 2 if y1 is not None and middle > y1 else 1
        out[k].append(s[::-1] if s[0, 1] > s[-1, 1] else s)
    return out


def join(lines, y0, y1):
    """connects the lines that end and begin at a cut, the closest first; integer coordinates"""
    lines = list(lines)
    for y in (y0, y1):
        while y is not None:
            pairs = [(abs(p[-1, 0] - q[0, 0]), i, j) for i, p in enumerate(lines) if abs(p[-1, 1] - y) < 1e-6
                     for j, q in enumerate(lines) if i != j and abs(q[0, 1] - y) < 1e-6]
            if not pairs or min(pairs)[0] > JOIN:
                break
            _, i, j = min(pairs)
            lines[i] = np.vstack([lines[i], lines[j]])
            del lines[j]
    out = []
    for a in lines:
        q = np.round(a).astype(np.int64)
        q = q[np.r_[True, np.any(np.diff(q, axis=0) != 0, axis=1)]]
        if len(q) >= 2:
            out.append(q)
    return sorted(out, key=lambda q: (q[:, 1].min(), q[:, 0].mean()))


# ------------------------------------------------------------------------------------------------------------ candidates
def stretches(xa, xb):
    """places where two lines run apart between touches: dict of rows u..v, cut rows y0, y1 (None at the end of a line) and numbers"""
    both = np.isfinite(xa) & np.isfinite(xb)
    s = np.where(both, xa - xb, 0.0)
    d, far = np.abs(s), both & (np.abs(s) > NEAR)
    cross = np.zeros(WINDOW, bool)
    cross[1:] = both[1:] & both[:-1] & (np.sign(s[1:]) * np.sign(s[:-1]) < 0)
    touch = both & (d <= TOUCH)
    touch[1:] |= cross[1:]
    touch[:-1] |= cross[1:]
    rows = np.flatnonzero(both & ~touch)
    if far.sum() < MIN_ROWS or not touch.any() or not len(rows):
        return []
    gap, out = np.flatnonzero(np.diff(rows) > 1), []
    for u, v in zip(np.r_[rows[0], rows[gap + 1]].tolist(), np.r_[rows[gap], rows[-1]].tolist()):
        n = int(far[u:v + 1].sum())
        top, bottom = u > 0 and touch[u - 1], v < WINDOW - 1 and touch[v + 1]
        if n < MIN_ROWS or not (top or bottom):
            continue
        f = dict(u=u, v=v, n_far=n, y0=None, y1=None, ft=0, fb=0, dct=np.nan, dcb=np.nan)
        for on, r, step, names in ((top, u - 1, -1, ("y0", "dct", "ft")), (bottom, v + 1, 1, ("y1", "dcb", "fb"))):
            best, first = (np.inf, None), r
            while on and 0 <= r < WINDOW and touch[r] and abs(r - first) < 30:  # the row where the lines are closest
                q = r - step
                c = abs(s[r] + s[q]) / 2 if both[q] else d[r]
                if c < best[0] - 1e-9:
                    best = c, r
                r += step
            if on:
                f[names[0]], f[names[1]] = best[1] - 0.5 * step, best[0]
                f[names[2]] = int(cross[best[1] + (step < 0)])
        out.append(f)
    return out


class Lines:
    """curves: parts of the K curves of an answer in this window, sources: parts of the further lines, all with columns X per row"""

    def __init__(self, ya, curves, sources):
        self.ya, self.curves, self.K, self.parts = ya, curves, len(curves), curves + sources
        self.X = np.array([interpolated(p, ya) for p in self.parts])

    def candidates(self, most):
        X, K, out = self.X, self.K, []
        if K < 2:
            return out
        some = np.isfinite(X).any(1)
        lo, hi = np.where(np.isfinite(X), X, np.inf).min(1), np.where(np.isfinite(X), X, -np.inf).max(1)

        def meet(i, j):
            return some[i] and some[j] and lo[i] <= hi[j] + NEAR and lo[j] <= hi[i] + NEAR

        def add(kind, a, b, f):
            out.append(dict(f, kind=kind, a=a, b=b, y0=None if f["y0"] is None else self.ya + f["y0"],
                            y1=None if f["y1"] is None else self.ya + f["y1"]))

        for a in range(K):
            for b in range(a + 1, K):
                for f in stretches(X[a], X[b]) if meet(a, b) else ():
                    add("X", a, b, f)
                    if f["y0"] is not None and f["y1"] is not None:
                        add("R", a, b, f)
                        add("R", b, a, f)
        others = []  # one source line per place, the longest first
        for i in K + np.argsort(-np.isfinite(X[K:]).sum(1), kind="stable"):
            if some[i] and not any(meet(i, j) and on_one_line(X[i], X[j]) for j in others):
                others.append(int(i))
        for i in others:
            same = [k for k in range(K) if meet(i, k) and on_one_line(X[i], X[k])]
            for k in range(K):
                rows = np.isfinite(X[k])
                if not meet(i, k) or same and same != [k] or (np.abs(X[i][rows] - X[k][rows]) <= NEAR).mean() < 0.3:
                    continue
                for f in stretches(X[k], X[i]):
                    if f["y0"] is not None and f["y1"] is not None:
                        add("R", k, i, f)
        if len(out) > most:
            out = sorted(out, key=lambda c: (-c["n_far"], c["kind"] == "R", c["b"] >= K))[:most]
        return out

    def edit(self, curves, c):
        """changes the list of curves"""
        a, b, y = c["a"], c["b"], (c["y0"], c["y1"])
        if c["kind"] == "X":
            (ua, ma, la), (ub, mb, lb) = split(curves[a], *y), split(curves[b], *y)
            curves[a], curves[b] = join(ua + mb + la, *y), join(ub + ma + lb, *y)
        else:
            up, _, low = split(curves[a], *y)
            curves[a] = join(up + split(self.parts[b], *y)[1] + low, *y)

    def apply(self, candidates, p):
        """the curves after all edits with p >= 0.5, the surest first, a stretch of a curve only once; None without an edit"""
        curves, done, changed = list(self.curves), [[] for _ in self.curves], False
        for i in np.argsort(-p, kind="stable"):
            c = candidates[i]
            if p[i] < 0.5:
                break
            top, end = self.ya - 1 if c["y0"] is None else c["y0"], self.ya + WINDOW + 1 if c["y1"] is None else c["y1"]
            if all(end <= a or top >= b for k in touched(c) for a, b in done[k]):
                self.edit(curves, c)
                changed = True
                for k in touched(c):
                    done[k].append((top, end))
        return curves if changed else None


def touched(c):
    """the curves of the answer that an edit changes"""
    return (c["a"], c["b"]) if c["kind"] == "X" else (c["a"],)
