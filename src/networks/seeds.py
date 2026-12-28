"""Seed points of the tracer. X is always (curve, row): the column of a curve in a row, nan where it is absent."""
import numpy as np

from networks.decoder import curve_rows, runs_of

ISOLATED = 8.0  # px to the next curve: a seed there cannot be mistaken for the neighbour
STEADY = 4.0  # px: sideways movement within 3 rows, above it the curve is too steep for a good seed


def hull(X, pad=1):
    """smallest and largest column of every curve within +-pad rows"""
    H = X.shape[1]
    P = np.pad(X, ((0, 0), (pad, pad)), constant_values=np.nan)
    lo, hi = X.copy(), X.copy()
    for s in range(2 * pad + 1):
        lo, hi = np.fmin(lo, P[:, s:s + H]), np.fmax(hi, P[:, s:s + H])
    lo[np.isnan(X)] = hi[np.isnan(X)] = np.nan
    return lo, hi


def seed_quality(X):
    """per curve and row: distance to the nearest other curve, and whether the curve is steady"""
    lo, hi = hull(X)
    d = np.full(X.shape, 1e4, np.float32)
    for i in range(len(X) if len(X) > 1 else 0):
        g = np.maximum(np.maximum(lo[i][None] - hi, lo - hi[i][None]), 0.0)
        g[i] = np.nan
        d[i] = np.where(np.isnan(g), 1e4, g).min(0)
    d[np.isnan(X)] = -1.0
    return d, (hi - lo) <= STEADY


def in_zone(X, rects):
    """rows of the curves inside the rectangles (row0, row1, column0, column1)"""
    ys, xi = np.arange(X.shape[1])[None], np.round(np.nan_to_num(X, nan=-1e9))
    out = np.zeros(X.shape, bool)
    for a, b, c, d in rects:
        out |= (ys >= a) & (ys < b) & (xi >= c) & (xi < d)
    return out & np.isfinite(X)


def negative_points(img, near, rects, n, rng, tries=2048):
    """n points inside the rectangles away from all curves; up to half of them on other ink"""
    area = ((rects[:, 1] - rects[:, 0]) * (rects[:, 3] - rects[:, 2])).astype(np.float64)
    r = rects[rng.choice(len(rects), size=tries, p=area / area.sum())]
    ys = (r[:, 0] + rng.random(tries) * (r[:, 1] - r[:, 0])).astype(np.int64)
    xs = (r[:, 2] + rng.random(tries) * (r[:, 3] - r[:, 2])).astype(np.int64)
    free, m = ~near[ys, xs].astype(bool), img[ys, xs].min(-1).astype(np.int32)
    dark = np.flatnonzero(free & (m < np.median(m) - 40))
    nd = min(int(round(n * 0.5)), len(dark))
    pick = list(rng.choice(dark, size=nd, replace=False)) if nd else []
    rest = np.setdiff1d(np.flatnonzero(free), pick)
    nr = min(n - nd, len(rest))
    pick += list(rng.choice(rest, size=nr, replace=False)) if nr else []
    pick = np.asarray(pick, np.int64)
    return np.column_stack([xs[pick], ys[pick]]).astype(np.float32).reshape(-1, 2)


def training_seeds(X, rects, img, near, rng, max_seeds=48):
    """1 or 2 seeds on every curve, moved by up to 2 px, and 15 % points that are on no curve: (x, y, curve or -1)"""
    out = []
    if len(X):
        ok, (d, steady) = in_zone(X, rects), seed_quality(X)
        usable = [int(i) for i in rng.permutation(len(X)) if ok[i].sum() >= 16]
        cap = int(max_seeds * 0.85)
        k = rng.integers(1, 3, len(usable))
        while k.sum() > cap and (k > 1).any():
            k[rng.choice(np.flatnonzero(k > 1))] -= 1
        for i, n in zip(usable[:cap], k[:cap]):
            iso = ok[i] & (d[i] >= ISOLATED)
            if iso.any():
                pool = np.flatnonzero(iso & steady[i]) if (iso & steady[i]).any() else np.flatnonzero(iso)
                rows = rng.choice(pool, size=min(int(n), len(pool)), replace=False)
            else:
                best = np.where(ok[i], d[i], -1.0)
                rows = [rng.choice(np.flatnonzero(best >= best.max() - 1e-6))]
            for r in rows:
                j = min(2.0, max(0.0, float(d[i, r]) / 2 - 0.5))
                out.append((float(np.clip(X[i, r] + rng.uniform(-j, j), 0, img.shape[1] - 1)), r, i))
    n = min(max(1, int(round(0.15 / 0.85 * len(out)))), max_seeds - len(out)) if out else 2
    if len(rects):
        out += [(x, y, -1) for x, y in negative_points(img, near, rects, n, rng)]
    out = np.asarray(out, np.float32).reshape(-1, 3)
    return out[rng.permutation(len(out))]


# ------------------------------------------------------------------------------------------- seeds from other predictions
def coincide(xa, xb, px, frac):
    """two tracks run within px on more than this share of their common rows"""
    both = np.isfinite(xa) & np.isfinite(xb)
    n = int(both.sum())
    if n == 0 or n < 0.5 * min(np.isfinite(xa).sum(), np.isfinite(xb).sum()):
        return False
    return (np.abs(xa[both] - xb[both]) <= px).sum() > frac * n


def distinct(X, px, frac):
    """indices of the tracks without repetitions; the longest track of a group stays"""
    keep = []
    for i in np.argsort(-np.isfinite(X).sum(1), kind="stable"):
        if not any(coincide(X[i], X[j], px, frac) for j in keep):
            keep.append(int(i))
    return sorted(keep)


def middle_row(d, steady):
    """row in the middle of the longest isolated stretch of a curve, moved to a steady place nearby"""
    iso = d >= ISOLATED
    if not iso.any():  # never isolated: the most isolated stretch
        s, e = max(runs_of(d >= d.max() - 1e-6), key=lambda r: r[1] - r[0])
        return (s + e - 1) // 2
    s, e = max(runs_of(iso), key=lambda r: r[1] - r[0])
    r, near = (s + e - 1) // 2, np.flatnonzero(steady[s:e]) + s
    if len(near):
        best = near[np.argmin(np.abs(near - r))]
        r = best if abs(best - r) <= max((e - s) // 4, 2) else r
    return r


def candidate_seeds(sources, y0, h, W, px=2.0, frac=0.9):
    """one seed (x, y, 0) on every curve of the sources; a curve found by an earlier source is not seeded again"""
    out, kept = [], []
    for curves in sources:
        X, _ = curve_rows(curves, y0, 0, h, W, min_rows=8)
        if not len(X):
            continue
        X = X[distinct(X, px, frac)]
        d, steady = seed_quality(X)
        for i in range(len(X)):
            if not any(coincide(X[i], t, px, frac) for t in kept):
                r = middle_row(d[i], steady[i])
                out.append((float(X[i, r]), float(r), 0))
        kept += list(X)
    return np.asarray(out, np.float32).reshape(-1, 3)


def without_repeats(curves, y0, px=2.0, frac=0.9, h=1600):
    """drops decoded curves that repeat a longer one"""
    if len(curves) < 2:
        return curves
    X = np.full((len(curves), h), np.nan, np.float32)
    for x, parts in zip(X, curves):
        for q in parts:
            r = q[:, 1] - y0
            ok = (r >= 0) & (r < h)
            x[r[ok]] = q[ok, 0]
    return [curves[i] for i in distinct(X, px, frac)]
