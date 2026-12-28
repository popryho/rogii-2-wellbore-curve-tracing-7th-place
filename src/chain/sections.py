"""Rows where one section of a log ends and the next begins. LightGBM looks at bins of 4 rows: ink, colour and ruled lines of the image,
ends and jumps of the curves, similarity of the column profile above and below, phase of the depth grid, each with its surroundings.

python -m chain.sections   ->   models/sections.pkl   (from wells of the four folds: all with such a border and 700 others)"""

import numpy as np
from lightgbm import LGBMClassifier
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

from common import FOLDS, HELD_OUT, TiffRows, load_annotation, load_meta, load_model, load_pickle, run_pool, save_pickle
from matching import WINDOW, window_of
from pieces.extract import simplified
from wells.prepare import stacks

BIN, COL = 4, 8
IMAGE = ["dark1", "dark2", "white", "colour", "lh", "lv", "trans", "rule", "lhrun", "vcu", "vcd"]
CURVES = ["cover", "hj", "hjb", "ends", "starts"]


# ------------------------------------------------------------------------------------------------------------ features
def line_pixels(g):
    """pixels darker than those 3 or 7 rows above and below"""
    out = np.zeros(g.shape, bool)
    for d in (3, 7):
        if len(g) > 2 * d:
            out[d:-d] |= np.minimum(g[:-2 * d], g[2 * d:]) - g[d:-d] > 20
    return out


def image_rows(tiff):
    """statistics of every row, and the shares of ink and of vertical lines in cells of 4 x 8 pixels"""
    H, W = tiff.H, tiff.W
    n, m = -(-H // BIN), -(-W // COL)
    F, cells = np.full((H, len(IMAGE)), np.nan, np.float32), np.zeros((2, n, m), np.float32)
    for y0 in range(0, H, 2048):
        y1 = min(H, y0 + 2048)
        a = max(0, y0 - 8)
        img = tiff.rows(a, min(H, y1 + 8))[:, :W]
        g = (img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114 + 0.5).astype(np.int16)
        chroma, here = img.max(2).astype(np.int16) - img.min(2), slice(y0 - a, y1 - a)
        dark, ink, across, down = g < 128, g < 200, line_pixels(g), line_pixels(g.T).T
        wide = down.copy()
        wide[:, 1:] |= down[:, :-1]
        wide[:, :-1] |= down[:, 1:]
        for k, v in enumerate((dark, ink, g > 235, (chroma > 60) & (g < 230), across, down)):
            F[y0:y1, k] = v[here].mean(1)
        F[y0:y1, 6] = np.abs(np.diff(ink[here].astype(np.int8), axis=1)).sum(1) / max(1, W - 1)
        F[y0:y1, 7] = (uniform_filter1d(dark[here].astype(np.float32), 64, axis=1) >= 0.95).mean(1)
        F[y0:y1, 8] = (uniform_filter1d(across[here].astype(np.float32), 64, axis=1) >= 0.9).mean(1)
        r = np.arange(y0, y1) - a
        for k, step in ((9, -8), (10, 8)):  # vertical lines that continue 8 rows above and below
            ok = r[(r + step >= 0) & (r + step < len(g))]
            F[ok + a, k] = (down[ok] & wide[ok + step]).sum(1) / (down[ok].sum(1).astype(np.float32) + 1)
        for c, v in zip(cells, (ink, down)):
            v = np.pad(v[here].astype(np.float32), ((0, -(y1 - y0) % BIN), (0, m * COL - W)))
            c[y0 // BIN:y0 // BIN + len(v) // BIN] = v.reshape(-1, BIN, m, COL).mean((1, 3))
    return F, cells


def curve_rows(curves, H):
    """per row: curves, jumps of 12 and of 40 columns, ends and starts that are not at a border of a window"""
    F = np.zeros((H + 2, len(CURVES)), np.float32)
    for a in (np.asarray(a, float) for c in curves for a in c):
        top, end = a[:, 1].min(), a[:, 1].max()
        i, j = int(np.clip(np.ceil(top), 0, H)), int(np.clip(np.floor(end), -1, H - 1))
        if j >= i:
            F[i, 0] += 1
            F[j + 1, 0] -= 1
        for y, row, k in ((end, j, 3), (top, i, 4)):
            if min(y % WINDOW, WINDOW - y % WINDOW) > 4 and 0 <= row < H:
                F[row, k] += 1
        dx, dy = np.abs(np.diff(a, axis=0)).T
        m = (dy <= 3) & (dx >= 12)
        row = np.clip(((a[:-1, 1] + a[1:, 1]) * 0.5)[m].astype(int), 0, H - 1)
        np.add.at(F[:, 1], row, 1)
        np.add.at(F[:, 2], row, dx[m] >= 40)
    F[:, 0] = np.cumsum(F[:, 0])
    return F[:H]


def binned(F, how):
    F = np.pad(F, ((0, -len(F) % BIN), (0, 0)), constant_values=np.nan)
    F = F.reshape(-1, BIN, F.shape[1])
    known = np.isfinite(F).any(1)
    return np.where(known, how(np.where(known[:, None], F, 0), 1), np.nan if how is np.nanmean else 0)


def profile_similarity(P, n):
    """correlation of the mean column profiles of the n bins above and below"""
    s = np.concatenate([np.zeros((1, P.shape[1])), np.cumsum(P, 0, dtype=np.float64)])
    out, i = np.full(len(P), np.nan, np.float32), np.arange(n, len(P) - n + 1)
    a, b = (s[i] - s[i - n]) / n, (s[i + n] - s[i]) / n
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    size = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    out[i] = np.where(size > 1e-9, (a * b).sum(1) / np.maximum(size, 1e-12), 1.0)
    return out


def grid_period(v):
    """distance of the horizontal grid lines: first strong peak of the autocorrelation"""
    x, hi = np.nan_to_num(v - np.nanmean(v)), 300
    if len(x) < 4 * hi:
        hi = max(8, len(x) // 4)
    f = np.fft.rfft(x, 2 * len(x))
    c = np.fft.irfft(f * np.conj(f))[:hi + 2]
    if c[0] <= 0:
        return 0.0
    c = c / c[0]
    peaks = [k for k in range(6, hi + 1) if c[k] > c[k - 1] and c[k] >= c[k + 1] and c[k] > 0.1]
    if not peaks:
        return 0.0
    k = min(k for k in peaks if c[k] >= 0.8 * max(c[i] for i in peaks))
    bend = c[k - 1] - 2 * c[k] + c[k + 1]
    return float(k + (0.5 * (c[k - 1] - c[k + 1]) / bend if abs(bend) > 1e-12 else 0.0))


def grid_phase(v, period, reach, n):
    """cosine of the change of the phase of a grid between the rows above and below, and the smaller coherence"""
    cos, coherence = np.full((2, n), np.nan, np.float32)
    if period > 0:
        v = np.nan_to_num(v).astype(np.float64)
        z = np.concatenate([[0], np.cumsum(v * np.exp(2j * np.pi * np.arange(len(v)) / period))])
        s = np.concatenate([[0], np.cumsum(v)])
        y, reach = np.clip(np.arange(n) * BIN + BIN // 2, 0, len(v)), int(max(16, reach))
        ok = (y - reach >= 0) & (y + reach <= len(v))
        y = y[ok]
        a, b = z[y] - z[y - reach], z[y + reach] - z[y]
        p = a * np.conj(b)
        cos[ok] = np.where(np.abs(p) > 1e-12, np.real(p) / np.maximum(np.abs(p), 1e-12), 1.0)
        coherence[ok] = np.minimum(np.abs(a) / np.maximum(s[y] - s[y - reach], 1e-9), np.abs(b) / np.maximum(s[y + reach] - s[y], 1e-9))
    return cos, coherence


def bin_features(wid, curves):
    with TiffRows(load_meta().path[wid]) as tiff:
        F, cells = image_rows(tiff)
    f = dict(zip(IMAGE, binned(F, np.nanmean).T))
    C = binned(curve_rows(curves, len(F)), np.nansum)
    f.update({k: C[:, i] / (BIN if k == "cover" else 1) for i, k in enumerate(CURVES)})
    for n in (4, 16, 64):
        f[f"cd{n}"], f[f"cl{n}"] = (profile_similarity(P, n) for P in cells)
    d, n = grid_period(F[:, 4]), len(cells[0])
    f["ph1_cos"], f["ph1_coh"] = grid_phase(F[:, 4], d, 4 * d, n)
    for k in (5, 10):
        f[f"ph{k}_cos"], _ = grid_phase(F[:, 0], k * d, 2 * k * d, n)
    return with_surroundings({k: v.astype(np.float16).astype(np.float32) for k, v in f.items()})


def with_surroundings(f):
    cover, n, out = np.maximum(f["cover"], 1), len(f["cover"]), {}
    ratios = dict(hj_r=f["hj"] / cover, hjb_r=f["hjb"] / cover, es_r=(f["ends"] + f["starts"]) / cover)
    i = np.arange(n)
    for k, v in {**f, **ratios}.items():
        v = np.nan_to_num(v, nan=np.nanmedian(v) if np.isfinite(v).any() else 0.0)
        s = np.concatenate([[0.0], np.cumsum(v, dtype=np.float64)])

        def mean(a, b):
            ok, m = (i + a >= 0) & (i + b <= n), np.full(n, np.nan, np.float32)
            m[ok] = (s[i[ok] + b] - s[i[ok] + a]) / (b - a)
            return m

        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        out[k], out[f"{k}_z"] = v, (v - q2) / (q3 - q1 + 0.001)
        if k not in IMAGE and k not in CURVES and k not in ratios and k != "ph1_coh":
            out[f"{k}_min2"], out[f"{k}_min8"] = minimum_filter1d(v, 5), minimum_filter1d(v, 17)
            continue
        for d in (1, 2, 4):
            out[f"{k}_m{d}"], out[f"{k}_p{d}"] = v[np.clip(i - d, 0, n - 1)], v[np.clip(i + d, 0, n - 1)]
        out[f"{k}_max2"], out[f"{k}_max8"] = maximum_filter1d(v, 5), maximum_filter1d(v, 17)
        if k in CURVES or k in ratios:
            out[f"{k}_sum2"], out[f"{k}_sum8"] = mean(-2, 3) * 5, mean(-8, 9) * 17
        for d in (16, 64):
            out[f"{k}_dd{d}"] = mean(1, d + 1) - mean(-d, 0)
    return {k: np.asarray(v, np.float32) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------------------- cuts
def section_borders(wid, curves):
    """rows with a probability of at least 0.99, more than 100 bins apart"""
    model = load_model("sections")
    if not any(curves):
        return []
    f = bin_features(wid, curves)
    p = np.nan_to_num(model["model"].predict_proba(np.column_stack([f[k] for k in model["features"]]))[:, 1].astype(np.float32))
    best, out = np.flatnonzero((p >= maximum_filter1d(p, 101) - 1e-12) & (p >= 0.99)), []
    for i in best[np.argsort(-p[best], kind="stable")]:
        if all(abs(i - j) > 100 for j in out):
            out.append(int(i))
    return sorted(i * BIN + BIN // 2 for i in out)


def cut_part(a, row):
    """a polyline in the pieces between its crossings of a row, the crossing with integer coordinates"""
    out, cur = [], [a[0]]
    for p, q in zip(a[:-1], a[1:]):
        if (p[1] - row) * (q[1] - row) < 0:
            m = np.round(p + (row - p[1]) / (q[1] - p[1]) * (q - p))
            out.append(np.array(cur + [m]))
            cur = [m]
        cur.append(q)
    return [s for s in out + [np.array(cur)] if len(s) >= 2]


def cut_at(curves, borders):
    """a piece that reaches 20 rows beyond a border on both sides is cut there; the lower parts become new curves"""
    out, extra = [], []
    for parts in curves:
        of, cut = [window_of(a) for a in parts], {}
        for w in sorted(set(of)):
            here = [a for a, v in zip(parts, of) if v == w]
            y = np.concatenate(here)[:, 1]
            rows = [r for r in borders if r // WINDOW == w and y.min() < r - 20 and y.max() > r + 20]
            groups = [[] for _ in range(len(rows) + 1)]
            for r in rows:
                here = [s for a in here for s in cut_part(a, r)]
            for a in here:
                groups[np.searchsorted(rows, a[:, 1].mean())].append(a)
            groups = [g for g in groups if g]
            if len(groups) > 1:
                cut[w] = groups
        out.append([a for a, w in zip(parts, of) if w not in cut] + [a for g in cut.values() for a in g[0]])
        extra += [g for groups in cut.values() for g in groups[1:]]
    return out + extra


# ------------------------------------------------------------------------------------------------------------- training
def true_borders(curves, zone):
    """[(first row, last row)] between the annotated sections: from the last end above to the first start below, if the curves show them"""
    box = [(np.median(p[:, 0]), p[:, 1].min(), p[:, 1].max()) for p in (np.concatenate(c) for c in curves if c)]
    found = []
    for x0, x1, sections in stacks(zone):
        inside = [(y0, y1) for x, y0, y1 in box if x0 - 15 <= x <= x1 + 15]
        for (_, b), (c, _) in zip(sections[:-1], sections[1:]):
            lo, hi = min(b, c), max(b, c)
            ends = [y1 for y0, y1 in inside if lo - 400 <= y1 <= hi + 400 and y0 < lo - 100]
            starts = [y0 for y0, y1 in inside if lo - 400 <= y0 <= hi + 400 and y1 > hi + 100]
            if ends and starts:
                lo, hi = (max(ends), min(starts)) if max(ends) <= min(starts) else [0.5 * (np.median(ends) + np.median(starts))] * 2
            found.append((float(lo), float(hi)))
    out = []
    for lo, hi in sorted(found, key=lambda t: t[0]):  # borders of neighbouring tracks at the same depth
        if out and lo <= out[-1][1] + 30:
            out[-1] = min(out[-1][0], lo), max(out[-1][1], hi)
        else:
            out.append((lo, hi))
    return out


def training_rows(task):
    """features of all bins at a border and of 500 other ones inside the annotated rectangles"""
    wid, name = task
    annotated, zone = load_annotation(wid)
    curves = [q for w in load_pickle(f"pieces/{name}/{wid}.pkl").values() for *_, parts in w["kept"] if (q := simplified(parts))]
    f = bin_features(wid, curves)
    y = np.arange(len(f["cover"])) * BIN + BIN / 2
    inside = np.any([(y >= y0 + 40) & (y <= y1 - 40) for _, y0, _, y1 in zone], axis=0)
    near, border = np.zeros((2, len(y)), bool)
    for lo, hi in true_borders(annotated, zone):
        near |= (y >= lo - 40) & (y <= hi + 40)
        at = (y >= lo - 8) & (y <= hi + 8)
        border |= at & ((np.abs(y - lo) <= 16) | (np.abs(y - hi) <= 16)) if hi - lo > 64 else at
    other = np.flatnonzero(inside & ~near & ~border)
    if len(other) > 500:
        other = np.random.default_rng(int(wid, 16) % 2 ** 32).choice(other, 500, replace=False)
    rows = np.unique(np.concatenate([np.flatnonzero(border), other]))
    return np.column_stack([v[rows] for v in f.values()]), border[rows], list(f)


def main():
    part = load_meta().query("split == 'train' and part != 'b12'").part
    fold = {p: f for f in FOLDS for p in HELD_OUT[f]}
    has = np.array([len(stacks(load_annotation(wid)[1])) > 0 for wid in part.index])
    others = part.index[~has]
    wells = sorted([*part.index[has], *others[np.random.default_rng(0).permutation(len(others))[:700]]])
    X, y, names = zip(*run_pool(training_rows, [(wid, fold[part[wid]]) for wid in wells]))
    m = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.5, reg_lambda=1.0, verbose=-1, n_jobs=12, random_state=0)
    save_pickle("models/sections.pkl", dict(model=m.fit(np.concatenate(X), np.concatenate(y)), features=names[0]))


if __name__ == "__main__":
    main()
