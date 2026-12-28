"""Table for the router. In every window the curves of three sources, B (pieces of the ink maps), D (decoder) and T (tracer), are grouped
into tracks: curves that overlap sideways. One row compares D or T with B on one track.

python -m router.tracks SET [v1|v2]   ->   tracks/SET_VERSION.csv

Columns with _p describe B, with _d the alternative. `gain` is the change of the window's score if the alternative replaces B on this track."""
import argparse
import os
from functools import partial

import cv2
import numpy as np
import pandas as pd

from common import WORK, load_annotation, load_families, load_sources, run_pool, well_ids
from maps import PixelTable
from matching import WINDOW, Sampled, assign, clip_all, f_matrix, window_rects

IMAGE_TYPES = dict(fam_color="rgb_render_color", fam_bw="bw_scan", fam_pal="pal24_scan", fam_mono="rgb_render_mono", fam_noisy="rgb_noisy")
SHAPE = ["n_p", "n_d", "n_diff", "rows_p", "rows_d", "rows_ratio", "cov_p2d", "cov_d2p", "p_only", "d_only", "p_only_rows", "d_only_rows",
         "dup_p", "dup_d", "width", "sup_p", "unsup_p", "worst_p", "miss_p", "sup_d", "unsup_d", "worst_d", "miss_d", "ink_k", "K",
         "share_rows", "win_n_p", "win_n_d"] + list(IMAGE_TYPES)
PATH = ["tort_p", "tort_d", "tort_ratio", "zr_max_d", "zr_share_d", "ov_def_rows", "ov_def_share", "cap_ov"]
IDENTITY = [f"e_{n}_{s}" for s in "pd" for n in ("cov", "disp", "d90", "jmax", "jmean", "sw", "nsw", "ncl", "nclx", "endd", "sepmin", "sepmean",
                                                 "edup", "eid2")]
CROSS = ["e_d2p_mean", "e_d2p_max", "e_p2d_mean", "e_p2d_max", "e_newid", "e_lostid", "e_nid", "e_nid_p", "e_nid_d"]


# ------------------------------------------------------------------------------------------------------- curves of a window
class Curve:
    """a curve inside the window: mean column x of every row y, length and, with an ink mask, the longest stretch away from the ink"""

    def __init__(self, parts, ya, ink=None):
        rows, self.length, self.off, self.off_rows = {}, 0.0, 0, 0
        for a in parts:
            a = np.asarray(a, float)
            if len(a) < 2:
                continue
            s = np.r_[0, np.cumsum(np.hypot(*np.diff(a, axis=0).T))]
            t = np.arange(0, s[-1] + 1e-9, 1.0)
            x, y = np.interp(t, s, a[:, 0]), np.interp(t, s, a[:, 1])
            r = np.round(y).astype(int) - ya
            m = (r >= 0) & (r < WINDOW)
            for xi, ri in zip(x[m], r[m]):
                rows.setdefault(ri, []).append(xi)
            if ink is None or not m.any():
                continue
            self.length += float(np.hypot(np.diff(x), np.diff(y))[m[1:] & m[:-1]].sum())
            d = np.diff(np.r_[0, m & ~ink[np.clip(r, 0, WINDOW - 1), np.clip(np.round(x).astype(int), 0, ink.shape[1] - 1)], 0])
            start, end = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
            if len(start) and (end - start).max() > self.off:
                j = int((end - start).argmax())
                self.off, self.off_rows = int(end[j] - start[j]), int(np.ptp(r[start[j]:end[j]]) + 1)
        self.y = np.fromiter(rows, int)
        self.x = np.array([np.mean(v) for v in rows.values()])
        self.dense = np.full(WINDOW, np.nan)
        self.dense[self.y] = self.x


def group_sideways(curves, margin=10.0):
    """track number of every curve: their column ranges, widened by the margin, overlap"""
    lo, hi = np.array([c.x.min() for c in curves]), np.array([c.x.max() for c in curves])
    track, n, end = np.zeros(len(curves), int), -1, -np.inf
    for i in np.argsort(lo):
        if lo[i] - margin > end:
            n, end = n + 1, hi[i]
        track[i], end = n, max(end, hi[i])
    return track


def tracks_of(sources, ya, ink=None):
    """({source: {index of the curve: Curve}}, {source: {index: track}}, column range of every track)"""
    C = {s: {i: c for i, c in ((i, Curve(parts, ya, ink)) for i, parts in enumerate(cs)) if len(c.y)} for s, cs in sources.items()}
    flat = [(s, i, c) for s in C for i, c in C[s].items()]
    track = group_sideways([c for *_, c in flat]) if flat else np.zeros(0, int)
    of = {s: {} for s in C}
    span = [(np.inf, -np.inf)] * (track.max() + 1 if len(track) else 0)
    for (s, i, c), k in zip(flat, track):
        of[s][i] = int(k)
        span[k] = min(span[k][0], c.x.min()), max(span[k][1], c.x.max())
    return C, of, span


# ------------------------------------------------------------------------------------------------- agreement, ink and path
def together(a, b):
    """(rows that hold both curves, share of them where the curves are at most 4 px apart); a, b: columns per row, nan where absent"""
    d = np.abs(a - b)
    n = int(np.isfinite(d).sum())
    return n, float((d <= 4).sum() / n) if n else 0.0


def same_place(a, b):
    n, close = together(a.dense, b.dense)
    return n > 0.5 * min(len(a.y), len(b.y)) and close > 0.5


def repeated(curves):
    return sum(same_place(a, b) for i, a in enumerate(curves) for b in curves[i + 1:])


def covered(A, B):
    """per curve of A: share of its rows with a curve of B within 4 px"""
    D = np.array([b.dense for b in B]).reshape(-1, WINDOW)
    return np.array([(np.abs(D[:, a.y] - a.x) <= 4).any(0).sum() / len(a.y) for a in A])


def ink_support(curves, near, ink):
    """mean probability on the curves, share below 0.25, mean of the weakest curve, share of the ink that no curve covers"""
    drawn, values = np.zeros(ink.shape, np.uint8), []
    for c in curves:
        x = np.clip(np.round(c.x).astype(int), 0, ink.shape[1] - 1)
        ok = c.y < len(ink)
        values.append(near[c.y[ok], x[ok]].astype(np.float32) / 255.0)
        drawn[c.y[ok], x[ok]] = 1
    v = np.concatenate(values) if values else np.zeros(0)
    n = int(ink.sum())
    missed = float((ink & (cv2.dilate(drawn, np.ones((1, 9), np.uint8)) == 0)).sum() / n) if n else 0.0
    return (float(v.mean()) if len(v) else 0.0, float((v < 0.25).mean()) if len(v) else 0.0,
            min([float(v.mean()) for v in values if len(v) >= 50], default=1.0), missed)


def missing_copies(B, A, count):
    """rows where B holds two or more curves on one line, the count map agrees, and A holds fewer: (their number, their share)"""
    X, Y = (np.array([c.dense for c in cs]).reshape(-1, WINDOW) for cs in (B, A))
    several, fewer = np.zeros(WINDOW, bool), np.zeros(WINDOW, bool)
    for c in B:
        y = np.sort(c.y)
        x = c.dense[y]
        cols = np.clip(np.round(x).astype(int)[:, None] + np.arange(-2, 3), 0, count.shape[1] - 1)
        k = np.floor(count[y[:, None], cols].max(1) / 16.0 + 0.4)
        b, a = ((np.abs(Z[:, y] - x) <= 4).sum(0) for Z in (X, Y))
        co = (k >= 2) & (b >= 2)
        several[y[co]] = True
        fewer[y[co & (a < np.minimum(k, b))]] = True
    return int(fewer.sum()), float(fewer.sum() / several.sum()) if several.any() else 0.0


def path_features(B, A, count):
    def side(cs):
        n = sum(len(c.y) for c in cs)
        worst = max(cs, key=lambda c: c.off, default=None)
        return (float(np.sum([c.length for c in cs]) / n) if n else np.nan), worst.off if worst else 0, worst.off_rows if worst else 0

    (tp, _, _), (td, off, off_rows) = side(B), side(A)
    rows = len(np.unique(np.concatenate([c.y for c in B + A])))
    n, share = missing_copies(B, A, count)
    return dict(tort_p=tp, tort_d=td, tort_ratio=td / tp if tp > 0 else np.nan, zr_max_d=off, zr_share_d=off_rows / max(1, rows),
                ov_def_rows=n, ov_def_share=share, cap_ov=int(n >= 100 and share >= 0.5))


# --------------------------------------------------------------------------------------------- identity: embeddings along the curves
def embeddings_along(c, mask, emb, scale):
    """embeddings at the ink pixels within 2 columns of the curve, from top to bottom"""
    y = np.sort(c.y)
    x = c.dense[y]
    cols = np.round(x).astype(int)[:, None] + np.arange(-2, 3)
    inside = (cols >= 0) & (cols < mask.shape[1])
    cols_in = np.clip(cols, 0, mask.shape[1] - 1)
    d = np.where(inside & mask[y[:, None], cols_in], np.abs(cols - x[:, None]), np.inf)
    j, r = d.argmin(1), np.arange(len(y))
    ok = np.isfinite(d[r, j])
    return emb[y[ok], cols_in[r, j][ok]].astype(np.float32) / scale


def n_identities(chunks, radius):
    """number of groups with at least two members among the mean embeddings of consecutive stretches"""
    if len(chunks) < 2:
        return 1
    centre, size = [], []
    for c in chunks:
        if centre:
            d = np.linalg.norm(np.asarray(centre) - c, axis=1)
            j = int(d.argmin())
            if d[j] <= radius:
                size[j] += 1
                centre[j] = centre[j] + (c - centre[j]) / size[j]
                continue
        centre.append(np.array(c, float))
        size.append(1)
    return max(1, sum(n >= 2 for n in size))


def n_peaks(v, threshold, reach):
    v, n = v.copy(), 0
    while len(v) and v.max() >= threshold:
        k = int(v.argmax())
        v[max(0, k - reach):k + reach + 1] = -1.0
        n += 1
    return n


class Identity:
    """how constant the embedding is along a curve; distances in units of the well's typical distance between curves"""

    def __init__(self, curve, e, unit):
        self.curve, self.rows, self.n, self.median, self.jump, self.chunks = curve, len(curve.y), len(e), None, None, None
        n = len(e)
        if n < 20:
            return
        self.median = np.median(e, 0)
        d = np.linalg.norm(e - self.median, axis=1) / unit
        self.spread, self.d90 = float(np.median(d)), float(np.percentile(d, 90))
        if n >= 50:  # change of the mean embedding between the 25 pixels before and after every place
            c = np.vstack([np.zeros((1, e.shape[1])), np.cumsum(e, 0, dtype=np.float64)])
            k = np.arange(25, n - 24)
            step = np.linalg.norm((c[k + 25] - 2 * c[k] + c[k - 25]) / 25, axis=1) / unit
            m = min(50, n // 2)
            self.jump, self.switches = float(step.max()), n_peaks(step, 0.3, 25)
            self.ends = float(np.linalg.norm(e[:m].mean(0) - e[-m:].mean(0)) / unit)
        self.chunks = e[:n // 25 * 25].reshape(n // 25, 25, -1).mean(1) if n >= 25 else e.mean(0, keepdims=True)
        self.groups = n_identities(self.chunks, 0.5 * unit)


def identity_side(cs, unit):
    f = dict.fromkeys(["cov", "disp", "d90", "jmax", "jmean", "sw", "nsw", "ncl", "nclx", "endd", "sepmin", "sepmean", "edup", "eid2"], -1.0)
    if not cs:
        return f
    f["cov"] = float(sum(c.n for c in cs) / sum(c.rows for c in cs))
    known, long = [c for c in cs if c.median is not None], [c for c in cs if c.jump is not None]
    if known:
        f.update(disp=float(np.average([c.spread for c in known], weights=[float(c.rows) for c in known])), d90=max(c.d90 for c in known),
                 ncl=float(np.mean([c.groups for c in known])), nclx=float(max(c.groups for c in known)))
    if long:
        f.update(jmax=max(c.jump for c in long), jmean=float(np.average([c.jump for c in long], weights=[float(c.rows) for c in long])),
                 sw=float(np.mean([c.switches > 0 for c in long])), nsw=float(sum(c.switches for c in long)), endd=max(c.ends for c in long))
    if len(known) >= 2:
        P, pairs = np.asarray([c.median for c in known]), np.triu_indices(len(known), 1)
        D = np.linalg.norm(P[:, None] - P[None], axis=2)[pairs] / unit
        apart = np.array([not same_place(known[a].curve, known[b].curve) for a, b in zip(*pairs)])
        f.update(sepmin=float(D.min()), sepmean=float(D.mean()), edup=float((D < 0.3).sum()), eid2=float(((D < 0.3) & apart).sum()))
    return f


def identity_cross(B, A, unit):
    f = dict.fromkeys(CROSS[:6], -1.0)
    b, a = ([c for c in cs if c.median is not None] for cs in (B, A))
    if a and b:
        X = np.linalg.norm(np.asarray([c.median for c in a])[:, None] - np.asarray([c.median for c in b])[None], axis=2) / unit
        d2p, p2d = X.min(1), X.min(0)
        f = dict(e_d2p_mean=float(np.average(d2p, weights=[float(c.rows) for c in a])), e_d2p_max=float(d2p.max()),
                 e_p2d_mean=float(np.average(p2d, weights=[float(c.rows) for c in b])), e_p2d_max=float(p2d.max()),
                 e_newid=float((d2p > 0.5).mean()), e_lostid=float((p2d > 0.5).mean()))
    chunks = [c.chunks for c in B + A if c.chunks is not None]
    n = n_identities(np.vstack(chunks), 0.5 * unit) if chunks else -1
    return dict(f, e_nid=float(n), e_nid_p=float(len(B) - n) if n >= 0 else -99.0, e_nid_d=float(len(A) - n) if n >= 0 else -99.0)


def typical_distance(windows):
    """median distance of the embeddings of two curves at different places of a window, first choice: two pieces"""
    pairs = []
    for C, _, _, E in windows:
        cs = [(s == "B", c, np.median(E[s, i], 0)) for s in C for i, c in C[s].items() if len(E[s, i]) >= 20]
        pairs += [(p and q, float(np.linalg.norm(u - v))) for n, (p, a, u) in enumerate(cs) for q, b, v in cs[n + 1:]
                  if not same_place(a, b)]
    for d in ([d for both, d in pairs if both], [d for _, d in pairs]):
        if len(d) >= 5:
            return float(np.median(d))
    return 3.0


# ------------------------------------------------------------------------------------------------------------------ table
class Gain:
    """score of a window for any choice of curves"""

    def __init__(self, curves, rects, sources):
        self.G = [g for _, g in clip_all(curves, rects)] if len(rects) else []
        if self.G:
            flat = [((s, i), Sampled(q)) for s, cs in sources.items() for i, parts in enumerate(cs)
                    if (q := [np.asarray(a).astype(np.int64) for a in parts if len(a)])]
            P = clip_all([c for _, c in flat], rects)
            self.row, self.F = {flat[i][0]: j for j, (i, _) in enumerate(P)}, f_matrix([p for _, p in P], self.G)

    def __call__(self, of, choice):
        rows = [self.row[s, i] for s in of for i, k in of[s].items() if choice.get(k, "B") == s and (s, i) in self.row]
        return assign(self.F[rows])[0]


def compare(B, A, near, ink):
    """features of the alternative curves A against the pieces B on one track"""
    n_b, n_a = (np.array([len(c.y) for c in cs], float) for cs in (B, A))
    b, a = covered(B, A), covered(A, B)
    sb, sa = ink_support(B, near, ink), ink_support(A, near, ink)
    return dict(same=int(len(B) == len(A) and b.min() >= 1.0 and a.min() >= 1.0), n_p=len(B), n_d=len(A), n_diff=len(A) - len(B),
                rows_p=n_b.sum(), rows_d=n_a.sum(), rows_ratio=n_a.sum() / max(n_b.sum(), 1),
                cov_p2d=(b * n_b).sum() / max(n_b.sum(), 1), cov_d2p=(a * n_a).sum() / max(n_a.sum(), 1),
                p_only=int((b < 0.5).sum()), d_only=int((a < 0.5).sum()), p_only_rows=((1 - b) * n_b).sum(), d_only_rows=((1 - a) * n_a).sum(),
                dup_p=repeated(B), dup_d=repeated(A), sup_p=sb[0], unsup_p=sb[1], worst_p=sb[2], miss_p=sb[3], sup_d=sa[0], unsup_d=sa[1],
                worst_d=sa[2], miss_d=sa[3], ink_k=float(ink.sum()) / 1e4)


def well_rows(wid, name, version):
    sources, table = load_sources(name, wid, version), PixelTable(f"{WORK}/maps/{name}/{wid}_emb.npz")
    prob = np.load(f"{WORK}/maps/{name}/{wid}.npy", mmap_mode="r")
    curves, zone = load_annotation(wid) if name != "test" else ([], None)
    curves = [Sampled(c) for c in curves if c]
    windows = {}
    for ya, S in sources.items():
        mask, emb = table.mask(ya, ya + WINDOW), table.embeddings(ya, ya + WINDOW)
        C, of, span = tracks_of(S, ya, cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        windows[ya] = C, of, span, {(s, i): embeddings_along(c, mask, emb, table.scale) for s in C for i, c in C[s].items()}
    unit, out = typical_distance(windows.values()), []
    types = {c: int(load_families().get(wid) == f) for c, f in IMAGE_TYPES.items()}
    for ya, (C, of, span, E) in windows.items():
        gain = Gain(curves, window_rects(zone, ya), sources[ya]) if zone is not None else None
        if not span or gain and not gain.G:
            continue
        p = np.ascontiguousarray(prob[ya:ya + WINDOW])
        near, count = cv2.dilate(p, np.ones((1, 5), np.uint8)), table.counts(ya, ya + WINDOW) * 16
        n_rows = {s: sum(len(c.y) for c in C[s].values()) for s in C}
        embedded = {k: Identity(C[k[0]][k[1]], e, unit) for k, e in E.items()}
        for k, (x0, x1) in enumerate(span):
            ink = np.zeros(p.shape, bool)
            a, b = int(max(0, x0 - 6)), int(min(p.shape[1], x1 + 7))
            ink[:, a:b] = p[:, a:b] >= 128
            on = {s: [i for i in C[s] if of[s][i] == k] for s in C}
            B, IB = [C["B"][i] for i in on["B"]], [embedded["B", i] for i in on["B"]]
            for alt in ("D", "T"):
                A, IA = [C[alt][i] for i in on[alt]], [embedded[alt, i] for i in on[alt]]
                if not A and not B:
                    continue
                f = compare(B, A, near, ink)
                g = np.nan if gain is None else 0.0 if f["same"] else gain(of, {k: alt}) - gain(of, {})
                out.append(dict(id=wid, ya=ya, comp=k, alt=alt, gain=g, **f, width=x1 - x0, K=len(span), x0=x0, x1=x1,
                                share_rows=(f["rows_p"] + f["rows_d"]) / max(n_rows["B"] + n_rows[alt], 1), win_n_p=len(sources[ya]["B"]),
                                win_n_d=len(sources[ya][alt]), **types, **path_features(B, A, count),
                                **{f"e_{n}_{s}": v for s, cs in (("p", IB), ("d", IA)) for n, v in identity_side(cs, unit).items()},
                                **identity_cross(IB, IA, unit)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("version", nargs="?", default="v2", help="v1: the folds with their first tracers")
    a = ap.parse_args()
    rows = run_pool(partial(well_rows, name=a.set, version=a.version), well_ids(a.set))
    os.makedirs(f"{WORK}/tracks", exist_ok=True)
    pd.DataFrame([r for w in rows for r in w]).to_csv(f"{WORK}/tracks/{a.set}_{a.version}.csv", index=False)


if __name__ == "__main__":
    main()
