"""Features of the curves that may repeat another one.
copies   second, third, ... curve of a group on one line; label keep: the window scores best with at least that many of them
partial  single curves with 30 % or more of their rows on other curves; label drop: the window scores better without the curve

python -m dedup.features SET ROUTE   ->   dedup/SET_ROUTE/<id>.pkl"""
import argparse
from functools import partial

import cv2
import numpy as np
import pandas as pd

from common import load_annotation, load_families, load_meta, load_sources, run_pool, save_pickle, well_ids
from dedup.windows import RoutedWindow, columns, on_one_line
from maps import Images
from matching import WINDOW, Sampled, assign, clip_all, f_matrix, window_rects
from router.route import load_route
from router.tracks import IMAGE_TYPES


class Scores:
    """score of a window without some of its curves"""

    def __init__(self, G, rects, curves):
        P = clip_all([Sampled(c) for c in curves], rects)
        self.of, self.F = np.array([i for i, _ in P], int), f_matrix([p for _, p in P], G)

    def without(self, drop):
        return assign(self.F[~np.isin(self.of, list(drop))])[0]


def beside(image, r, c, reach):
    """pixels of the image up to `reach` columns beside the points"""
    return image[r[:, None], np.clip(c[:, None] + np.arange(-reach, reach + 1), 0, image.shape[1] - 1)]


def path(X, i, width):
    """rows and columns of a curve, columns also as pixels"""
    r = np.flatnonzero(np.isfinite(X[i]))
    return r, X[i, r], np.clip(np.round(X[i, r]).astype(int), 0, width - 1)


def count_along(count, r, c):
    """number of curves that the count map shows near the points, and the same as an integer"""
    v = beside(count, r, c, 2).max(1).astype(float)
    return v, np.floor(v + 0.4)


def quantiles(prefix, v, qs):
    return {f"{prefix}_q{q}": float(np.percentile(v, q)) for q in qs}


def shape_features(w, r, x, width):
    return dict(x_rel=float(np.median(x)) / width, x_range=float(np.ptp(x)), tort=float(np.abs(np.diff(x)).sum()) / max(1, r[-1] - r[0]),
                y_top=int(r[0]), y_bot=int(r[-1]), w=w.ya // WINDOW, win_K=w.n_tracks, **{f"win_n_{s}": len(c) for s, c in w.sources.items()})


def end_places(w):
    """column of the upper end, first row, column of the lower end, last row, middle column, size of every group"""
    out = []
    for g in w.groups:
        r = np.flatnonzero(np.isfinite(w.X[g[0]]))
        x = w.X[g[0], r]
        if len(r):
            out.append((x[:30].mean(), r[0] + w.ya, x[-30:].mean(), r[-1] + w.ya, np.median(x), len(g)))
    return out


def copies_next_window(d, ya, others, above):
    """size of the group that continues this one in the window above or below, and the distance to it"""
    if others is None:
        return np.nan, np.nan
    best, n = 1e9, 0
    for c in others:
        if above:
            touch, dist = d[1] - ya <= 20 and c[3] >= ya - 21, abs(d[0] - c[2])
        else:
            touch, dist = d[3] >= ya + WINDOW - 21 and c[1] <= ya + WINDOW + 20, abs(d[2] - c[0])
        dist = dist if touch else abs(d[4] - c[4])
        if dist < best:
            best, n = dist, c[5]
    return n if best <= 15 else 0, min(best, 999.0)


# ----------------------------------------------------------------------------------------------------------------- copies
def copy_rows(w, dup, ends, prob, counts, S):
    out, XS = [], {s: S[s] for s in w.sources}
    for g in dup:
        n, rep = len(g), g[0]
        s0, i0 = w.chosen[rep]
        r, x, c = path(w.X, rep, prob.shape[1])
        rows, track = w.rows[g].astype(float), w.track[s0][i0]
        others = [s for s in w.sources if s != s0]
        f = dict(shape_features(w, r, x, prob.shape[1]), n=n, len_rep=rows[0], len_min=rows.min(), len_mean=rows.mean(),
                 len_ratio=rows.min() / rows[0], x_std=float(x.std()), win_n_final=len(w.chosen), win_n_groups=len(dup),
                 win_n_extra=sum(len(q) - 1 for q in dup), trk_final=sum(w.track[s][i] == track for s, i in w.chosen))
        for s in w.sources:
            f[f"src_{s}"] = int(s == s0)
            f[f"near_{s}"] = sum(on_one_line(w.X[rep], v) for v in XS[s])
            f[f"trk_{s}"] = sum(k == track for k in w.track[s].values())
            here = (np.abs(XS[s][:, r] - x) <= 4).sum(0)
            f[f"nr_{s}_med"], f[f"nr_{s}_mean"] = float(np.median(here)), float(here.mean())
        for a, b in (("near", "near_{}"), ("nr", "nr_{}_med")):
            v = [f[b.format(s)] for s in others]
            f.update({f"{a}_alt_max": max(v), f"{a}_alt_min": min(v), f"n_{a}_alt_max": n - max(v)})
        here = (np.abs(w.X[:, r] - x) <= 4).sum(0)
        f.update(fn_med=float(np.median(here)), fn_mean=float(here.mean()), fn_max=int(here.max()), fn_gt_n=float((here > n).mean()))
        k = {}
        for m, count in counts.items():
            v, k[m] = count_along(count, r, c)
            typical = int(np.clip(np.floor(np.median(v) + 0.4), 1, 8))
            f.update({f"{m}_med": float(np.median(v)), f"{m}_mean": float(v.mean()), f"{m}_max": float(v.max()), f"{m}_cov": float((v > 0).mean()),
                      f"{m}_ge_n": float((k[m] >= n).mean()), f"{m}_tm": typical, f"{m}_n_tm": n - typical, f"{m}_ge2": float((k[m] >= 2).mean()),
                      f"{m}_sur_mean": float((here - v).mean()), f"{m}_sur_pos": float((here > k[m]).mean()),
                      f"{m}_sur_med": float(np.median(here - k[m]))}, **quantiles(m, v, (10, 25, 75, 90)))
        p, band = prob[r, c] / 255.0, (beside(prob, r, c, 8) >= 128).sum(1)
        f.update(ink_mean=float(p.mean()), ink_lo=float((p < 0.5).mean()), band_med=float(np.median(band)), band_mean=float(band.mean()),
                 band_q90=float(np.percentile(band, 90)), wide_mean=float((beside(prob, r, c, 30) >= 128).mean(1).mean()))
        own = x[:30].mean(), r[0] + w.ya, x[-30:].mean(), r[-1] + w.ya, np.median(x)
        f["n_above"], f["d_above"] = copies_next_window(own, w.ya, ends.get(w.ya - WINDOW), True)
        f["n_below"], f["d_below"] = copies_next_window(own, w.ya, ends.get(w.ya + WINDOW), False)
        f["nb_max"] = np.nanmax([f["n_above"], f["n_below"], -1])
        for j in range(2, n + 1):
            d = np.abs(w.X[g[j - 1]] - w.X[rep])
            d = d[np.isfinite(d)]
            common, d = len(d), d if len(d) else np.zeros(1)  # no common row: they are neighbours of a third curve
            out.append(dict(f, group=tuple(g), index=g[j - 1], j=j, j_rel=j / n, n_after=n - j, len_j=rows[j - 1], len_j_rel=rows[j - 1] / rows[0],
                            dx_mean=float(d.mean()), dx_max=float(d.max()), dx_le1=float((d <= 1).mean()), dx_eq=float((d < 0.5).mean()),
                            com_rel=common / rows[j - 1], **{f"{m}_ge_j": float((k[m] >= j).mean()) for m in k},
                            **{f"{m}_j_tm": j - f[f"{m}_tm"] for m in k},
                            **{f"{m}_sur_j": float((here - (n - j) > k[m]).mean()) for m in k}))
    return out


# --------------------------------------------------------------------------------------------------------- partial repeats
def runs_outside(parts, covered):
    """the parts of a curve in the rows that no other curve covers"""
    out = []
    for a in parts:
        idx = np.flatnonzero(~np.isin(a[:, 1], covered))
        out += [s for s in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(s) >= 2]
    return out


def look(X, i, img, prob):
    """ink and colour along a curve, and its curvature"""
    r, x, c = path(X, i, prob.shape[1])
    p = prob[r, c] / 255.0
    px = beside(img, r, c, 1).astype(np.float32)
    px = px[np.arange(len(r)), px.mean(2).argmin(1)]
    steady = np.diff(r) == 1
    bend = np.abs(np.diff(x, 2))[steady[1:] & steady[:-1]] if len(x) > 2 else np.zeros(0)
    return dict(ink_mean=float(p.mean()), ink_min=float(p.min()), ink_q10=float(np.percentile(p, 10)), ink_lo=float((p < 0.5).mean()),
                dark=float(255 - px.mean()), chroma=float((px.max(1) - px.min(1)).mean()), **{k: float(px[:, j].mean()) for j, k in enumerate("RGB")},
                curv=float(bend.mean()) if len(bend) else 0.0)


def partial_rows(w, dup, cand, covered, img, prob, counts, S):
    out, grouped = [], {i for g in dup for i in g}
    share = covered.sum(1) / np.maximum(w.rows, 1)
    for i in cand:
        r, x, c = path(w.X, i, prob.shape[1])
        others = np.delete(np.arange(len(w.X)), i)
        near = (np.abs(w.X[:, r] - x) <= 4)
        on = near[others].sum(1) / len(r)
        parent = int(others[np.argmax(on)])
        free = ~covered[i, r]
        edge = np.flatnonzero(np.diff(np.r_[0, free, 0]))
        runs = runs_outside(w.curves[i], np.flatnonzero(covered[i]) + w.ya)
        s0, i0 = w.chosen[i]
        track = w.track[s0][i0]
        here, p = near.sum(0), look(w.X, parent, img, prob)
        f = dict(shape_features(w, r, x, prob.shape[1]), index=i, rows=len(r), cover_any=float(share[i]), cover_best=float(on.max()),
                 n_part50=int((on >= 0.5).sum()), p_rows=int(w.rows[parent]), len_rel=len(r) / max(1, w.rows[parent]),
                 p_cover=float(share[parent]), p_ingroup=int(parent in grouped), unc_rows=int(free.sum()),
                 unc_run=int((edge[1::2] - edge[::2]).max()) if len(edge) else 0, trim_parts=len(runs), trim_rows=sum(map(len, runs)),
                 n_final=len(w.chosen), n_groups=len(dup), trk_final=sum(w.track[s][k] == track for s, k in w.chosen),
                 trk_pred=w.route.get((w.ya, track), ("", np.nan))[1], trk_switched=int((w.ya, track) in w.route),
                 nn_med=float(np.median(here)), nn_mean=float(here.mean()), **{f"src_{s}": int(s == s0) for s in w.sources},
                 **look(w.X, i, img, prob), **{f"p_{k}": p[k] for k in ("ink_mean", "ink_lo", "dark", "curv")})
        for s in w.sources:
            d = np.abs(S[s][:, r] - x)
            if s == s0:
                d[i0] = np.inf
            f[f"ag4_{s}"], f[f"ag2_{s}"] = (float((d <= t).any(0).mean()) for t in (4, 2))
        for m, count in counts.items():
            v, k = count_along(count, r, c)
            f.update({f"{m}_med": float(np.median(v)), f"{m}_mean": float(v.mean()), f"{m}_cov": float((v > 0).mean()),
                      f"{m}_sur_pos": float((here > k).mean()), f"{m}_sur_mean": float((here - v).mean()),
                      f"{m}_drop_ok": float((here - 1 >= np.maximum(k, 1)).mean())}, **quantiles(m, v, (10, 90)))
            f.setdefault("count", k.astype(np.uint8))
        out.append(f)
    return out


def coverage(X):
    """(curve, row): another curve lies within 4 px"""
    with np.errstate(invalid="ignore"):
        return np.array([(np.abs(np.delete(X, i, 0) - X[i]) <= 4).any(0) for i in range(len(X))]).reshape(X.shape)


def well(task, name, version):
    wid, route = task
    cv2.setNumThreads(1)
    images, H = Images(wid, name), load_meta().H[wid]
    windows = {ya: RoutedWindow(s, ya, route) for ya, s in load_sources(name, wid, version).items()}
    ends = {ya: end_places(w) for ya, w in windows.items()}
    annotated, zone = load_annotation(wid) if name != "test" else ([], None)
    annotated = [Sampled(c) for c in annotated if c]
    copies, partials, n_scored = [], [], 0
    for ya, w in windows.items():
        rects = window_rects(zone, ya) if zone is not None else []
        G = [g for _, g in clip_all(annotated, rects)] if len(rects) else []
        n_scored += len(G) > 0
        dup, covered = [g for g in w.groups if len(g) > 1], coverage(w.X)
        alone = {g[0] for g in w.groups if len(g) == 1}
        cand = [i for i in sorted(alone) if w.rows[i] >= 50 and covered[i].sum() / w.rows[i] >= 0.3]
        if not dup and not cand:
            continue
        img, prob, counts = images.window(ya)
        S = {s: np.array([w.X[w.chosen.index((s, i))] if (s, i) in w.chosen else columns([c], ya)[0] for i, c in enumerate(cs)]).reshape(-1, WINDOW)
             for s, cs in w.sources.items()}
        new = copy_rows(w, dup, ends, prob, counts, S), partial_rows(w, dup, cand, covered, img, prob, counts, S)
        if G:
            scores, best = Scores(G, rects, w.curves), {}
            for g in dup:
                v = [scores.without(g[k:]) for k in range(1, len(g) + 1)]
                best[tuple(g)] = max(k + 1 for k, s in enumerate(v) if s >= max(v) - 1e-12)
            for f in new[0]:
                f["label"] = f["j"] <= best[f["group"]]
            for f in new[1]:
                f["label"] = scores.without([f["index"]]) > scores.without([])
        for f in new[0] + new[1]:
            f.update(id=wid, ya=ya, depth_rel=ya / H)
        copies, partials = copies + new[0], partials + new[1]
    family = load_families().get(wid)
    out = [pd.DataFrame(rows).assign(weight=1.0 / max(1, n_scored), **{k: int(family == f) for k, f in IMAGE_TYPES.items()})
           for rows in (copies, partials)]
    save_pickle(f"dedup/{name}_{version}/{wid}.pkl", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("route", choices=["v1", "v2"])
    a = ap.parse_args()
    route = load_route(f"{a.set}_{a.route}")
    run_pool(partial(well, name=a.set, version=a.route), [(wid, route.get(wid, {})) for wid in well_ids(a.set)])


if __name__ == "__main__":
    main()
