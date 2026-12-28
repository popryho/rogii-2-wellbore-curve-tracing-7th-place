"""Second copies: where two annotated curves lie on one line, the answer often has only one of them, and a copy of it raises the score.
LightGBM decides for every piece from its neighbours, the curve count of the networks, its colour, its lane (a group of columns that
holds curves all along the log) and the other windows of its curve.

python -m chain.copies fit         ->   models/copies.pkl   from the routed curves of the folds
python -m chain.copies test|b12    ->   answers/SET/copies.csv.zip"""
import argparse
import warnings
import zlib
from functools import partial

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from chain.lines import off_the_border
from common import (
    FOLDS,
    WORK,
    Sets,
    curves_to_json,
    load_annotation,
    load_families,
    load_meta,
    load_model,
    load_pickle,
    load_sources,
    parse_curves,
    read_answers,
    run_pool,
    save_pickle,
    well_ids,
    write_answers,
)
from dedup.windows import RoutedWindow, routed_curves
from maps import Images, ink_colour
from matching import WINDOW, Sampled, clip_all, f_matrix, f_rows, precision_recall, score, window_of, windows
from pieces.extract import simplified
from router.route import load_route
from router.tracks import IMAGE_TYPES

COLOURS = ["red", "yel", "grn", "cyn", "blu", "mag", "blk", "gry"]
KEYS = ["id", "ya", "curve", "near", "gain", "weight"]


def colour_class(rgb):
    """0 .. 5 hues, 6 black, 7 grey"""
    p = rgb.astype(np.float32)
    top, chroma = p.max(-1), np.ptp(p, axis=-1)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    d = np.where(chroma > 0, chroma, 1.0)
    h = np.where(top == r, (g - b) / d % 6.0, np.where(top == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) * 60.0
    hue = np.select([(h < 20) | (h >= 340), h < 70, h < 165, h < 200, h < 265], [0, 1, 2, 3, 4], 5)
    return np.where((chroma >= 60) & (chroma >= 0.35 * np.maximum(top, 1.0)), hue, np.where(top < 115, 6, 7)).astype(np.int8)


def hsv(rgb):
    r, g, b = (float(v) for v in rgb)
    top, chroma = max(r, g, b), max(r, g, b) - min(r, g, b)
    if chroma <= 0:
        return 0.0, 0.0, top / 255.0
    h = (g - b) / chroma % 6.0 * 60.0 if top == r else ((b - r) / chroma + 2.0) * 60.0 if top == g else ((r - g) / chroma + 4.0) * 60.0
    return h, chroma / max(top, 1.0), top / 255.0


def column_per_row(p, ya):
    r = np.clip(np.round(p[:, 1]).astype(int) - ya, 0, WINDOW)
    n = np.bincount(r, minlength=WINDOW + 1)
    return np.where(n > 0, np.bincount(r, weights=p[:, 0], minlength=WINDOW + 1) / np.maximum(n, 1), np.nan)


def window_features(ya, pieces, img, top, counts):
    """pieces [(index of the curve, points)], img the image from row top on, counts the curve counts of the rows of the window"""
    n, P, Q = len(pieces), [p for _, p in pieces], [p[::2] for _, p in pieces]
    S2, S4 = (precision_recall(Q, P, reach + 1e-9)[0] for reach in (2.0, 4.0))
    for S in (S2, S4):
        np.fill_diagonal(S, 0)
    F2, F4 = (np.where(S + S.T > 0, 2 * S * S.T / np.where(S + S.T > 0, S + S.T, 1.0), 0.0) for S in (S2, S4))
    line = Sets(n)
    for i, j in np.argwhere(F4 >= 0.5):
        line.join(i, j)
    line = [line.find(i) for i in range(n)]
    X, out = np.array([column_per_row(p, ya) for p in P]), []
    for i, ((k, p), q) in enumerate(zip(pieces, Q)):
        (x, y), xs = p.T, np.sort(p[:, 0])
        x05, x50, x95, height = xs[int(0.05 * (len(xs) - 1))], xs[len(xs) // 2], xs[int(0.95 * (len(xs) - 1))], np.ptp(y)
        f = dict(ya=ya, curve=k, n_pts=len(p), rows=height, tort=len(p) / max(height, 1.0), x_med=x50, x_rng=x95 - x05, x_std=x.std(),
                 y_rel0=(y.min() - ya) / WINDOW, y_rel1=(y.max() - ya) / WINDOW, slope=np.polyfit(y, x, 1)[0] if height > 10 else 0.0, n_win_pc=n)
        f4, f2, s4, s2 = (np.sort(np.delete(m[i], i))[::-1] if n > 1 else np.zeros(1) for m in (F4, F2, S4, S2))
        f.update(f4_max=f4[0], f4_2nd=f4[1] if n > 2 else 0.0, **{f"n_f4_{t}": (f4 >= t / 100).sum() for t in (50, 80, 95)}, f2_max=f2[0],
                 **{f"n_f2_{t}": (f2 >= t / 100).sum() for t in (50, 80)}, s4_max=s4[0], s2_max=s2[0], n_s4_50=(s4 >= 0.5).sum(),
                 n_s2_50=(s2 >= 0.5).sum(), s4_sum=np.delete(S4[i], i).sum(), grp_size=line.count(line[i]))
        r = np.flatnonzero(np.isfinite(X[i]))
        D = np.nan_to_num(np.abs(X[:, r] - X[i, r]), nan=np.inf)
        D[i] = np.inf
        n2, n4, n8, n16 = ((D <= t).sum(0) for t in (2, 4, 8, 16))
        f.update(nt2_mean=n2.mean(), nt4_mean=n4.mean(), nt8_mean=n8.mean(), nt16_mean=n16.mean(), nt4_ge1=(n4 >= 1).mean(), nt8_ge1=(n8 >= 1).mean(),
                 nt4_med=np.median(n4), nt8_med=np.median(n8), nt4_max=n4.max(), gap_min=min(np.median(D.min(0)), 999.0))
        v = counts[r[:, None], np.clip(np.round(X[i, r]).astype(int)[:, None] + np.arange(-2, 3), 0, counts.shape[1] - 1)].max(1).astype(float)
        v[v < 1.25] = 0
        c = np.maximum(v, 1.0)
        f.update({f"c_ge{str(t).replace('.', '').rstrip('0')}": (v >= t).mean() for t in (1.25, 1.5, 2.0, 2.5, 3.0)}, c_mean=c.mean(), c_med=np.median(c),
                 c_p75=np.percentile(c, 75), c_p90=np.percentile(c, 90), c_max=c.max(), sur4_ge=(v >= 1.5 + n4).mean(), sur8_ge=(v >= 1.5 + n8).mean(),
                 sur2_ge=(v >= 1.5 + n2).mean(), sur4_mean=(c - 1 - n4).mean(), sur8_mean=(c - 1 - n8).mean(), sur8_ge25=(v >= 2.5 + n8).mean(),
                 sur4_p75=np.percentile(c - 1 - n4, 75))
        contrast, colour = ink_colour(img, np.clip(np.round(q[:, 0]).astype(int), 0, img.shape[1] - 1),
                                      np.clip(np.round(q[:, 1]).astype(int) - top, 0, len(img) - 1))
        ink = contrast >= 40
        kinds = colour_class(colour)[ink]
        m, number = len(kinds), np.bincount(kinds, minlength=8).astype(float)
        share, rgb = number / max(m, 1), np.median(colour[ink] if m >= 5 else colour, 0)
        some = share[share > 0]
        f.update(ink_share=m / len(q), vis=np.median(contrast), **dict(zip(("col_r", "col_g", "col_b", "col_h", "col_s", "col_v"), (*rgb, *hsv(rgb)))),
                 col_dom=number.argmax() if m else -1, col_dom_share=share.max(), col_2nd=np.sort(share)[-2], col_ent=-(some * np.log(some)).sum(),
                 col_n15=(share >= 0.15).sum(), col_chg=(np.diff(kinds) != 0).sum() / max(m - 1, 1), col_chrom=share[:6].sum(),
                 **{f"col_{c}": s for c, s in zip(COLOURS, share)})
        out.append(dict(f, number=number, span=(x05, x95), near=[pieces[j][0] for j in np.flatnonzero(F4[i] >= 0.5)]))
    return out


def find_lanes(spans, W, n_windows):
    """[(first, last column)] of the runs of columns that hold a piece in at least 2 % of the windows"""
    cover = np.zeros(W + 2, int)
    for a, b in spans:
        cover[int(np.clip(np.floor(a), 0, W)):int(np.clip(np.ceil(b), 0, W)) + 1] += 1
    on = np.flatnonzero(cover >= max(1, int(round(0.02 * n_windows))))
    if not len(on):
        return np.array([[0, W]])
    cut = np.flatnonzero(np.diff(on) > 5)
    return np.column_stack([on[np.r_[0, cut + 1]], on[np.r_[cut, len(on) - 1]]])


def well_features(wid, name, curves):
    """one row per piece of the answer; `near`: the curves on the same line"""
    m, images = load_meta().loc[wid], Images(wid, name)
    sampled = [(k, [Sampled([a]) for a in c]) for k, c in enumerate(curves) if c]
    out, ink_columns, seen = [], np.zeros((8, m.W)), 0
    for ya in sorted({window_of(a) * WINDOW for c in curves for a in c}):
        if not 0 <= ya < m.H:
            continue
        top, rect = max(0, ya - 12), np.array([[-1e9, ya, 1e9, ya + WINDOW]])
        img = images.tiff.rows(top, min(m.H, ya + WINDOW + 13))
        sample = img[ya - top:ya - top + WINDOW:8]
        paper = np.median(sample.reshape(-1, 3)[::7], axis=0).astype(np.int16)
        y, x = np.nonzero(np.abs(sample.astype(np.int16) - paper).max(-1) >= 60)
        np.add.at(ink_columns, (colour_class(sample[y, x]), x), 1)
        seen += 1
        pieces = [(k, np.concatenate(p)) for k, s in sampled if (p := [q for a in s if (q := a.clip(rect)) is not None])]
        if pieces:
            out += window_features(ya, pieces, img, top, images.tables[0].counts(ya, ya + WINDOW + 1))
    if not out:
        return pd.DataFrame()
    d = pd.DataFrame(out)
    number, spans, near = np.array(list(d.pop("number"))), d.pop("span"), d.pop("near")
    W, n_w = m.W, d.ya.nunique()
    first, last = find_lanes(spans, W, n_w).T
    inside = (d.x_med.to_numpy()[:, None] >= first) & (d.x_med.to_numpy()[:, None] <= last)
    at = np.where(inside.any(1), inside.argmax(1), np.abs(d.x_med.to_numpy()[:, None] - (first + last) / 2).argmin(1))
    d, width = d.assign(lane=at), np.maximum(last - first, 1).astype(float)
    d = d.assign(lane_x0=first[at] / W, lane_x1=last[at] / W, lane_w=width[at], lane_w_rel=width[at] / W,
                 x_in_lane=np.clip((d.x_med - first[at]) / width[at], -0.5, 1.5), lane_rank=at / max(len(first) - 1, 1), n_lanes=len(first),
                 x_rel=d.x_med / W)
    lane, here = d.groupby("lane"), d.groupby(["lane", "ya"])
    size = here.size()
    g = size.groupby(level=0)
    d["lane_n"] = here.ya.transform("size")
    d = d.join(pd.DataFrame(dict(lane_n_med=g.median(), lane_n_max=g.max(), lane_n_min=g.min(), lane_n_mean=g.mean(), lane_wins=g.size() / n_w,
                                 lane_n_q90=g.quantile(0.9), lane_n_mode=g.agg(lambda s: s.value_counts().index[0]),
                                 lane_mode_share=g.agg(lambda s: s.value_counts().iloc[0] / len(s)))), on="lane")
    d = d.assign(lane_def_med=d.lane_n_med - d.lane_n, lane_def_max=d.lane_n_max - d.lane_n, lane_def_mode=d.lane_n_mode - d.lane_n,
                 lane_more=[(size[k] > v).mean() for k, v in zip(d.lane, d.lane_n)], lane_less=[(size[k] < v).mean() for k, v in zip(d.lane, d.lane_n)])
    has = (d.f4_max >= 0.8).astype(float)
    d = d.assign(lane_sib_share=has.groupby(d.lane).transform("mean"), lane_grp_med=lane.grp_size.transform("median"),
                 lane_grp_max=lane.grp_size.transform("max"))
    d["grp_def_lane_max"] = d.lane_grp_max - d.grp_size
    # colours of the pieces of a lane, and of all ink between its columns
    drawn = np.array([number[at == k].sum(0) for k in range(len(first))])
    drawn /= np.maximum(drawn.sum(1, keepdims=True), 1)
    ink = np.array([ink_columns[:, a:b + 1].sum(1) for a, b in zip(first, last)])
    ink[:, 7] = 0
    shown = ink / np.maximum(ink.sum(1, keepdims=True), 1.0)
    own = d.col_dom.to_numpy().astype(int)
    f = {}
    for i, c in enumerate(COLOURS):
        f[f"lane_{c}"] = drawn[at, i]
        if i < 7:
            f[f"limg_{c}"] = shown[at, i]
    found = {k: set(s[s >= 0]) for k, s in here.col_dom}
    f.update(lane_ncol=(drawn >= 0.03).sum(1)[at], limg_ncol=(shown[:, :7] >= 0.02).sum(1)[at],
             limg_ink=ink.sum(1)[at] / np.maximum(width[at] * max(seen, 1) * (WINDOW / 8), 1.0), own_in_lane=np.where(own >= 0, drawn[at, own], 0.0),
             own_in_limg=np.where((own >= 0) & (own < 7), shown[at, own], 0.0),
             lane_col_missing=[len(set(np.flatnonzero(drawn[k] >= 0.05)) - found[k, ya]) for k, ya in zip(d.lane, d.ya)],
             lane_col_have=[len(found[k, ya]) for k, ya in zip(d.lane, d.ya)], same_col_n=d.groupby(["lane", "ya", "col_dom"]).ya.transform("size"))
    # the same curve in the other windows
    g, n = d.assign(has=has).groupby("curve"), d.groupby("curve").ya.transform("size")
    f["obj_nwin"] = n
    for column, key in (("has", "obj_sib"), ("c_ge15", "obj_c_ge15"), ("sur8_ge", "obj_sur8"), ("col_dom_share", "obj_dom_share"), ("grp_size", "obj_grp"),
                        ("col_chg", "obj_col_chg")):
        f[key] = np.where(n > 1, (g[column].transform("sum") - (has if column == "has" else d[column])) / np.maximum(n - 1, 1), np.nan)
    per_window = d.groupby("ya").size()
    f.update(obj_nwin_rel=n / n_w, win_n_grp=(1.0 / d.grp_size).groupby(d.ya).transform("sum"), well_n_med=per_window.median(), well_n_max=per_window.max(),
             win_def_med=per_window.median() - d.n_win_pc, W=W, Hw=m.H / WINDOW, n_win=n_w, n_obj=len(curves), w_rel=d.ya / WINDOW / max(m.H / WINDOW, 1.0),
             **{c: int(load_families().get(wid) == t) for c, t in IMAGE_TYPES.items()})
    keys = ["ya", "curve", "lane"]
    d = pd.concat([d, pd.DataFrame(f, index=d.index)], axis=1)
    d = pd.concat([d[keys], d.drop(columns=keys).astype(np.float32)], axis=1)
    return pd.concat([d, neighbours(d)], axis=1).assign(pipe_b=float(m.split == "test" or m.part >= "b06"), near=near)


def neighbours(d):
    """the windows above and below, and the colours of the lane"""
    count, curve = d.groupby(["lane", "ya"]).lane_n.first(), d.set_index(["curve", "ya"])[["grp_size", "f4_max", "sur8_mean"]]
    lanes = np.column_stack([count.reindex(list(zip(d.lane, d.ya + s))).to_numpy() for s in (-WINDOW, WINDOW)])
    with warnings.catch_warnings():  # mean of nothing is nan
        warnings.simplefilter("ignore", RuntimeWarning)
        same = np.nanmean([curve.reindex(list(zip(d.curve, d.ya + s))).to_numpy() for s in (-WINDOW, WINDOW)], axis=0)
        f = dict(lane_n_prev=lanes[:, 0], lane_n_next=lanes[:, 1], lane_def_adj=np.nanmean(lanes, 1) - d.lane_n, lane_def_adjmax=np.nanmax(lanes, 1) - d.lane_n,
                 obj_grp_adj=same[:, 0], grp_def_adj=same[:, 0] - d.grp_size, obj_f4_adj=same[:, 1], obj_sur8_adj=same[:, 2])
    own = d.col_dom.to_numpy().astype(int)
    n = pd.DataFrame({c: own == c for c in range(7)}).groupby([d.lane, d.ya]).sum()
    q90, median = (g.reindex(d.lane).to_numpy() for g in (n.groupby(level=0).quantile(0.9), n.groupby(level=0).median()))
    n = n.reindex(list(zip(d.lane, d.ya))).to_numpy()
    for key, v in (("lwn", n), ("lq90", q90)):
        f.update({f"{key}_{c}": v[:, i] for i, c in enumerate(COLOURS[:7])})
    known, i, j = (own >= 0) & (own < 7), np.arange(len(d)), np.clip(own, 0, 6)
    f.update(own_lq90=np.where(known, q90[i, j], np.nan), own_lmed=np.where(known, median[i, j], np.nan), lwn_max=n.max(1),
             lwn_n_at_max=(n == n.max(1, keepdims=True)).sum(1), lwn_classes=(n > 0).sum(1), own_col_def=np.where(known, n.max(1) - n[i, j], np.nan))
    return pd.DataFrame(f, index=d.index).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------- training
def training_rows(task):
    """pieces of the annotated windows with the change of the score when they are doubled: all useful ones, a quarter of the others"""
    wid, name, route = task
    curves = [off_the_border(c) for c in routed_curves(wid, name, "v2", route)]
    annotated, zone = load_annotation(wid)
    annotated, gain, n = [Sampled(c) for c in annotated if c], {}, 0
    for ya, rects in windows(zone):
        G = [g for _, g in clip_all(annotated, rects)]
        n += len(G) > 0
        if G:
            rows = f_rows(curves, G, rects)
            gain.update({(ya, k): score(rows + [r]) - score(rows) for k, r in enumerate(rows) if r is not None})
    d = well_features(wid, name, curves)
    if len(d):
        d = d.assign(id=wid, gain=[gain.get(k, np.nan) for k in zip(d.ya, d.curve)]).dropna(subset="gain")
        useful = d.gain > 1e-9
        d["weight"] = d.gain.abs() / max(n, 1) * 100 * np.where(useful, 1, 4)
        d = d[useful | np.array([zlib.crc32(f"{wid}_{ya}_{k}".encode()) % 4 == 0 for ya, k in zip(d.ya, d.curve)], bool)]
    return d


def fit():
    routes = {name: load_route(f"{name}_v2") for name in FOLDS}
    d = pd.concat(run_pool(training_rows, sorted((wid, name, routes[name].get(wid, {})) for name in FOLDS for wid in well_ids(name))), ignore_index=True)
    columns = [c for c in d.columns if c not in [*KEYS, "lane"]]
    m = LGBMClassifier(n_estimators=300, learning_rate=0.06, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                       reg_lambda=1.0, max_bin=127, deterministic=True, force_col_wise=True, verbose=-1, n_jobs=8, random_state=7)
    save_pickle("models/copies.pkl", dict(model=m.fit(d[columns].to_numpy(np.float32), d.gain > 1e-9, sample_weight=d.weight), features=columns))


# ---------------------------------------------------------------------------------------------------------- application
def well(task, name):
    wid, cell, route, drops = task
    curves, model = parse_curves(cell), load_model("copies")
    d = well_features(wid, name, curves)
    if not len(d):
        return cell
    d["p"] = model["model"].predict_proba(d[model["features"]].to_numpy(np.float32))[:, 1]
    sources, chosen = load_sources(name, wid), {}
    for ya, g in d.groupby("ya"):
        removed, rect = [], np.array([[-1e9, ya, 1e9, ya + WINDOW]])
        if drops.get(ya):  # no copy of a line from which the removal of repeated curves has just taken one
            w = RoutedWindow(sources[ya], ya, route)
            removed = [p for s, i in (w.chosen[j] for j in drops[ya]) if (p := Sampled(simplified(sources[ya][s][i])).clip(rect)) is not None]
        taken = set()
        for k, near in g[g.p >= 0.75].sort_values(["p", "curve"], ascending=[False, True])[["curve", "near"]].itertuples(index=False):
            if removed and f_matrix([Sampled(curves[k]).clip(rect)], removed).max() >= 0.5 or taken & set(near):
                continue
            taken.add(k)
            chosen.setdefault(k, []).append(ya)
    return curves_to_json(curves + [[a for a in curves[k] if window_of(a) * WINDOW in chosen[k]] for k in sorted(chosen)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fit", "test", "b12"])
    name = ap.parse_args().what
    if name == "fit":
        return fit()
    cells, route = read_answers(f"{WORK}/answers/{name}/seams.csv.zip"), load_route(f"{name}_v2")
    drops = load_pickle(f"dedup/{name}_v2_drops.pkl")
    out = run_pool(partial(well, name=name), [(wid, cell, route.get(wid, {}), drops[wid]) for wid, cell in cells.items()])
    write_answers(f"{WORK}/answers/{name}/copies.csv.zip", dict(zip(cells, out)))


if __name__ == "__main__":
    main()
