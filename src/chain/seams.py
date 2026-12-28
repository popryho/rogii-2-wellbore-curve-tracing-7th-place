"""Pieces that the answer lacks although something points at them. Every candidate that the answer covers by less than a fifth is looked at:
  core  group of the ink map that touches the border of its window where a curve of the next window ends
  a     group near the end of another curve               b  other group with a high probability
  c     curve of the decoder or of the tracer

python -m chain.seams fit         ->   models/seams.pkl   from the plain routed curves of the folds
python -m chain.seams test|b12    ->   answers/SET/seams.csv.zip"""
import argparse
from functools import lru_cache, partial

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from chain.lines import dense, length, off_the_border
from common import (
    FOLDS,
    WORK,
    curves_to_json,
    load_annotation,
    load_families,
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
from dedup.windows import routed_curves
from maps import Images, ink_colour
from matching import WINDOW, Sampled, clip_all, f_rows, score, share_near, windows
from pieces.extract import simplified
from pieces.groups import CONTEXT, FEATURES
from router.route import load_route
from router.tracks import IMAGE_TYPES

LEAST = dict(core=0.5, a=0.45, b=0.4, c=0.55)  # smallest probability of a piece that is added
END = ["touch", "dx", "dy", "cont", "f_rows", "f_len", "fin_this_side", "n_ends30", "slope_c", "slope_f", "dslope", "dcol", "chroma_c", "vis_c",
       "vis_f", "ink_c", "ink_f", "demb"]
BEST = ["dx", "dy", "dcol", "demb", "dslope", "fin_this_side", "f_rows", "f_len", "n_ends30", "vis_f", "ink_f"]
BEST_GAP = ["dx", "dy", "dcol", "demb", "dslope", "fin_this_side", "f_len"]
NEXT = ["adj_p", "adj_kept", "adj_L", "adj_share", "adj_n"]
OVER = ["ov_share", "ov_p", "ov_kept", "ov_short"]
KEYS = ["id", "ya", "pools", "gain", "weight"]


def slope(pts):
    return float(np.polyfit(pts[:, 1], pts[:, 0], 1)[0]) if len(pts) >= 5 and np.ptp(pts[:, 1]) >= 4 else np.nan


class Lines(Images):
    """compares the end of a candidate with the ends of the curves of the answer"""

    def __init__(self, wid, name, curves):
        super().__init__(wid, name)
        self.parts = [(a, a[:, 1].mean()) for c in curves for a in c]
        self.around = lru_cache(100)(self._around)

    def _around(self, row):
        a, b = max(0, row - 64), min(self.m.H, row + 65)
        return a, self.tiff.rows(a, b), np.asarray(self.prob[a:b]), self.tables[0].embeddings(a, b)

    def look(self, pts, row):
        """colour, contrast, share of ink and embedding of a line near a row"""
        if len(pts) < 3 or not 0 <= row < self.m.H:
            return None
        a, img, prob, emb = self.around(row)
        x, y = np.clip(np.round(pts[:, 0]).astype(int), 0, self.m.W - 1), np.clip(np.round(pts[:, 1]).astype(int) - a, 0, len(prob) - 1)
        contrast, colour = ink_colour(img, x, y)
        ink, xs = contrast >= 40, np.clip(x[:, None] + np.arange(-2, 3), 0, self.m.W - 1)
        x = xs[np.arange(len(x)), prob[y[:, None], xs].argmax(1)]
        e = emb[y, x].astype(np.float32)
        e = e[np.abs(e).sum(1) > 0]
        return (np.median(colour[ink] if ink.sum() >= 3 else colour, 0), float(np.median(contrast)), float((prob[y, x] >= 128).mean()),
                e.mean(0) / self.tables[0].scale if len(e) >= 3 else None)

    def end(self, pts, side, border):
        """features of the upper (side 1) or lower end (-1) at a border of the window, or in the open (border None) with gaps of up to
        60 rows; and the part of the answer that continues the candidate"""
        f, y = dict.fromkeys(END, np.nan), pts[:, 1].min() if side > 0 else pts[:, 1].max()
        line = round(y / WINDOW) * WINDOW
        at_border = 0 < line < self.m.H and abs(y - line) <= 3
        if border is None and at_border or border is not None and not (at_border and line == border):
            return (f if border is None else dict(f, touch=0)), None
        at, reach = (y, 60) if border is None else (border, 10)
        x = float(pts[np.abs(pts[:, 1] - y) <= 2, 0].mean())
        beyond = [(a, e) for a, mid in self.parts if (mid - at) * side < 0 for e in (a[0], a[-1]) if -10 <= (at - e[1]) * side <= reach]
        f.update(touch=1, cont=0)
        if not beyond:
            return f, None
        part, (xe, ye) = min(beyond, key=lambda t: abs(t[1][0] - x))
        dy, to = (at - ye) * side, ye if border is None else border
        f.update(dx=abs(xe - x), dy=dy if border is None else abs(dy), cont=int(abs(xe - x) <= 12), f_rows=np.ptp(part[:, 1]), f_len=length([part]),
                 fin_this_side=int(any(abs(e[1] - to) <= reach and abs(e[0] - xe) <= 12 for a, mid in self.parts
                                       if (mid - at) * side > 0 and a is not part for e in (a[0], a[-1]))),
                 n_ends30=sum(abs(e[0] - x) <= 30 for _, e in beyond))
        c, d = pts[np.abs(pts[:, 1] - at) <= 60], dense(part)
        d = d[np.abs(d[:, 1] - to) <= 60]
        f.update(slope_c=slope(c), slope_f=slope(d))
        f["dslope"] = abs(f["slope_c"] - f["slope_f"])
        c, d = self.look(c, round(at)), self.look(d, round(to))
        if c and d:
            f.update(dcol=np.abs(c[0] - d[0]).max(), chroma_c=np.ptp(c[0]), vis_c=c[1], vis_f=d[1], ink_c=c[2], ink_f=d[2])
            f["demb"] = float(np.linalg.norm(c[3] - d[3])) if c[3] is not None and d[3] is not None else np.nan
        return f, part


def candidates(wid, name, version, curves, only=None):
    """{ya: [candidate]}: its parts, features f, pools it belongs to, and `over`, the other candidates on the same line"""
    lines, final, out = Lines(wid, name, curves), [Sampled(c) for c in curves if c], {}
    groups = {ya: w["groups"] for ya, w in load_pickle(f"pieces/{name}/{wid}.pkl").items()}
    sources = load_sources(name, wid, version) if version == "v2" else {}
    types = {c: int(load_families().get(wid) == f) for c, f in IMAGE_TYPES.items()}

    @lru_cache(3)
    def trees(ya):
        return [(cKDTree(Sampled(g["parts"]).pts), g) for g in groups.get(ya, []) if g["parts"]]

    def lies_on(pts, trees):
        """share, probability, whether kept, group with the largest share of the points, number of groups with at least a half"""
        shares = [(share_near(pts, t), g) for t, g in trees] if len(pts) else []
        s, g = max(shares, key=lambda q: q[0], default=(0.0, None))
        return s, g["p"] if s >= 0.5 else np.nan, int(g["status"] == "kept") if s >= 0.5 else np.nan, g, sum(q >= 0.5 for q, _ in shares)

    for ya in groups if only is None else only:
        rect = np.array([[-1e9, ya, 1e9, ya + WINDOW]])
        here = [p for _, p in clip_all(final, rect)]
        tree, found, seen, n = cKDTree(np.concatenate(here)) if here else None, [], [], 0
        for source in "GDT" if sources else "G":
            for g in groups.get(ya, []) if source == "G" else [dict(parts=simplified(c)) for c in sources[ya][source]]:
                line = Sampled(g["parts"]) if g["parts"] else None
                pts = line.clip(rect) if line else None
                if pts is None:
                    continue
                covered = share_near(pts, tree) if tree else 0.0
                n += source == "G" or covered < 0.2
                if source == "G":
                    seen.append((cKDTree(line.pts), g))
                if covered < 0.2:
                    found.append(dict(g, source=source, line=line.pts, pts=pts, tree=cKDTree(pts), covered=covered))
        top = max(0, ya - 3)
        ink = maximum_filter(np.asarray(lines.prob[top:ya + WINDOW + 4]), size=5) if found else None
        for i, g in enumerate(found):
            G, pts = g["source"] == "G", g["pts"]
            v = ink[np.clip(np.round(pts[:, 1]).astype(int) - top, 0, len(ink) - 1), np.clip(np.round(pts[:, 0]).astype(int), 0, ink.shape[1] - 1)]
            ends, parts = zip(*[lines.end(g["line"], side, border) for side, border in ((1, ya), (-1, ya + WINDOW))])
            gaps = [lines.end(g["line"], side, None)[0] for side in (1, -1)]
            best, gap = (min([k for k in (0, 1) if e[k]["cont"] == 1], key=lambda k: e[k]["dx"], default=None) for e in (ends, gaps))
            f = dict(p=g.get("p", np.nan), L=g["length"] if G else length(g["parts"]), k=g.get("k", np.nan), rows=np.ptp(g["line"][:, 1]),
                     n_pts=len(pts), fcov=g["covered"], fcov8=share_near(pts, tree, 8 + 1e-9) if tree else 0.0, pm_med=np.median(v),
                     pm_ge128=(v >= 128).mean(), n_fin=len(here), n_comp=n, cont_any=int(best is not None),
                     cont_both=int(all(e["cont"] == 1 for e in ends)))
            f.update({f"g_{c}": g["f"][c] if G else np.nan for c in FEATURES + CONTEXT})
            f.update({f"{s}_{c}": v for s, e in zip("tb", ends) for c, v in e.items()})
            f.update({f"st_{s}": int(g.get("status") == s) for s in ("kept", "dropped", "short")})
            f.update({f"c_{c}": np.nan if best is None else ends[best][c] for c in BEST}, n_pool_win=0, rank_p_win=np.nan,
                     **dict.fromkeys(NEXT, np.nan))
            if G and best is not None:  # the group of the next window under the curve that continues the candidate
                border = ya + best * WINDOW
                q = dense(parts[best])
                s, p, kept, h, count = lies_on(q[np.abs(q[:, 1] - border) <= 60], trees(ya + (2 * best - 1) * WINDOW))
                f.update(zip(NEXT, (p, kept, h["length"] if s >= 0.5 else np.nan, s, count)))
            f.update(types)
            f.update({f"{s}_{c}": v for s, e in zip(("gt", "gb"), gaps) for c, v in e.items() if c != "chroma_c"})
            g["over"] = [j for j, h in enumerate(found) if j != i and max(share_near(pts, h["tree"]), share_near(h["pts"], g["tree"])) >= 0.5]
            f.update({f"c2_{c}": np.nan if gap is None else gaps[gap][c] for c in BEST_GAP}, gap_cont=int(gap is not None), n_ovl=len(g["over"]),
                     **{f"is_{s}": int(g["source"] == s) for s in "GDT"}, **dict.fromkeys(OVER, np.nan))
            if not G:  # the group of the ink map on which most of the curve lies
                s, p, kept, h, _ = lies_on(pts, seen)
                f.update(zip(OVER, (s, p, kept, int(h["status"] == "short") if s >= 0.5 else np.nan)))
            g["f"], g["pools"] = f, ["c"] if not G else ["core"] if best is not None else ["a"] * (gap is not None) + ["b"] * (g["status"] == "kept")
        for source in "GDT":
            pool = [g["f"] for g in found if g["source"] == source and g["f"]["cont_any"]]
            for f, r in zip(pool, pd.Series([f["p"] for f in pool], dtype=float).rank(ascending=False)):
                f.update(n_pool_win=len(pool), rank_p_win=r)
        out[ya] = found
    return out


# ------------------------------------------------------------------------------------------------------------- training
def training_rows(task):
    """the candidates in the annotated windows of a well with the change of the score when they are added"""
    wid, name, version, route = task
    curves = routed_curves(wid, name, version, route)
    annotated, zone = load_annotation(wid)
    annotated = [Sampled(c) for c in annotated if c]
    scored = {ya: (G, rects) for ya, rects in windows(zone) if (G := [g for _, g in clip_all(annotated, rects)])}
    out = []
    for ya, found in candidates(wid, name, version, curves, scored).items():
        G, rects = scored[ya]
        base, found = f_rows(curves, G, rects), [g for g in found if g["pools"]]
        for g, row in zip(found, f_rows([g["parts"] for g in found], G, rects)):
            if row is not None:
                gain = score(base + [row]) - score(base)
                out.append(dict(g["f"], id=wid, ya=ya, pools=g["pools"], gain=gain, weight=abs(gain) / len(scored) * 100))
    return pd.DataFrame(out)


def fit():
    """core from the first routes of 2,000 wells, a, b and c from the second routes of all wells, each together with the core candidates"""
    wells = sorted((wid, name) for name in FOLDS for wid in well_ids(name))
    some = [wells[i] for i in np.unique(np.round(np.linspace(0, len(wells) - 1, 2000)).astype(int))]
    tables, models = {}, {}
    for version, chosen in (("v1", some), ("v2", wells)):
        routes = {name: load_route(f"{name}_{version}") for name in FOLDS}
        rows = run_pool(training_rows, [(wid, name, version, routes[name].get(wid, {})) for wid, name in chosen])
        tables[version] = pd.concat(rows, ignore_index=True)
    for pool, least in LEAST.items():
        d = tables["v1" if pool == "core" else "v2"]
        columns = [c for c in d.columns if c not in KEYS]
        if pool == "core":
            columns = columns[:columns.index("gt_touch")]
        d = d[[pool in p or "core" in p for p in d.pools]]
        m = LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, reg_lambda=1.0, deterministic=True, force_col_wise=True, verbose=-1, n_jobs=8, random_state=0)
        models[pool] = dict(model=m.fit(d[columns].to_numpy(float), d.gain > 1e-9, sample_weight=d.weight), features=columns, p_min=least)
    save_pickle("models/seams.pkl", models)


# ---------------------------------------------------------------------------------------------------------- application
def well(task, name):
    wid, cell = task
    curves, new = parse_curves(cell), {}
    found = candidates(wid, name, "v2", curves)
    every = [(ya, i, g) for ya, gs in found.items() for i, g in enumerate(gs)]
    sure = {}
    for rank, (pool, m) in enumerate(load_model("seams").items()):
        here = [c for c in every if pool in c[2]["pools"]]
        if here:
            p = m["model"].predict_proba(pd.DataFrame([g["f"] for *_, g in here])[m["features"]].to_numpy(float))[:, 1]
            for (ya, i, _), q in zip(here, p):
                if q >= m["p_min"]:
                    sure.setdefault(ya, []).append((rank, -q, i))
    for ya, picks in sorted(sure.items()):  # core first, then a, b, c; the surest first; none on a line that is already chosen
        chosen = {}
        for rank, _, i in sorted(picks):
            if i not in chosen and not any(j in chosen for j in found[ya][i]["over"]):
                chosen[i] = rank
        for k, i in enumerate(sorted(chosen, key=lambda i: (chosen[i], i))):
            new.setdefault(k, []).extend(found[ya][i]["parts"])
    return curves_to_json([off_the_border(c) for c in curves + list(new.values())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fit", "test", "b12"])
    name = ap.parse_args().what
    if name == "fit":
        return fit()
    cells = read_answers(f"{WORK}/answers/{name}/lines.csv.zip")
    out = run_pool(partial(well, name=name), list(cells.items()))
    write_answers(f"{WORK}/answers/{name}/seams.csv.zip", dict(zip(cells, out)))


if __name__ == "__main__":
    main()
