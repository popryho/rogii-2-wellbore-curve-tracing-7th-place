"""Connectors: a curve that leaves its track at a vertical line of the grid goes on at the line on the other side of the track. The annotated curve
has a horizontal line between the two places, the image shows nothing there. A place where a curve meets a line, and ink that begins in the same
row at a line on the other side, make a candidate; a gradient boosting model decides with 78 numbers.

    python -m redraw.connectors   ->   models/connectors.pkl   five models that do not see a fifth of the wells each, and one of all wells"""
from functools import lru_cache

import cv2
import numpy as np
from lightgbm import LGBMClassifier
from scipy.spatial import cKDTree

from chain.lines import extent
from common import FOLDS, WORK, TiffRows, fifth, load_annotation, load_families, load_meta, load_model, run_pool, save_pickle, well_ids
from dedup.windows import routed_curves
from matching import REACH, WINDOW, Sampled, assign, clip_all, f_matrix, windows
from router.route import load_route

BAND, INK = 512, 40  # rows of a band; difference to the background in one of the three colours
BEYOND = 20  # a curve that goes this far across a line does not end there
LEAST = 0.10  # probability
FAMILIES = ["rgb_render_color", "bw_scan", "pal24_scan", "rgb_render_mono", "rgb_noisy", "pal_scanB", "pal_other", "gray"]
SETTINGS = dict(objective="binary", n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=1.0, deterministic=True, force_col_wise=True, seed=0, n_jobs=12, verbose=-1)


def runs(on):
    """first place and last place + 1 of the runs of ones"""
    e = np.diff(np.r_[0, on.astype(np.int8), 0])
    return np.column_stack([np.flatnonzero(e == 1), np.flatnonzero(e == -1)])


def spread(on, r):
    """the runs of ones made longer by r places on both sides"""
    out = on.copy()
    for i in range(1, r + 1):
        out[i:] |= on[:-i]
        out[:-i] |= on[i:]
    return out


def bridge(ink, first, last):
    """replaces the columns of a line by the ink that goes on on its other side, with a slope of at most one"""
    n = ink.shape[1]
    first, last = max(first, 0), min(last, n - 1)
    if first <= last:
        a, b = (ink[:, c].copy() if 0 <= c < n else np.zeros(len(ink), bool) for c in (first - 1, last + 1))
        ink[:, first:last + 1] = (a & spread(b, last - first + 2) | b & spread(a, last - first + 2))[:, None]


class Page:
    """
    The vertical lines of an image, found in bands of 512 rows; both borders of the image count as lines.
    lines[b], number[b]    rows (first column, last column, share of rows with ink, with dark ink) and the numbers of the lines of a band
    beside[number, s]      is there ink on the left (s = 0) or right (s = 1) side of the line, for every row
    usage[number]          how often curves cross the line, how often they end at it, on one side, and the share of bands with the line
    """

    def __init__(self, path):
        self.tiff = TiffRows(path)
        self.H, self.W = self.tiff.H, self.tiff.W
        self.band = lru_cache(6)(lambda b: self.tiff.rows(b * BAND, min(self.H, (b + 1) * BAND)))
        self.background, self.lines, sides = [], [], []
        for b in range(-(-self.H // BAND)):
            rgb = self.band(b)
            some = rgb[::3, ::5].reshape(-1, 3).astype(np.int32)
            key = some[:, 0] >> 3 << 10 | some[:, 1] >> 3 << 5 | some[:, 2] >> 3
            self.background.append(some[key == np.bincount(key).argmax()].mean(0).astype(np.int16))
            ink = np.abs(rgb.astype(np.int16) - self.background[-1]).max(-1) > INK
            share, dark = ink.mean(0), (rgb.max(-1) < 110).mean(0)
            self.lines.append(np.array([(-1, -1, 1, 0), *((i, j - 1, share[i:j].max(), dark[i:j].max()) for i, j in runs(share >= 0.85) if j - i <= 14),
                                        (self.W, self.W, 1, 0)], float))
            sides.append([(ink[:, max(0, x0 - 7):x0 - 1 if x0 > 2 else 0].any(1), ink[:, x1 + 2:x1 + 8].any(1))
                          for x0, x1 in self.lines[-1][:, :2].astype(int)])
        middle = np.concatenate([L[:, :2].mean(1) for L in self.lines])
        order, number = np.argsort(middle, kind="stable"), np.zeros(len(middle), int)
        number[order] = np.cumsum(np.r_[0, np.diff(middle[order]) > 3])
        self.number = np.split(number, np.cumsum([len(L) for L in self.lines])[:-1])
        self.beside, count = np.zeros((number.max() + 1, 2, self.H), bool), np.zeros((number.max() + 1, 5))
        for b, band in enumerate(sides):
            for g, (left, right) in reversed(list(zip(self.number[b], band))):
                self.beside[g, :, b * BAND:b * BAND + len(left)] = left, right
                both = spread(left, 2) & spread(right, 2)
                count[g] += (left & ~both).sum(), (right & ~both).sum(), (left & right).sum(), len(left), 1
        left, right, both, rows, bands = count.T
        self.usage = np.column_stack([both / np.maximum(left + right + both, 1), (left + right) / np.maximum(rows, 1),
                                      np.abs(left - right) / np.maximum(left + right, 1), bands / len(sides)])

    def rows(self, y0, y1):
        """first row, and the image from there to row y1"""
        y0, y1 = max(0, y0), max(0, min(self.H, y1))
        parts = [self.band(b)[max(y0 - b * BAND, 0):y1 - b * BAND] for b in range(y0 // BAND, (y1 - 1) // BAND + 1)] if y1 > y0 else []
        return y0, np.concatenate(parts) if parts else np.zeros((0, self.W, 3), np.uint8)

    def ink(self, rgb, y):
        return np.abs(rgb.astype(np.int16) - self.background[min(max(y // BAND, 0), len(self.background) - 1)]).max(-1) > INK

    def opening(self, x, y, step, width):
        """ink and colours next to column x, in the direction step, 16 rows around row y; without the lines of the grid"""
        c = np.arange(x, min(self.W, x + width)) if step > 0 else np.arange(max(0, x - width + 1), x + 1)
        top, rgb = self.rows(y - 16, y + 17)
        if len(c) < 8:
            return None
        rgb = rgb[:, c]
        ink = self.ink(rgb, y)
        for first, last in self.lines[y // BAND][1:-1, :2].astype(int) - c[0]:
            if last >= 0 and first < len(c):
                bridge(ink, first, last)
        for first, end in runs(ink.mean(1) >= 0.9) if len(c) >= 60 else ():
            if end - first <= 8:
                bridge(ink.T, first, end - 1)
        return top, c[::step], np.ascontiguousarray(ink[:, ::step]), rgb[:, ::step]


class Outline:
    """smallest and largest column of a curve in every row, for all parts and for each"""

    def __init__(self, parts):
        self.parts = [extent(a) for a in parts]
        self.first, self.end = min(y0 for y0, *_ in self.parts), max(y0 + len(lo) for y0, lo, _ in self.parts)
        self.lo, self.hi = np.full(self.end - self.first, np.inf), np.full(self.end - self.first, -np.inf)
        for y0, lo, hi in self.parts:
            i = slice(y0 - self.first, y0 - self.first + len(lo))
            self.lo[i], self.hi[i] = np.minimum(self.lo[i], lo), np.maximum(self.hi[i], hi)

    def rows(self, y0, y1):
        out = np.full((2, y1 - y0), np.inf)
        a, b = max(y0, self.first), min(y1, self.end)
        if a < b:
            out[:, a - y0:b - y0] = self.lo[a - self.first:b - self.first], -self.hi[a - self.first:b - self.first]
        return out[0], -out[1]


def meetings(page, outline):
    """places where a curve touches a line without crossing it. side: -1 the curve lies on the left of the line, 1 on the right;
    down: 1 it leaves here on the way down, -1 on the way up"""
    for part, (y0, lo, hi) in enumerate(outline.parts):
        near, found = np.full(len(lo), 5.0), {}
        near[:3] = near[-3:] = 10.0
        for b in range(max(y0, 0) // BAND, min((y0 + len(lo) - 1) // BAND, len(page.lines) - 1) + 1):
            L, i = page.lines[b], slice(max(b * BAND - y0, 0), (b + 1) * BAND - y0)
            for side, v, first, last in (-1, hi, L[:, 0], L[:, 1]), (1, -lo, -L[:, 1], -L[:, 0]):  # both cases as "the curve lies left"
                on = (v[i, None] >= first - near[i, None]) & (v[i, None] <= last + BEYOND)
                for j in np.flatnonzero(on.any(0)):
                    found.setdefault((page.number[b][j], side), (v, first[j], last[j], L[j], []))[-1].append(np.flatnonzero(on[:, j]) + i.start)
        for (g, side), (v, first, last, line, rows) in found.items():
            rows = np.unique(np.concatenate(rows))
            for r in np.split(rows, np.flatnonzero(np.diff(rows) > 3) + 1):
                before, here, after = (u[np.isfinite(u)] for u in (v[max(r[0] - 6, 0):r[0]], v[r[0]:r[-1] + 1], v[r[-1] + 1:r[-1] + 7]))
                if max((u.max() for u in (before, here, after) if len(u))) > last + BEYOND:
                    continue
                gap = np.maximum(np.maximum(first - v[r[0]:r[-1] + 1], v[r[0]:r[-1] + 1] - last), 0)
                at = np.flatnonzero(gap <= 1.5) if (gap <= 1.5).any() else [gap.argmin()]
                for down, there, other, i in (1, before, after, at[0]), (-1, after, before, at[-1]):
                    if len(there):
                        kind = 0 if len(other) else 1 if down > 0 else 2
                        yield dict(part=part, line=line, g=g, side=side, down=down, y=int(y0 + r[0] + i),
                                   numbers=[kind, r[-1] - r[0] + 1, at[-1] - at[0], gap.min()])


def colour(pixels):
    """median of red, green, blue, their range and their maximum"""
    if len(pixels) < 3:
        return [-1.0] * 5
    c = np.median(pixels.astype(np.float32), axis=0)
    return [*c, np.ptp(c), c.max()]


def curve_colour(page, outline, e):
    """colour of a curve in the rows before it meets the line"""
    y0, lo, hi = outline.parts[e["part"]]
    a, b = (e["y"] - 16, e["y"] - 2) if e["down"] > 0 else (e["y"] + 3, e["y"] + 17)
    a, rgb = page.rows(max(a, y0), min(b, y0 + len(lo)))
    x = (hi if e["side"] < 0 else lo)[a - y0:a - y0 + len(rgb)]
    ok = np.isfinite(x)
    pixels = [rgb[ok, np.clip(np.round(x[ok]).astype(int) + i, 0, page.W - 1)] for i in (-1, 0, 1)]
    return colour(np.concatenate([p[page.ink(p, a)] for p in pixels]))


def blobs(ink, size):
    """connected ink that touches the first columns; r: the row in which it leaves them, seen from above (0) and from below (1)"""
    wide = cv2.dilate(ink.astype(np.uint8), np.ones((size, size), np.uint8))
    label = cv2.connectedComponents(wide, connectivity=8)[1]
    inside, out = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3), []
    for i in np.unique(label[:, :6][ink[:, :6]]):
        blob = (label == i) & ink
        rows, columns = np.flatnonzero(blob.any(1)), np.flatnonzero(blob.any(0))
        contact = blob[:, :2].any(1) if blob[:, :2].any() else blob[:, :6].any(1)
        at, thick = runs(contact), min(9.0, max(1.0, 2.0 * float(inside[blob].max()) - 1.0))
        r = [(at[0, 0] + at[0, 1] - 1) / 2, (at[-1, 0] + at[-1, 1] - 1) / 2]
        if len(at) == 1:
            half = min(thick, 5.0, at[0, 1] - at[0, 0]) / 2
            if at[0, 0] + half - 0.5 <= at[0, 1] - 1 - half + 0.5:
                r = [at[0, 0] + half - 0.5, at[0, 1] - 1 - half + 0.5]
        whole = label == i
        out.append(dict(blob=blob, r=r, top=rows[0], bottom=rows[-1], thick=thick, width=columns[-1] + 1, runs=len(at), contact=contact.sum(),
                        cut=[whole[0].any(), whole[-1].any()], far=whole[:, -1].any()))
    return out


def track_lines(page, outline, e):
    """lines on the other side of the track, the nearest first, and the first column of the track at each of them"""
    L, (lo, hi) = page.lines[e["y"] // BAND], outline.rows(e["y"] - 800, e["y"] + 801)
    if e["side"] < 0:
        room, width, x = lo.min() - L[:, 1], e["line"][0] - L[:, 1], L[:, 1] + 1
    else:
        room, width, x = L[:, 0] - hi.max(), L[:, 0] - e["line"][1], L[:, 0] - 1
    j = np.flatnonzero((room >= -6) & (width >= 80) & (width <= 1700))
    j = j[np.argsort(width[j], kind="stable")]
    return [(rank, i, int(x[i]), room[i], len(j)) for rank, i in enumerate(j[:9])]


def across(page, prob, outlines, k, e):
    """the candidates of one meeting"""
    own, y, down, step, line, colours = outlines[k], e["y"], e["down"], -e["side"], e["line"], None
    b, xa = y // BAND, int(line[0] - 1 if step > 0 else line[1] + 1)
    lo, hi = own.rows(y - 8, y + 9)
    away = np.where(np.isfinite(lo), np.maximum(line[0] - hi if step > 0 else lo - line[1], 0), 999)
    away = [away[8 + i * down] for i in (-2, -4, -8, 3, 6)]
    for rank, j, xb, room, n in track_lines(page, own, e):
        g, target, width = page.number[b][j], page.lines[b][j], abs(xa - xb)
        inner, outer = page.beside[g][::-step][:, max(y - 5, 0):y + 6]
        if not (inner & ~spread(outer, 2)).any() or (opening := page.opening(xb, y, step, int(min(0.75 * width, 500)))) is None:
            continue
        top, columns, ink, rgb = opening
        found = {}
        for size in (3, 5) if ink[:, :6].any() else ():
            here = blobs(ink, size)
            for q in here:
                r = float(q["r"][0 if down > 0 else 1] + top)
                row = int(round(r + (-0.5 if down > 0 else 1.5)))
                if abs(r - y) > 5 or q["blob"].sum() < 3 or page.beside[g, 0 if step > 0 else 1, max(row - 2, 0):row + 3].any():
                    continue
                if int(round(r)) in found:
                    found[int(round(r))][3][1] = 1
                else:
                    found[int(round(r))] = q, r, row, [size, 0, len(here)]
        if not found:
            continue
        colours = colours or curve_colour(page, own, e)
        x0, x1 = max(0, min(xa, xb)), min(page.W, max(xa, xb) + 1)
        free = np.ones(x1 - x0, bool)  # columns of the track without lines and without the new piece
        for first, last in page.lines[b][:, :2].astype(int) - x0:
            free[max(0, first - 1):max(0, last + 2)] = False
        free[slice(0, 8) if step > 0 else slice(max(0, len(free) - 8), None)] = False
        for q, r, row, sizes in found.values():
            lo, hi = own.rows(row - 2, row + 3)
            along = np.where(np.isfinite(lo), hi - lo, 0).max() / max(width, 1)
            if along >= 0.6:  # the curve has this line already
                continue
            blob, i = q["blob"], int(round(r)) - top
            reach = []
            for m in (2, 4, 8):
                c = np.flatnonzero((blob[max(0, i):i + m + 1] if down > 0 else blob[max(0, i - m):i + 1]).any(0))
                reach.append(c[-1] + 1 if len(c) else 0)
            edge = ink[:, :3].any(1)
            edge[max(0, q["top"] - 2):q["bottom"] + 3] = False
            p = prob[top:top + len(ink), columns][blob]
            left, right = (xb, xb + q["width"]) if step > 0 else (xb - q["width"], xb)
            a = row if down > 0 else row - 8
            follow = {}
            for c, o in enumerate(outlines):
                if o.first < a + 9 and o.end > a:
                    lo, hi = o.rows(a, a + 9)
                    follow[c] = ((lo >= left - 3) & (lo <= right + 3) | (hi >= left - 3) & (hi <= right + 3)).mean()
            _, strip = page.rows(row - 1, row + 2)
            dark = page.ink(strip[:, x0:x1], row).any(0)[free].mean() if len(strip) and free.any() else -1
            inked = prob[max(0, row - 1):row + 2, x0:x1].max(0)[free].mean() if len(strip) and free.any() else -1
            yield dict(k=k, g=e["g"], side=e["side"], to=g, down=down, row=row, off=abs(r - y), x0=xa, x1=xb, numbers=[
                *sizes, e["side"], down, rank, r - y, width, width / page.W, *e["numbers"], line[1] - line[0] + 1, *line[2:], *page.usage[e["g"]],
                target[1] - target[0] + 1, *target[2:], *page.usage[g], room, n, *colours, q["width"], blob.sum(), q["thick"], q["runs"], q["contact"],
                q["far"], q["cut"][1 if down > 0 else 0], q["cut"][0 if down > 0 else 1], q["bottom"] - q["top"] + 1,
                q["r"][0] - q["top"] if down > 0 else q["bottom"] - q["r"][1], edge.sum(), *away, *reach,
                *(v - w if v < 900 else 999 for v, w in zip(away[1:3], reach[1:])), *colour(rgb[blob]), p.mean(), (p >= 128).mean(), (p >= 32).mean(),
                along, follow.pop(k, 0), max(follow.values(), default=0), dark, inked])


def candidates(page, prob, curves, family):
    """list of candidates and the matrix of their 78 numbers"""
    numbers = [k for k, parts in enumerate(curves) if parts]
    outlines = [Outline(curves[k]) for k in numbers]
    places = sorted(((i, e) for i, o in enumerate(outlines) for e in meetings(page, o) if 0 <= e["y"] < page.H), key=lambda t: t[1]["y"])
    best = {}
    for i, e in places:
        for c in across(page, prob, outlines, i, e):
            key = c["k"], c["to"], c["down"], c["row"]
            if key not in best or c["off"] < best[key]["off"]:
                best[key] = c
    best, groups, repeats = list(best.values()), {}, {}
    for c in best:
        groups.setdefault((c["k"], c["g"], c["side"], c["to"]), []).append(c)
    for (_, *pair), group in groups.items():
        often = len({c["row"] for c in group if c["off"] <= 3})
        repeats[tuple(pair)] = repeats.get(tuple(pair), 0) + often
        for c in group:
            ways = [np.sort([c["down"] * o["row"] for o in group if o["down"] == s * c["down"]]) for s in (-1, 1)]
            back, again = ways[0][ways[0] >= c["down"] * c["row"] - 2], ways[1][ways[1] >= c["down"] * c["row"] + 1]
            back, again = (v[0] - c["down"] * c["row"] if len(v) else none for v, none in ((back, -1), (again, 1e9)))
            c["numbers"] += [back, back >= 0 and again > back, len(group), often]
    for c in best:
        f = c["numbers"]
        f += [repeats[c["g"], c["side"], c["to"]], FAMILIES.index(family) if family in FAMILIES else -1,
              np.abs(np.subtract(f[55:58], f[29:32])).max() if f[55] >= 0 and f[29] >= 0 else -1, abs(f[6]), f[34] / max(f[7], 1), np.log1p(len(best))]
        c["k"] = numbers[c["k"]]
    return best, np.array([c["numbers"] for c in best], np.float32).reshape(-1, 78)


def find_connectors(wid, page, prob, curves, held_out=False):
    """rows (curve, row, first column, last column, probability); no two of the same curve or at the same line within 2 rows"""
    found, X = candidates(page, prob, curves, load_families()[wid])
    if not found:
        return np.zeros((0, 5))
    keep, p = [], load_model("connectors")[fifth(wid) if held_out else -1].predict(X, num_threads=1)
    for i in np.argsort(-p, kind="stable"):
        a = found[i]
        if p[i] >= LEAST and not any((b["k"] == a["k"] or b["to"] == a["to"]) and abs(b["row"] - a["row"]) <= 2 for b in (found[j] for j in keep)):
            keep.append(i)
    return np.array([(found[i]["k"], found[i]["row"], found[i]["x0"], found[i]["x1"], p[i]) for i in sorted(keep)], float).reshape(-1, 5)


class Gains:
    """change of the score of a well when a connector is added to a curve"""

    def __init__(self, curves, annotated, zone):
        P, G, self.windows = [Sampled(c) if c else None for c in curves], [Sampled(c) for c in annotated if c], {}
        for ya, rects in windows(zone):
            g = [p for _, p in clip_all(G, rects)]
            if g:
                p = {k: s for k, c in enumerate(P) if c is not None and (s := c.clip(rects)) is not None}
                F = f_matrix(list(p.values()), g)
                self.windows[ya] = dict(rects=rects, p=p, F=F, score=assign(F)[0], tree=cKDTree(np.concatenate(g)), n=np.array([len(c) for c in g]), known={})

    @staticmethod
    def near(w, points):
        """number of the points near every annotated curve, and the annotated points near them"""
        m = cKDTree(points).sparse_distance_matrix(w["tree"], REACH, output_type="ndarray")
        of, covered = np.repeat(np.arange(len(w["n"])), w["n"]), np.zeros(w["n"].sum(), bool)
        covered[m["j"]] = True
        return np.bincount(np.unique(m["i"] * len(w["n"]) + of[m["j"]]) % len(w["n"]), minlength=len(w["n"])), covered, of

    def gain(self, k, x0, x1, y):
        w = self.windows.get(y // WINDOW * WINDOW)
        new = None if w is None else Sampled([np.array([[x0, y], [x1, y]])]).clip(w["rects"])
        if new is None:
            return 0.0
        if k not in w["known"]:
            w["known"][k] = self.near(w, w["p"][k]) if k in w["p"] else (0, False, None)
        (old_hits, old_covered, _), (hits, covered, of) = w["known"][k], self.near(w, new)
        precision = (old_hits + hits) / (len(w["p"].get(k, ())) + len(new))
        recall = np.bincount(of, old_covered | covered, len(w["n"])) / w["n"]
        row, F = 2 * precision * recall / np.maximum(precision + recall, 1e-9), w["F"]
        F = np.array([row if i == k else f for i, f in zip(w["p"], F)] + ([] if k in w["p"] else [row]))
        return (assign(F)[0] - w["score"]) / len(self.windows)


def training_rows(task):
    wid, name, route = task
    curves = routed_curves(wid, name, "v2", route)
    found, X = candidates(Page(load_meta().path[wid]), np.load(f"{WORK}/maps/{name}/{wid}.npy", mmap_mode="r"), curves, load_families()[wid])
    gains = Gains(curves, *load_annotation(wid)) if found else None
    return X, np.array([gains.gain(c["k"], c["x0"], c["x1"], c["row"]) for c in found])


def main():
    batch = load_meta().part
    tasks = sorted((w, f, r[w]) for f in FOLDS for r in [load_route(f"{f}_v2")] for w in well_ids(f) if w in r and batch[w] >= "b06")
    rows = run_pool(training_rows, tasks)
    part = np.repeat([fifth(t[0]) for t in tasks], [len(g) for _, g in rows])
    X, gain = (np.concatenate(v) for v in zip(*(r for r in rows if len(r[1]))))
    size = np.abs(gain)
    weight = np.where(size > 1e-9, np.clip(size / np.median(size[size > 1e-9]), 0.2, 5.0), 0.2)
    models = [LGBMClassifier(**SETTINGS).fit(X[part != k], gain[part != k] > 1e-9, sample_weight=weight[part != k]).booster_ for k in range(6)]
    save_pickle("models/connectors.pkl", models)


if __name__ == "__main__":
    main()
