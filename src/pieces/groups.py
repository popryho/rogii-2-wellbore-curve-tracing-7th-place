"""Pieces of a well: groups of lines in every window of 1,600 rows with the features that tell annotated curves from other ink."""
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from common import TiffRows, load_families, load_meta
from maps import PixelTable
from matching import WINDOW
from pieces.extract import clip_rows, lines

MIN_LENGTH = 150.0
MARGIN = 96
FEATURES = ["length", "yext", "xmean", "xrange", "tort", "nparts", "k", "prob_mean", "prob_lo", "dark_mean", "ink_frac", "hue", "sat", "val",
            "width", "n_groups", "n_near", "len_rank"]
CONTEXT = ["persist", "persist_col", "track_len", "rel_dark", "rel_prob", "rel_len", "well_groups_per_win", "n_win"]
FAMILIES = ["bw_scan", "pal24_scan", "rgb_render_color", "rgb_render_mono", "rgb_noisy"]


def window_groups(prob, table, img, ya):
    """groups of the window that begins at row ya: parts, number of curves k, length, mean x and features"""
    H, W = prob.shape
    a, b = max(0, ya - MARGIN), min(H, ya + WINDOW + MARGIN)
    sub = np.asarray(prob[a:b])
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    dark = cv2.medianBlur(gray, 21).astype(np.int16) - gray
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    out = []
    for strokes, k in lines(sub, table.embeddings(a, b), table.counts(a, b), MIN_LENGTH, 0.4):
        parts = [q for s in strokes for q in clip_rows(s + np.array([0.0, a]), ya, ya + WINDOW)]
        if not parts:
            continue
        pts = np.concatenate(parts)
        length = sum(np.hypot(*np.diff(q, axis=0).T).sum() for q in parts)
        x, y = np.clip(np.round(pts[:, 0]).astype(int), 0, W - 1), np.round(pts[:, 1]).astype(int)
        p = sub[np.clip(y - a, 0, len(sub) - 1), x].astype(np.float32) / 255
        y = np.clip(y - ya, 0, len(img) - 1)
        d = dark[y, x]
        hue, sat, val = np.median(hsv[y, x], axis=0)
        height = float(np.ptp(pts[:, 1]))
        out.append(dict(parts=[np.round(q).astype(np.int64) for q in parts], k=k, length=length, x=float(np.mean([q[:, 0].mean() for q in parts])),
                        f=dict(length=length, yext=height, xmean=float(pts[:, 0].mean() / W), xrange=float(np.ptp(pts[:, 0]) / W),
                               tort=length / max(height, 1.0), nparts=len(parts), k=k, prob_mean=float(p.mean()), prob_lo=float((p < 0.5).mean()),
                               dark_mean=float(d.mean()), ink_frac=float((d > 30).mean()), hue=hue, sat=sat, val=val, width=W)))
    xs, lengths = np.array([g["x"] for g in out]), np.array([g["length"] for g in out])
    for g in out:
        g["f"].update(n_groups=len(out), n_near=int((np.abs(xs - g["x"]) < 0.08 * W).sum() - 1), len_rank=float((lengths > g["length"]).mean()))
    return out


def add_context(d):
    """compares every group with the other windows of the well: is there a line at the same place, of the same colour?"""
    ya, L = d.ya.to_numpy(), d.length.to_numpy(float)
    windows = np.unique(ya)
    others = max(1, len(windows) - 1)

    def differs(name):
        v = d[name].to_numpy(float)
        return np.abs(v[:, None] - v)

    near = (ya[:, None] != ya) & (differs("xmean") < 0.03)
    same = near & (differs("hue") < 12.0) & (differs("sat") < 50.0)
    in_window = (ya[:, None] == windows).astype(np.float32)
    return d.assign(persist=(near @ in_window > 0).sum(1) / others, persist_col=(same @ in_window > 0).sum(1) / others,
                    track_len=[L[m].sum() / others for m in near], rel_dark=d.dark_mean - d.dark_mean.median(),
                    rel_prob=d.prob_mean - d.prob_mean.median(), rel_len=L / max(1.0, float(np.median(L))),
                    well_groups_per_win=len(d) / len(windows), n_win=float(len(windows)))


def well_groups(wid, maps):
    """(ink map, {ya: groups}) of a well"""
    m = load_meta().loc[wid]
    prob, table = np.load(f"{maps}/{wid}.npy", mmap_mode="r"), PixelTable(f"{maps}/{wid}_emb.npz")
    with TiffRows(m.path) as t:
        return prob, {ya: window_groups(prob, table, t.rows(ya, min(m.H, ya + WINDOW)), ya) for ya in range(0, m.H, WINDOW)}


def feature_table(wid, found):
    """one row per group: id, ya, gi (index in its window), the features, the context and the type of the image"""
    d = pd.DataFrame([dict(id=wid, ya=ya, gi=i, **g["f"]) for ya, gs in found.items() for i, g in enumerate(gs)])
    family = load_families().get(wid)
    return add_context(d).assign(**{f"fam_{f}": int(family == f) for f in FAMILIES}) if len(d) else d


def spread(parts, k, prob):
    """k curves on one line: copies side by side across the ink where it is 15 to 24 pixels wide, equal copies elsewhere"""
    out = [[] for _ in range(k)]
    for q in parts:
        q = np.asarray(q, np.float64)
        copies = [q.copy() for _ in range(k)]
        if len(q) >= 3:
            x = np.clip(q[:, 0].astype(np.int64), 0, prob.shape[1] - 1)
            y = np.clip(q[:, 1].astype(np.int64), 0, prob.shape[0] - 1)
            ink = np.asarray(prob[y[:, None], np.clip(x[:, None] + np.arange(-20, 21), 0, prob.shape[1] - 1)]) >= 128
            edges = [np.where(side.all(1), 20, np.argmin(side, 1)).astype(np.float64) for side in (ink[:, 19::-1], ink[:, 21:])]
            left, right = x - edges[0], x + edges[1]
            if len(q) >= 15:
                left, right = (median_filter(e, size=15, mode="nearest") for e in (left, right))
            w = right - left + 1.0
            wide = (w >= 15) & (w <= 24)
            for i, c in enumerate(copies):
                c[wide, 0] = (left + (i + 0.5) * w / k - 0.5)[wide]
        for o, c in zip(out, copies):
            o.append(c)
    return out
