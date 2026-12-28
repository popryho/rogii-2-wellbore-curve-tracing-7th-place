"""Tables that every later step reads, written to WORK/wells:
meta.csv             id, split, part (batch), path, H, W
families.csv         id, split, part, pipeline (A: batches 1-5, B: batches 6-12 and test), family (type of the image)
annotations/<id>.pkl (curves, rectangles) of every training well
zones.csv            annotated rectangles (x0, y0, x1, y1) of every training well
boundaries.csv       borders between annotated sections that lie below each other"""
import csv
import hashlib
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import tifffile

from common import DATA, JOBS, WORK, TiffRows, parse_curves, save_pickle

OUT = f"{WORK}/wells"
PALETTES = {"12e97b5daa6f": "pal24_scan", "9f3d207b05a9": "pal_scanB"}  # colour tables that many wells share


def image_facts(job):
    wid, split, part, path = job
    with tifffile.TiffFile(path) as tf:
        p = tf.pages[0]
        H, W = p.shape[:2]
        if p.photometric == 1:
            family = "bw_scan" if p.bitspersample == 1 else "gray"
        elif p.photometric == 3:
            family = PALETTES.get(hashlib.md5(np.asarray(p.colormap).tobytes()).hexdigest()[:12], "pal_other")
        else:
            family = None
    return dict(id=wid, split=split, part=part, path=path, H=H, W=W, family=family or rgb_family(path))


def rgb_family(path):
    """scan or drawn by a program, with or without colour: from the colours of 6 bands of 512 rows"""
    with TiffRows(path) as t:
        starts = [max(0, min(int((i + 1) / 7 * t.H - 256), t.H - 1)) for i in range(6)]
        stats = np.array([colour_stats(t.rows(y, min(t.H, y + 512))) for y in starts if min(t.H, y + 512) - y >= 8])
    exact, share, n_colours, coloured = np.median(stats, axis=0)
    if exact / max(share, 1e-6) < 0.7 or n_colours > 3000:
        return "rgb_noisy"
    return "rgb_render_mono" if coloured < 0.05 else "rgb_render_color"


def colour_stats(rgb):
    """share of the paper colour (exact, with 5 bits), number of colours, share of coloured pixels in the ink"""
    q = (rgb >> 3).astype(np.int32)
    coarse = np.bincount((q[..., 0] << 10 | q[..., 1] << 5 | q[..., 2]).ravel(), minlength=32768)
    s = rgb[::2, ::2].reshape(-1, 3).astype(np.int32)
    colours, n = np.unique(s[:, 0] << 16 | s[:, 1] << 8 | s[:, 2], return_counts=True)
    paper = int(colours[np.argmax(n)])
    a, hi, lo = rgb.astype(np.int16), rgb.max(-1).astype(np.int16), rgb.min(-1).astype(np.int16)
    ink = np.abs(a - np.array([paper >> 16, paper >> 8 & 255, paper & 255])).max(-1) > 48
    return n.max() / len(s), coarse.max() / hi.size, len(colours), ((hi - lo > 70) & (hi > 60)).sum() / max(1, ink.sum())


def save_annotation(job):
    wid, cell, zone = job
    save_pickle(f"wells/annotations/{wid}.pkl", (parse_curves(cell), np.asarray(json.loads(zone), float).reshape(-1, 4)))


def stacks(zone):
    """sections below each other: [(x0, x1, [[y0, y1], ...])] of rectangles that share at least 60 % of their columns"""
    n = len(zone)
    group = list(range(n))

    def root(i):
        while group[i] != i:
            i = group[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = zone[i], zone[j]
            both, either = min(a[2], b[2]) - max(a[0], b[0]), max(a[2], b[2]) - min(a[0], b[0])
            if either > 0 and both / either >= 0.6:
                group[root(i)] = root(j)
    out = []
    for r in {root(i) for i in range(n)}:
        m = [zone[i] for i in range(n) if root(i) == r]
        rows = sorted((float(z[1]), float(z[3])) for z in m)
        sections = [list(rows[0])]
        for a, b in rows[1:]:
            pa, pb = sections[-1]
            if min(pb, b) - max(pa, a) > 0.5 * min(pb - pa, b - a):
                sections[-1] = [min(pa, a), max(pb, b)]
            else:
                sections.append([a, b])
        if len(sections) >= 2:
            out.append((float(min(z[0] for z in m)), float(max(z[2] for z in m)), sections))
    return out


def main():
    csv.field_size_limit(1 << 40)
    os.makedirs(OUT, exist_ok=True)
    train = pd.read_csv(f"{DATA}/train_manifest.csv", dtype={"id": str})
    jobs = [(r.id, "train", r.part, f"{DATA}/train_images_{r.part}/{r.id}.tif") for r in train.itertuples()]
    for d in ("test_images_01", "test_images_02"):
        jobs += [(f[:-4], "test", d, f"{DATA}/{d}/{f}") for f in sorted(os.listdir(f"{DATA}/{d}")) if f.endswith(".tif")]
    zones = []
    with Pool(JOBS) as pool:
        for part in sorted(train.part.unique()):
            d = pd.read_csv(f"{DATA}/train_curves_{part}.csv", dtype={"id": str})
            zones.append(d[["id", "zone"]].assign(part=part))
            pool.map(save_annotation, zip(d.id, d.curves, d.zone), chunksize=4)
        m = pd.DataFrame(pool.imap(image_facts, jobs, chunksize=8))
    m["pipeline"] = np.where(m.part.isin([f"b{i:02d}" for i in range(1, 6)]), "A", "B")
    m[["id", "split", "part", "path", "H", "W"]].to_csv(f"{OUT}/meta.csv", index=False)
    m[["id", "split", "part", "pipeline", "family"]].to_csv(f"{OUT}/families.csv", index=False)
    zones = pd.concat(zones, ignore_index=True)
    zones.to_csv(f"{OUT}/zones.csv", index=False)
    size, rows = m.set_index("id"), []
    for z in zones.itertuples():
        rects = np.asarray(json.loads(z.zone), float)
        for x0, x1, sections in stacks(rects):
            for (a, b), (c, d) in zip(sections[:-1], sections[1:]):
                rows.append(dict(id=z.id, part=z.part, x0=x0, x1=x1, up_y1=b, lo_y0=c, gap=c - b, yb=0.5 * (b + c), up_len=b - a, lo_len=d - c,
                                 W=size.W[z.id], H=size.H[z.id], ntr=len(rects), fam=size.family[z.id]))
    pd.DataFrame(rows).to_csv(f"{OUT}/boundaries.csv", index=False)


if __name__ == "__main__":
    main()
