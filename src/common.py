"""Folders, image reading, annotations and drawing: used by every step."""
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context

import cv2
import numpy as np
import pandas as pd
import tifffile

DATA = os.environ.get("ROGII_DATA", "/rogii/data")  # competition files
WORK = os.environ.get("ROGII_WORK", "/rogii/work")  # everything that this code writes
JOBS = int(os.environ.get("JOBS", 12))  # worker processes
HELD_OUT = dict(b12=["b12"], f1=["b01", "b05", "b09"], f2=["b02", "b06", "b10"], f3=["b03", "b07", "b11"], f4=["b04", "b08"])
FOLDS = ["f1", "f2", "f3", "f4"]


def load_pickle(path):
    with open(f"{WORK}/{path}", "rb") as f:
        return pickle.load(f)


def save_pickle(path, data):
    path = f"{WORK}/{path}"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(f"{path}.tmp", "wb") as f:
        pickle.dump(data, f, protocol=5)
    os.replace(f"{path}.tmp", path)


def load_meta():
    """one row per well: id, split, part, path, H, W; indexed by id"""
    return pd.read_csv(f"{WORK}/wells/meta.csv", dtype={"id": str}).set_index("id")


def load_families():
    """image type of every well (id -> name)"""
    return pd.read_csv(f"{WORK}/wells/families.csv", dtype={"id": str}).set_index("id").family.to_dict()


def well_ids(name):
    """a set of wells: test, b12 (validation batch) or f1 .. f4 (the batches that a fold holds out)"""
    m = load_meta()
    return list(m.index[m.split == "test" if name == "test" else m.part.isin(HELD_OUT[name])])


def fifth(wid):
    """critic, connectors and judge exist in five versions for the wells of the folds: the one with this number was trained without the well"""
    return int(wid, 16) % 5


def load_annotation(wid):
    """(curves, zone) of a training well: lists of (n, 2) parts, and the annotated rectangles x0, y0, x1, y1"""
    return load_pickle(f"wells/annotations/{wid}.pkl")


@lru_cache(maxsize=None)
def load_model(name):
    """models/NAME.pkl, read once per process; the models inside predict with one thread"""
    def one_thread(m):
        for v in m.values() if isinstance(m, dict) else m if isinstance(m, (list, tuple)) else ():
            one_thread(v)
        if hasattr(m, "n_jobs"):
            m.set_params(n_jobs=1)

    m = load_pickle(f"models/{name}.pkl")
    one_thread(m)
    return m


def read_answers(path):
    """{id: JSON of the curves} of a file in the format of a submission"""
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    return dict(zip(d.id, d.curves))


def write_answers(path, cells):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d = pd.DataFrame(dict(id=list(cells), curves=list(cells.values())))
    d.to_csv(path, index=False, compression=dict(method="zip", archive_name="submission.csv"))


def load_sources(name, wid, version="v2"):
    """{first row of a window: {source: curves}} of a well: B pieces of the ink maps, D decoder, T tracer
    version v1: the tracers of the folds after a quarter of their training"""
    tracer = "tracer_10k" if version == "v1" and name in FOLDS else "tracer"
    B, D, T = (load_pickle(f"{folder}/{wid}.pkl") for folder in (f"pieces/{name}", f"curves/{name}/decoder", f"curves/{name}/{tracer}"))
    return {ya: dict(B=[parts for *_, parts in w["kept"]], D=D.get(ya, []), T=T.get(ya, [])) for ya, w in B.items()}


def run_pool(function, tasks, jobs=JOBS, setup=None, args=()):
    """results of function(task) in the order of the tasks, from new processes; stops with an error if a process dies"""
    with ProcessPoolExecutor(min(jobs, max(1, len(tasks))), get_context("spawn"), setup, args) as pool:
        return list(pool.map(function, tasks))


class TiffRows:
    """Reads rows of a tall image as RGB and decodes only the strips that hold them."""

    def __init__(self, path):
        self.tf = tifffile.TiffFile(path)
        self.page = self.tf.pages[0]
        self.shape = self.page.shape
        self.H, self.W = self.shape[0], self.shape[1]
        self.rps = None if self.page.is_tiled else self.page.rowsperstrip
        self._full = None

    def close(self):
        self.tf.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def _raw_rows(self, y0, y1):
        if self.page.is_tiled or self.page.dataoffsets is None or len(self.page.dataoffsets) <= 1 or not self.rps:
            if self._full is None:
                self._full = self.page.asarray()
            return self._full[y0:y1]
        s0, s1 = y0 // self.rps, (y1 - 1) // self.rps + 1
        segs = []
        for i in range(s0, s1):
            self.tf.filehandle.seek(self.page.dataoffsets[i])
            seg, _, shape = self.page.decode(self.tf.filehandle.read(self.page.databytecounts[i]), i)
            segs.append(seg.reshape(-1, *seg.shape[2:]))
        off = y0 - s0 * self.rps
        return np.concatenate(segs, 0)[off:off + (y1 - y0)]

    def rows(self, y0, y1):
        a = self._raw_rows(max(0, y0), min(self.H, y1))
        return to_rgb(a, int(self.page.photometric), self.page.bitspersample, self.page.colormap)

    def full(self):
        return self.rows(0, self.H)


def to_rgb(a, photometric, bits, cmap):
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if photometric == 3 and cmap is not None:  # palette; some files hold 8-bit values in the 16-bit table
        cm = (cmap.astype(np.float64) / (65535.0 if cmap.max() > 255 else 255.0) * 255).astype(np.uint8).T
        return cm[a]
    if a.dtype == bool or bits == 1:
        a = a.astype(np.uint8) * 255
    elif a.dtype == np.uint16:
        a = (a >> 8).astype(np.uint8)
    elif a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 2 or a.shape[-1] == 2:  # grey, or grey + alpha
        g = a if a.ndim == 2 else a[..., 0]
        return np.repeat((255 - g if photometric == 0 else g)[..., None], 3, -1)
    return np.ascontiguousarray(a[..., :3])


def parse_curves(cell):
    """JSON cell -> list of curves; a curve is a list of parts, a part an (n, 2) array of x, y"""
    out = []
    for c in (json.loads(cell) if isinstance(cell, str) else cell):
        parts, cur = [], []
        for p in list(c) + [None]:
            if p is not None:
                cur.append(p)
                continue
            if len(cur) >= 2:
                parts.append(np.asarray(cur, np.float64))
            cur = []
        out.append(parts)
    return out


def curves_to_json(curves):
    """inverse of parse_curves with integer coordinates; None separates the parts of a curve"""
    out = []
    for parts in curves:
        c = []
        for i, a in enumerate(parts):
            if i:
                c.append(None)
            c.extend(np.asarray(a).astype(np.int64).tolist())
        out.append(c)
    return json.dumps(out, separators=(",", ":"))


def _polyline(canvas, pts, thickness):
    pts = np.round(pts * 8).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], False, 1, thickness=thickness, lineType=cv2.LINE_8, shift=3)


def rasterize(curves, y0, y1, W, thickness=3, x0=0):
    """mask of all curves drawn in the image rows y0..y1, columns x0..x0+W"""
    lab = np.zeros((y1 - y0, W), np.uint16)
    for parts in curves:
        for a in parts:
            sa, sb = a[:-1, 1], a[1:, 1]
            idx = np.flatnonzero((np.minimum(sa, sb) <= y1 + 10) & (np.maximum(sa, sb) >= y0 - 10))
            if len(idx):
                _polyline(lab, a[idx[0]:idx[-1] + 2] - np.array([x0, y0]), thickness)
    return lab


def rasterize_instances(curves, y0, y1, x0, x1, thickness=3, scale=1.0):
    """per pixel: index + 1 of the last curve drawn there, and the number of curves"""
    ids, cnt = np.zeros((y1 - y0, x1 - x0), np.uint16), np.zeros((y1 - y0, x1 - x0), np.uint8)
    canvas = np.zeros_like(cnt)
    m = 10 + thickness
    for k, parts in enumerate(curves):
        drawn = False
        for a in parts:
            a = a * scale if scale != 1.0 else a
            sa, sb = a[:-1, 1], a[1:, 1]
            idx = np.flatnonzero((np.minimum(sa, sb) <= y1 + m) & (np.maximum(sa, sb) >= y0 - m))
            if len(idx) == 0:
                continue
            b = a[idx[0]:idx[-1] + 2].astype(np.float64)
            if b[:, 0].max() < x0 - m or b[:, 0].min() > x1 + m:
                continue
            if not drawn:
                canvas[:] = 0
                drawn = True
            _polyline(canvas, b - np.array([x0, y0]), thickness)
        if drawn:
            ids[canvas.view(bool)] = k + 1
            cnt += canvas
    return ids, cnt


def zone_mask(zone, y0, y1, W, pad=0):
    """mask of the annotated rectangles (x0, y0, x1, y1) in the image rows y0..y1"""
    m = np.zeros((y1 - y0, W), bool)
    for zx0, zy0, zx1, zy1 in zone:
        a, b = max(int(np.floor(zy0)) - y0 - pad, 0), min(int(np.ceil(zy1)) - y0 + pad + 1, y1 - y0)
        c, d = max(int(np.floor(zx0)) - pad, 0), min(int(np.ceil(zx1)) + pad + 1, W)
        if a < b and c < d:
            m[a:b, c:d] = True
    return m


class Sets:
    """disjoint sets of 0 .. n-1"""

    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a, b):
        self.parent[self.find(a)] = self.find(b)
