"""Curves of single windows (1,600 rows) from the query decoder or the seeded tracer.

    python -m networks.predict_curves decoder SET NAME [--scan NAME]    curves/SET/decoder/<id>.pkl    repeated curves by the count maps
    python -m networks.predict_curves tracer SET NAME [--scan NAME]     curves/SET/tracer/<id>.pkl     seeds: the kept pieces and the decoder's curves

A file holds {first row of the window: curves in image coordinates}. The windows are those of pieces/SET_windows.csv, for the folds the annotated ones.
--scan: network for the wells with a scanned or palette image. Wells that have a file are skipped."""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
import torch

from common import FOLDS, WORK, TiffRows, load_families, load_meta, load_pickle, rasterize, save_pickle, well_ids
from networks.decoder import QueryHead, best_path, decode_queries, load_curve_model, read_out, rows_to_parts, tile_columns
from networks.seeds import candidate_seeds, negative_points, without_repeats
from networks.tracer import TracerHead
from networks.unet import normalise

WINDOW, MARGIN = 1600, 128
SCAN = ("bw_scan", "pal24_scan", "pal_scanB", "pal_other", "gray")


class Windows(torch.utils.data.Dataset):
    """windows: [(number of the window, id, first row)]"""

    def __init__(self, windows, extra):
        self.w, self.meta, self.extra = windows, load_meta(), extra

    def __len__(self):
        return len(self.w)

    def __getitem__(self, i):
        """first row of the tile, image tile with the margin, and extra(id, ya, y0, image, number of the window)"""
        cv2.setNumThreads(1)
        number, wid, ya = self.w[i]
        with TiffRows(self.meta.path[wid]) as t:
            y0 = max(0, ya - MARGIN)
            img = t.rows(y0, min(t.H, ya + WINDOW + MARGIN))
        return y0, img, self.extra(wid, ya, y0, img, number)


def tile_input(img, x0, x1, dev):
    """tile padded with white to multiples of 32"""
    h, w = img.shape[0], x1 - x0
    x = torch.full((1, 3, (h + 31) // 32 * 32, (w + 31) // 32 * 32), 255.0, device=dev)
    x[0, :, :h, :w] = img[:, x0:x1].permute(2, 0, 1).float()
    return normalise(x, dev)


# -------------------------------------------------------------------------------------------------------------- decoder
class CountMap:
    """count channel of the U-Nets as an image; keeps the last well in memory"""

    def __init__(self, name):
        self.folder, self.wid = f"{WORK}/maps/{name}" + ("" if name in FOLDS else "_count"), None

    def __call__(self, wid, ya, y0, img, number):
        if self.wid != wid:
            z = np.load(f"{self.folder}/{wid}_emb.npz")
            self.wid, self.idx, self.cnt = wid, z["idx"], z["cnt"]
        h, W = img.shape[:2]
        a, b = np.searchsorted(self.idx, y0 * W), np.searchsorted(self.idx, (y0 + h) * W)
        out = np.zeros(h * W, np.uint8)
        out[self.idx[a:b] - y0 * W] = self.cnt[a:b]
        return out.reshape(h, W)


def run_decoder(model, img, dev):
    h, W = img.shape[:2]
    tiles = []
    for x0, x1, lo, hi in tile_columns(W):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fine, outs = model(tile_input(img, x0, x1, dev))
            o = read_out(model.head, fine[:, :, :h, : x1 - x0], outs[-1])
        o["x"], o["peak_x"], o["pres"] = o["x"] + x0, o["peak_x"] + x0, o["pres"].astype(np.float16)
        tiles.append(dict(o, core=np.tile([[lo, hi]], (len(o["x"]), 1))))
    return {k: np.concatenate([t[k] for t in tiles]) for k in tiles[0]}


# --------------------------------------------------------------------------------------------------------------- tracer
class Seeds:
    """(x, y, 0) for every candidate curve of a window, and some points off the curves (x, y, -1): in training every crop had such
    points, and without them the tracer calls good seeds invalid"""

    def __init__(self, name):
        self.name, self.wid = name, None

    def __call__(self, wid, ya, y0, img, number):
        if self.wid != wid:
            self.wid, self.pieces, self.curves = wid, load_pickle(f"pieces/{self.name}/{wid}.pkl"), load_pickle(f"curves/{self.name}/decoder/{wid}.pkl")
        sources = [[parts for *_, parts in self.pieces[ya]["kept"]], self.curves[ya]]
        seeds = candidate_seeds(sources, y0, *img.shape[:2])
        return np.concatenate([seeds, self.off_curve(sources[0] + sources[1], ya, y0, img, seeds[:, 0], number)]) if len(seeds) else seeds

    @staticmethod
    def off_curve(curves, ya, y0, img, sx, number):
        h, W = img.shape[:2]
        curves = [[np.asarray(q, np.float64) for q in parts if len(q) >= 2] for parts in curves]
        near = rasterize(curves, y0, y0 + h, W, thickness=25) > 0
        lo, hi = ya - y0, min(ya - y0 + WINDOW, h)
        rr, cc = np.flatnonzero(near[lo:hi].any(1)) + lo, np.flatnonzero(near[lo:hi].any(0))
        out = np.zeros((0, 2), np.float32)
        if len(rr):
            r0, r1, c0, c1 = max(lo, rr[0] - 50), min(hi, rr[-1] + 51), max(0, cc[0] - 50), min(W, cc[-1] + 51)
            rng = np.random.default_rng((0, 7, number))
            for x0, x1, a, b in tile_columns(W):
                inside = (sx >= x0) & (sx <= x1 - 1)
                if not (inside & (sx >= a) & (sx < b)).any():
                    continue
                n = max(1, int(round(0.15 / (1 - 0.15) * inside.sum()))) - int(((out[:, 0] >= x0) & (out[:, 0] <= x1 - 1)).sum())
                if n > 0 and min(c1, x1) > max(c0, x0):
                    out = np.concatenate([out, negative_points(img, near, np.array([(r0, r1, max(c0, x0), min(c1, x1))]), n, rng)])
        return np.column_stack([out, -np.ones(len(out), np.float32)]).astype(np.float32)


def run_tracer(model, img, seeds, dev):
    """read-out of the real seeds; each seed is traced in the tile whose core holds it, together with all seeds of the tile"""
    h, W = img.shape[:2]
    real, sx, sy = seeds[:, 2] >= 0, np.clip(seeds[:, 0], 0, W - 1), np.clip(seeds[:, 1], 0, h - 1)
    out, order = [], []
    for x0, x1, lo, hi in tile_columns(W):
        inside = np.flatnonzero((sx >= x0) & (sx <= x1 - 1))
        core = (sx[inside] >= lo) & (sx[inside] < hi)
        if not core.any():
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fine, mems = model.head.features(*model.image_features(tile_input(img, x0, x1, dev)))
            xy = torch.as_tensor(np.column_stack([sx[inside] - x0, sy[inside]]).astype(np.float32), device=dev)
            pick = torch.as_tensor(np.flatnonzero(core), device=dev)
            last = [t[:, pick] for t in model.head.trace(fine, mems, xy)[-1]]
            o = read_out(model.head, fine[:, :, :h, : x1 - x0], last)
        o["x"], o["peak_x"], o["bias"] = o["x"] + x0, o["peak_x"] + x0, last[2][0].float().cpu().numpy()
        out.append(o)
        order.append(inside[core])
    order = np.concatenate(order)
    at = np.argsort(order)
    at = at[real[order[at]]]
    return {k: np.concatenate([o[k] for o in out])[at] for k in out[0]}


def decode_traces(o, seeds, y0, ya):
    """one curve per valid seed; its path must pass through the seed"""
    for s, (x, y, _) in enumerate(seeds):
        r = int(round(float(y)))
        d = np.where(o["peak_mass"][s, r] > 0, np.abs(o["peak_x"][s, r] - x), np.inf)
        o["peak_x"][s, r] = o["x"][s, r] = o["peak_x"][s, r, np.argmin(d)] if d.min() <= 6.0 else x
        o["peak_mass"][s, r] = 1.0
    keep = np.flatnonzero(o["valid"] > 0.5)
    keep = keep[np.argsort(-o["valid"][keep])]
    if not len(keep):
        return []
    X = best_path(o["peak_x"][keep], o["peak_mass"][keep])
    p = np.clip(o["pres"][keep].astype(np.float64), 1e-38, 1 - 6e-8)
    logit = (np.log(p) - np.log1p(-p)).astype(np.float16).astype(np.float32)
    on = 1.0 / (1.0 + np.exp(-(logit + np.maximum(3.0 - o["bias"][keep], 0.0)[:, None]))) > 0.5
    on[:, : ya - y0] = on[:, ya - y0 + WINDOW:] = False
    curves = [rows_to_parts(x, q, y0, gap=20) for x, q in zip(X, on)]
    return without_repeats([c for c in curves if c], ya)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["decoder", "tracer"])
    ap.add_argument("set")
    ap.add_argument("name")
    ap.add_argument("--scan")
    ap.add_argument("--folder", help="folder of the curves, if not the kind")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    dev, tracer, folder = torch.device("cuda"), a.kind == "tracer", f"curves/{a.set}/{a.folder or a.kind}"
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    torch.backends.cuda.matmul.allow_tf32 = tracer
    w = pd.read_csv(f"{WORK}/pieces/{a.set}_windows.csv", dtype={"id": str})
    w = w[w.scored] if a.set in FOLDS else w
    windows = [(i, wid, ya) for i, (wid, ya) in enumerate(sorted(zip(w.id, w.ya))) if not os.path.exists(f"{WORK}/{folder}/{wid}.pkl")]
    for wid in set(well_ids(a.set)) - set(w.id):
        save_pickle(f"{folder}/{wid}.pkl", {})
    models = [load_curve_model(name, TracerHead if tracer else QueryHead).to(dev) for name in (a.name, a.scan) if name]
    scan = {wid for wid, f in load_families().items() if f in SCAN} if a.scan else ()
    data = torch.utils.data.DataLoader(Windows(windows, (Seeds if tracer else CountMap)(a.set)), batch_size=None, num_workers=a.workers, prefetch_factor=2)
    curves = {}
    with torch.no_grad():
        for n, ((_, wid, ya), (y0, img, extra)) in enumerate(zip(windows, data), 1):
            y0, img, extra, model = int(y0), torch.as_tensor(img).to(dev), np.asarray(extra), models[wid in scan]
            if not tracer:
                curves[ya] = decode_queries(run_decoder(model, img, dev), y0, ya - y0, ya - y0 + WINDOW, extra)
            else:
                curves[ya] = decode_traces(run_tracer(model, img, extra, dev), extra[extra[:, 2] >= 0], y0, ya) if len(extra) else []
            if n == len(windows) or windows[n][1] != wid:
                save_pickle(f"{folder}/{wid}.pkl", curves)
                curves = {}
            if n % 500 == 0:
                print(f"{a.name}: window {n} of {len(windows)}", flush=True)


if __name__ == "__main__":
    main()
