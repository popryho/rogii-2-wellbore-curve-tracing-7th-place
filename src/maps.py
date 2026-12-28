"""Reads what the networks wrote for one well: ink map, curve counts and embeddings."""
import numpy as np

from common import FOLDS, WORK, TiffRows, load_meta
from matching import WINDOW


class PixelTable:
    """embeddings and curve counts at the ink pixels of one well (`<id>_emb.npz` of networks.predict_maps)"""

    def __init__(self, path):
        z = np.load(path)
        self.idx, self.emb, self.cnt, self.W, self.scale = z["idx"], z["emb"], z["cnt"], int(z["W"]), float(z["scale"])

    def _window(self, a, b, values, dtype, scale=1):
        lo, hi = np.searchsorted(self.idx, [a * self.W, b * self.W])
        out = np.zeros(((b - a) * self.W, *values.shape[1:]), dtype)
        out[self.idx[lo:hi] - a * self.W] = values[lo:hi] / scale if scale != 1 else values[lo:hi]
        return out.reshape(b - a, self.W, *values.shape[1:])

    def mask(self, a, b):
        return self._window(a, b, np.ones(len(self.idx), bool), bool)

    def embeddings(self, a, b):
        return self._window(a, b, self.emb, np.int8)

    def counts(self, a, b):
        return self._window(a, b, self.cnt, np.float32, 16.0)


class Images:
    """image, ink map and count maps of a window as arrays of 1,600 rows"""

    def __init__(self, wid, name):
        self.m, folders = load_meta().loc[wid], [name, name if name in FOLDS else f"{name}_count"]
        self.prob = np.load(f"{WORK}/maps/{name}/{wid}.npy", mmap_mode="r")
        self.tables = [PixelTable(f"{WORK}/maps/{f}/{wid}_emb.npz") for f in dict.fromkeys(folders)]
        self.tiff = TiffRows(self.m.path)

    def window(self, ya):
        def full(a, fill):
            return np.concatenate([a, np.full((WINDOW - len(a), *a.shape[1:]), fill, a.dtype)])

        counts = [t.counts(ya, ya + WINDOW) for t in self.tables]
        return (full(self.tiff.rows(ya, ya + WINDOW), 255), full(np.asarray(self.prob[ya:ya + WINDOW]), 0),
                dict(cp=counts[0], cd=counts[-1]))


RING = np.array([(-11, 0), (-10, -5), (-10, 6), (-7, 0), (-6, -10), (-6, -3), (-6, 4), (-5, 10), (-4, -6), (-3, 6), (0, -11), (0, -7), (0, 7),
                 (0, 11), (3, -6), (4, 6), (5, -10), (6, -4), (6, 3), (6, 10), (7, 0), (10, -6), (10, 5), (11, 0)])
BOX = np.array([(dx, dy) for dy in range(-2, 3) for dx in range(-2, 3)])


def ink_colour(img, x, y):
    """contrast and colour of the pixel within 2 px that differs most from the background, the median of a ring of 24 pixels"""
    H, W = img.shape[:2]

    def at(offsets):
        return img[np.clip(y[:, None] + offsets[:, 1], 0, H - 1), np.clip(x[:, None] + offsets[:, 0], 0, W - 1)].astype(np.int16)

    background, near = np.median(at(RING), axis=1), at(BOX)
    contrast = np.abs(near - background[:, None]).max(2)
    k, i = contrast.argmax(1), np.arange(len(x))
    return contrast[i, k], near[i, k]
