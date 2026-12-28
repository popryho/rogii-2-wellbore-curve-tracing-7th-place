"""Annotated wells and the random training crops of the U-Nets."""
import cv2
import numpy as np
import torch

from common import TiffRows, load_annotation, load_families, load_meta, rasterize_instances, zone_mask

cv2.setNumThreads(0)


def load_wells(parts, oversample=""):
    """annotated wells of the batches; oversample 'type:weight,...' = sampling weight of image types"""
    meta, wells = load_meta(), []
    families = load_families() if oversample else {}
    weights = {k: float(v) for k, v in (t.split(":") for t in oversample.split(",") if t)}
    for r in meta[meta.part.isin(parts.split(","))].itertuples():
        curves, zone = load_annotation(r.Index)
        if len(zone) and len(curves):
            z = zone.astype(np.float32)
            wells.append(dict(id=r.Index, path=r.path, H=r.H, W=r.W, zone=z, curves=[[a.astype(np.float32) for a in c] for c in curves],
                              zy0=float(z[:, 1].min()), zy1=float(z[:, 3].max()), weight=weights.get(families.get(r.Index), 1.0)))
    print(f"{len(wells)} wells of {parts}", flush=True)
    return wells


class Crops(torch.utils.data.Dataset):
    """Endless random crops. Wells are drawn with the square root of their annotated depth, times their weight."""

    def __init__(self, wells, crop, length=10 ** 8, seed=None):
        self.wells, self.length, self.seed = wells, length, seed
        self.ch, self.cw = crop
        w = np.array([max(x["zy1"] - x["zy0"], 1.0) for x in wells]) ** 0.5 * np.array([x["weight"] for x in wells])
        self.p = w / w.sum()

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        return self.sample(np.random.default_rng(np.random.randint(0, 2 ** 31) if self.seed is None else (self.seed, i)))

    def draw_well(self, rng):
        return self.wells[int(rng.choice(len(self.wells), p=self.p))]


class UnetCrops(Crops):
    """image, targets (ink; count; soft centre line), annotated area, index of the curve per pixel"""

    def __init__(self, wells, crop=(1024, 1024), augment=True, count=False, soft_sigma=0.0, **kw):
        super().__init__(wells, crop, **kw)
        self.augment, self.count, self.soft_sigma = augment, count, soft_sigma

    def sample(self, rng):
        well = self.draw_well(rng)
        H, W, ch, cw = well["H"], well["W"], self.ch, self.cw
        s = float(np.exp(rng.uniform(np.log(0.8), np.log(1.25)))) if self.augment and rng.random() < 0.3 else 1.0
        sh, sw = int(round(ch / s)), int(round(cw / s))
        y0 = int(np.clip(rng.uniform(well["zy0"], well["zy1"]) - sh / 2, 0, max(H - sh, 0)))
        if rng.random() < 0.85:
            z = well["zone"][rng.integers(len(well["zone"]))]
            cx = rng.uniform(z[0], z[2])
        else:
            cx = rng.uniform(0, W)
        x0 = int(np.clip(cx - sw / 2, 0, max(W - sw, 0)))
        y1, x1 = min(y0 + sh, H), min(x0 + sw, W)
        with TiffRows(well["path"]) as t:
            img = t.rows(y0, y1)[:, x0:x1]
        valid = zone_mask(well["zone"], y0, y0 + sh, W, pad=4)[: y1 - y0, x0:x1]
        pad = ((0, sh - img.shape[0]), (0, sw - img.shape[1]))
        img, valid = np.pad(img, pad + ((0, 0),), constant_values=255), np.pad(valid, pad)
        if s != 1.0:
            img = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            valid = cv2.resize(valid.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST).astype(bool)
            y0, x0 = int(round(y0 * s)), int(round(x0 * s))

        def draw(thickness):
            return rasterize_instances(well["curves"], y0, y0 + ch, x0, x0 + cw, thickness, scale=s)

        ids, n = draw(3)
        maps = [(ids > 0).astype(np.uint8), valid, np.where((n == 1) & valid, ids, 0).astype(np.int16)]
        if self.count:  # curves within about 4 px
            maps.append(np.where(ids > 0, np.minimum(draw(9)[1], 8), 0).astype(np.uint8))
        if self.soft_sigma > 0:
            d = np.minimum(cv2.distanceTransform((draw(1)[0] == 0).astype(np.uint8), cv2.DIST_L2, 3), 100)
            maps.append(np.round(254 * np.exp(-d * d / (2 * self.soft_sigma ** 2))).astype(np.uint8))
        if self.augment:
            img, maps = augment(img, maps, rng)
        ink, valid, ids = maps[:3]
        return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in
                     (img.transpose(2, 0, 1), np.stack([ink] + maps[3:]), valid[None].astype(np.uint8), ids))


def augment(img, maps, rng):
    """flips of image and target maps; colours, threshold, contrast, blur and noise of the image"""
    if rng.random() < 0.5:
        img, maps = img[:, ::-1], [m[:, ::-1] for m in maps]
    if rng.random() < 0.5:
        img, maps = img[::-1], [m[::-1] for m in maps]
    img = np.ascontiguousarray(img)
    if rng.random() < 0.3:
        img = img[..., rng.permutation(3)]
    if rng.random() < 0.3:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + rng.integers(0, 180)) % 180).astype(np.uint8)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    r = rng.random()
    if r < 0.27:
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if r >= 0.15:
            g = np.where(g < rng.uniform(110, 220), 0, 255).astype(np.uint8)
        img = np.repeat(g[..., None], 3, -1)
    elif r < 0.35:
        bits = int(rng.integers(2, 4))
        img = (((img >> (8 - bits)) << (8 - bits)) + (1 << (7 - bits))).astype(np.uint8)
    if rng.random() < 0.5:
        a, b, gamma = rng.uniform(0.7, 1.3), rng.uniform(-30, 30), rng.uniform(0.7, 1.4)
        img = np.clip(((np.arange(256) / 255.0) ** gamma * 255 * a + b), 0, 255).astype(np.uint8)[img]
    if rng.random() < 0.1:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if rng.random() < 0.15:
        img = np.clip(img + rng.normal(0, rng.uniform(3, 12), img.shape), 0, 255).astype(np.uint8)
    return img, maps


def seed_worker(w):
    np.random.seed((torch.initial_seed() + w) % 2 ** 32)
