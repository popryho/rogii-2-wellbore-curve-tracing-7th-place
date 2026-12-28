"""Ink map (<id>.npy, 0..255) and, for the inked pixels, embedding and count (<id>_emb.npz) of every well of a set.

    python -m networks.predict_maps network SET NAME FOLDER    maps/FOLDER by the network NAME; wells that have a map are skipped
    python -m networks.predict_maps mean FIRST SECOND FOLDER   mean of two folders; embedding and count are those of the first one"""
import argparse
import os
import shutil
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from common import WORK, TiffRows, load_meta, run_pool, well_ids
from networks.unet import load_unet, normalise

EMB_SCALE, MIN_INK = 12.0, 64


class Images(torch.utils.data.Dataset):
    def __init__(self, wells):
        self.wells = wells

    def __len__(self):
        return len(self.wells)

    def __getitem__(self, i):
        wid, path = self.wells[i]
        with TiffRows(path) as t:
            return wid, torch.from_numpy(t.full())


@torch.no_grad()
def predict_image(model, cfg, img, dev, strip, margin, bs):
    """the image goes through the network in strips with extra rows above and below"""
    H, W = img.shape[:2]
    ink, rows = np.zeros((H, W), np.uint8), []
    img = F.pad(img.to(dev).permute(2, 0, 1), (0, -W % 32), value=255)
    for first in range(0, H, strip * bs):
        starts = range(first, min(H, first + strip * bs), strip)
        x = torch.full((len(starts), 3, strip + 2 * margin, img.shape[2]), 255.0, device=dev)
        for k, y in enumerate(starts):
            a, b = max(0, y - margin), min(H, y + strip + margin)
            x[k, :, a - y + margin:b - y + margin] = img[:, a:b].float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(normalise(x, dev)).float()
        for k, y in enumerate(starts):
            o = out[k, :, margin:margin + min(strip, H - y), :W]
            p = (torch.sigmoid(o[0]) * 255).round().clamp(0, 255).to(torch.uint8)
            ink[y:y + strip] = p.cpu().numpy()
            yy, xx = torch.nonzero(p >= MIN_INK, as_tuple=True)
            if cfg["emb_dim"]:
                emb = (o[1:1 + cfg["emb_dim"], yy, xx].T * EMB_SCALE).round().clamp(-127, 127).to(torch.int8)
                rows.append(((yy + y) * W + xx, emb, (o[-1, yy, xx] * 16).round().clamp(0, 255).to(torch.uint8)))
    if not rows:
        return ink, None
    idx, emb, cnt = (torch.cat(v).cpu().numpy() for v in zip(*rows))
    return ink, dict(idx=idx, emb=emb, cnt=cnt, W=W, scale=EMB_SCALE)


def predict(name, wells, out):
    dev = torch.device("cuda")
    # the default algorithms of cuDNN: the maps are the same in every run on the same machine
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    model, cfg = load_unet(name)
    model.eval().to(dev).to(memory_format=torch.channels_last)
    size = dict(strip=1600, margin=128, bs=4) if cfg["rnn"] else dict(strip=1024, margin=96, bs=6)
    todo = [w for w in wells if not os.path.exists(f"{out}/{w[0]}.npy")]
    for i, (wid, img) in enumerate(torch.utils.data.DataLoader(Images(todo), batch_size=None, num_workers=6, prefetch_factor=2)):
        ink, emb = predict_image(model, cfg, img, dev, **size)
        if emb:
            np.savez(f"{out}/{wid}_emb.npz", **emb)
        np.save(f"{out}/{wid}.npy", ink)
        if i % 100 == 0:
            print(f"{name}: well {i + 1} of {len(todo)}", flush=True)


def mean_well(first, second, out, wid):
    total = np.load(f"{first}/{wid}.npy").astype(np.uint16) + np.load(f"{second}/{wid}.npy")
    np.save(f"{out}/{wid}.npy", ((total + 1) // 2).astype(np.uint8))
    if os.path.exists(f"{first}/{wid}_emb.npz") and not os.path.exists(f"{out}/{wid}_emb.npz"):
        try:
            os.link(f"{first}/{wid}_emb.npz", f"{out}/{wid}_emb.npz")  # the files are large
        except OSError:
            shutil.copy2(f"{first}/{wid}_emb.npz", f"{out}/{wid}_emb.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["network", "mean"])
    ap.add_argument("inputs", nargs=2, help="set and network, or two folders")
    ap.add_argument("folder")
    a = ap.parse_args()
    out = f"{WORK}/maps/{a.folder}"
    os.makedirs(out, exist_ok=True)
    if a.command == "network":
        path = load_meta().path
        predict(a.inputs[1], [(wid, path[wid]) for wid in sorted(well_ids(a.inputs[0]))], out)
    else:
        first, second = (f"{WORK}/maps/{f}" for f in a.inputs)
        run_pool(partial(mean_well, first, second, out), [f[:-4] for f in sorted(os.listdir(first)) if f.endswith(".npy")])


if __name__ == "__main__":
    main()
