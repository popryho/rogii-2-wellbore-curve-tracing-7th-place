"""Trains the query decoder (--kind decoder) or the seeded tracer (--kind tracer) on top of a finished U-Net, on crops of
1856 rows x 1728 columns. networks/train_all.py has the settings of every network."""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import TiffRows, rasterize
from networks.crops import Crops, load_wells, seed_worker
from networks.decoder import ROW_STEP, CurveModel, QueryHead, curve_rows, query_loss
from networks.seeds import training_seeds
from networks.tracer import TracerHead, tracer_loss
from networks.unet import cosine_lr, load_unet, model_file, normalise, save

MAX_RECTS, MAX_SEEDS = 64, 48


class CurveCrops(Crops):
    """image, annotated rectangles, columns of the curves per row, image changes, (tracer) seeds"""

    def __init__(self, wells, seeds, hflip, crop=(1856, 1728)):
        super().__init__(wells, crop)
        self.seeds, self.hflip, self.max_curves = seeds, hflip, 64 if seeds else 48

    def sample(self, rng):
        well = self.draw_well(rng)
        H, W, ch, cw = well["H"], well["W"], self.ch, self.cw
        y0, x0 = int(np.clip(rng.uniform(well["zy0"], well["zy1"]) - ch / 2, 0, max(H - ch, 0))), 0
        if W > cw:
            z = well["zone"][rng.integers(len(well["zone"]))]
            x0 = int(np.clip(rng.uniform(z[0], z[2]) - cw / 2, 0, W - cw))
        y1, x1 = min(y0 + ch, H), min(x0 + cw, W)
        img = np.full((ch, cw, 3), 255, np.uint8)
        with TiffRows(well["path"]) as t:
            img[: y1 - y0, : x1 - x0] = t.rows(y0, y1)[:, x0:x1]
        rects = []
        for zx0, zy0, zx1, zy1 in well["zone"]:
            a, b = max(int(np.floor(zy0)) - y0 - 4, 0), min(int(np.ceil(zy1)) - y0 + 5, y1 - y0)
            c, d = max(max(int(np.floor(zx0)) - 4, 0) - x0, 0), min(min(int(np.ceil(zx1)) + 5, W) - x0, x1 - x0)
            if a < b and c < d and len(rects) < MAX_RECTS:
                rects.append((a, b, c, d))
        rects = np.asarray(rects, np.int32).reshape(-1, 4)
        X, _ = curve_rows(well["curves"], y0, x0, ch, cw, min_rows=8)
        if len(X) > self.max_curves:
            X = X[np.argsort(-np.isfinite(X).sum(1))[: self.max_curves]]
        change = draw_change(rng)
        flip = bool(self.hflip) and rng.random() < self.hflip
        out = [torch.from_numpy(img), pad(rects, MAX_RECTS, 0), pad((cw - 1) - X if flip else X, self.max_curves, np.nan),
               torch.tensor([*change, flip], dtype=torch.float32)]
        if self.seeds:
            near = rasterize(well["curves"], y0, y0 + ch, cw, thickness=13, x0=x0)
            s = training_seeds(X, rects, img, near, rng, MAX_SEEDS)
            if flip:
                s[:, 0] = (cw - 1) - s[:, 0]
            out += [pad(s, MAX_SEEDS, -1), torch.tensor(len(s))]
        return tuple(out)


def pad(a, n, value):
    out = np.full((n, a.shape[1]), value, a.dtype)
    out[: len(a)] = a
    return torch.from_numpy(out)


# --------------------------------------------------------------------- the same image changes as in crops.py, on the GPU
def draw_change(rng):
    """channel order (3), hue angle, mode (1 grey, 2 black and white, 3 few colours) with its value, contrast, brightness,
    gamma, blur, noise"""
    p = [*(rng.permutation(3) if rng.random() < 0.3 else (0, 1, 2)), rng.uniform(0, 2 * np.pi) if rng.random() < 0.3 else 0.0]
    r = rng.random()
    p += [1, 0] if r < 0.15 else [2, rng.uniform(110, 220)] if r < 0.27 else [3, int(rng.integers(2, 4))] if r < 0.35 else [0, 0]
    p += [rng.uniform(0.7, 1.3), rng.uniform(-30, 30), rng.uniform(0.7, 1.4)] if rng.random() < 0.5 else [1, 0, 1]
    return p + [float(rng.random() < 0.1), rng.uniform(3, 12) if rng.random() < 0.15 else 0.0]


@torch.no_grad()
def change_image(x, p):
    """x: (3, H, W) values 0..255"""
    dev, order, (hue, mode, value, a, b, gamma, blur, noise) = x.device, [int(v) for v in p[:3]], p[3:]
    if order != [0, 1, 2]:
        x = x[order]
    if hue:  # rotation around the grey axis
        c, s, u = math.cos(hue), math.sin(hue), 1 / math.sqrt(3)
        K = torch.tensor([[0, -u, u], [u, 0, -u], [-u, u, 0]], device=dev)
        R = c * torch.eye(3, device=dev) + (1 - c) * u * u * torch.ones(3, 3, device=dev) + s * K
        x = torch.einsum("ij,jhw->ihw", R, x).clamp(0, 255)
    if mode in (1, 2):
        g = (x * torch.tensor((0.299, 0.587, 0.114), device=dev).view(3, 1, 1)).sum(0, keepdim=True).round()
        x = (g if mode == 1 else torch.where(g > value, 255.0, 0.0)).expand(3, -1, -1)
    elif mode == 3:
        q = float(2 ** (8 - int(value)))
        x = torch.floor(x / q) * q + q / 2
    if (a, b, gamma) != (1.0, 0.0, 1.0):
        x = ((x / 255).clamp(0, 1) ** gamma * 255 * a + b).clamp(0, 255).floor()
    if blur:
        k = torch.tensor([1.0, 2.0, 1.0], device=dev)
        k = (k[:, None] * k[None] / 16).expand(3, 1, 3, 3).contiguous()
        x = F.conv2d(F.pad(x[None], (1, 1, 1, 1), mode="reflect"), k, groups=3)[0].round()
    if noise:
        x = (x + torch.randn_like(x) * noise).round().clamp(0, 255)
    return x


def to_gpu(img, rects, change, dev):
    """network input and the mask of the annotated area, changed and flipped"""
    x = img.to(dev, non_blocking=True).permute(0, 3, 1, 2).float()
    valid = torch.zeros(x.shape[0], *x.shape[2:], dtype=torch.bool, device=dev)
    for b, (rs, p) in enumerate(zip(rects.tolist(), change.tolist())):
        for r0, r1, c0, c1 in rs:
            if r1:
                valid[b, r0:r1, c0:c1] = True
        x[b] = change_image(x[b], p[:-1])
        if p[-1]:
            x[b], valid[b] = x[b].flip(-1), valid[b].flip(-1)
    return normalise(x, dev), valid


def limit_seeds(seeds, n, budget):
    """at most `budget` seeds in a batch (GPU memory): the crops with the most seeds lose some at random"""
    n = n.tolist()
    top = max(n)
    while sum(min(v, top) for v in n) > budget:
        top -= 1
    return [s[:v] if v <= top else s[:v][torch.argsort(torch.rand(v))[:top]] for s, v in zip(seeds, n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["decoder", "tracer"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--unet", required=True, help="U-Net to build on")
    ap.add_argument("--init", default="", help="decoder or tracer whose head is the start")
    ap.add_argument("--parts", required=True, help="training batches")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=1e-4, help="learning rate of the head")
    ap.add_argument("--unet_lr", type=float, default=3e-5)
    ap.add_argument("--warm", type=int, default=500)
    ap.add_argument("--freeze", type=int, default=2, help="1: U-Net fixed, 2: its encoder fixed, 0: all trained")
    ap.add_argument("--hflip", type=float, default=0.5)
    ap.add_argument("--oversample", default="", help="sampling weights of image types, 'type:weight,...'")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    init = torch.load(model_file(a.init), map_location="cpu", weights_only=True) if a.init else None
    unet, cfg = load_unet(a.unet)
    model = CurveModel(unet, (TracerHead if a.kind == "tracer" else QueryHead)(), a.freeze)
    if init:  # a tracer that starts from a decoder has no learned queries and gets a new prompt layer
        own = model.head.state_dict()
        print(f"start from {a.init}:", model.head.load_state_dict({k: v for k, v in init["head"].items() if k in own}, strict=False), flush=True)
        if init["unet_name"] == a.unet:
            unet.load_state_dict(init["unet"])
    model.to(dev).train()
    opt = torch.optim.AdamW([dict(params=list(model.head.parameters()), lr=a.lr),
                             dict(params=[p for p in unet.parameters() if p.requires_grad], lr=a.unet_lr)], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, a.steps, a.warm))
    step, state = 0, model_file(f"resume/{a.name}")
    os.makedirs(os.path.dirname(state), exist_ok=True)
    if os.path.exists(state):  # continue an interrupted training
        ck = torch.load(state, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        step = ck["step"]
        print(f"continue at step {step}", flush=True)
    torch.manual_seed(a.seed * 100003 + step)
    np.random.seed((a.seed * 100003 + step) % 2 ** 32)
    ds = CurveCrops(load_wells(a.parts, a.oversample), a.kind == "tracer", a.hflip)
    it = iter(torch.utils.data.DataLoader(ds, batch_size=a.bs, num_workers=a.workers, pin_memory=True, drop_last=True,
                                          persistent_workers=True, prefetch_factor=2, worker_init_fn=seed_worker))
    params, t0, first = [p for g in opt.param_groups for p in g["params"]], time.time(), step
    while step < a.steps:
        img, rects, X, change, *seeds = next(it)
        x, valid = to_gpu(img, rects, change, dev)
        prompts = [[s.to(dev, non_blocking=True) for s in limit_seeds(*seeds, budget=32 * a.bs)]] if seeds else []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fine, outs = model(x, *prompts)
        loss, part = (tracer_loss if seeds else query_loss)(model.head, fine, outs, *prompts, X.to(dev, non_blocking=True), valid,
                                                            row_off=int(np.random.randint(ROW_STEP)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 100 == 0:
            print(f"step {step} loss {float(loss):.4f} " + " ".join(f"{k} {float(v):.4f}" for k, v in part.items())
                  + f" {(time.time() - t0) / (step - first):.3f} s/step", flush=True)
        if step % 1000 == 0:
            save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step), state)
    save(dict(cfg=cfg, unet_name=a.unet, unet=unet.state_dict(), head=model.head.state_dict(), step=step), model_file(a.name))
    if os.path.exists(state):
        os.remove(state)


if __name__ == "__main__":
    main()
