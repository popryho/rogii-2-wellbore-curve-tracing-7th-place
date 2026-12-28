"""The critic: a network that looks at the image around a stretch of 16 pixels of a drawn curve and predicts which share of the stretch is right.

    python -m redraw.critic crops              crops/<id>.npz              1,500 labelled stretches of every well of f1 .. f4
    python -m redraw.critic train 0|..|4|all   models/critic_NAME.pt       critic k does not see the wells with number % 5 = k
    python -m redraw.critic score SET STEP     critic/SET/STEP/<id>.npy    scores of the curves of answers/SET/STEP.csv.zip

Input: a crop of 64 x 64 pixels around the middle of the stretch and one of the image reduced four times, each with three masks (the stretch,
the rest of its curve, other curves), and the colour of the curve."""
import argparse
import math
import os

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

from common import FOLDS, WORK, TiffRows, fifth, load_annotation, load_meta, parse_curves, read_answers, run_pool
from redraw.drawing import Drawing, rate

STEP, BAND, MARGIN, SIZE = 16, 1600, 128, 64
BATCH = 2048


def split(ids, k):
    """wells for the training of model k and a tenth of them for its validation"""
    ids = np.array(sorted(w for w in ids if fifth(w) != k))
    valid = set(np.random.default_rng(k).choice(ids, len(ids) // 10, replace=False))
    return [w for w in ids if w not in valid], sorted(valid)


# --------------------------------------------------------------------------------------------------------------- crops
def stretches(d):
    """one row per stretch: curve, part, sampled point in the middle, first sampled point, last one + 1"""
    out, part = [], 0
    for k, s in enumerate(d.samples):
        n = np.zeros(0, int) if s is None else np.bincount(s.part)
        for m, start in zip(n, np.cumsum(n) - n):
            c = np.arange(STEP // 2, m, STEP) if m > STEP else np.array([m // 2])
            end = np.minimum(c + STEP // 2, m)
            end[-1] = m
            out.append(np.column_stack([np.full((len(c), 2), (k, part)), start + c, start + np.maximum(c - STEP // 2, 0), start + end]))
            part += 1
    return np.concatenate(out) if out else np.zeros((0, 5), int)


def curve_colour(image, inked, x, y):
    """median colour of the darkest pixels next to the sampled points, on the ink if there are enough"""
    x, y = np.clip(x, 1, image.shape[1] - 2), np.clip(y, 1, image.shape[0] - 2)
    near = image[y[:, None] + np.repeat((-1, 0, 1), 3), x[:, None] + np.tile((-1, 0, 1), 3)]
    colour, on = near[np.arange(len(x)), near.sum(2, dtype=int).argmin(1)], inked[y, x]
    return np.median(colour[on] if on.sum() >= 20 else colour, axis=0).astype(np.uint8)


def bands(d, rows, tiff, ink):
    """the image in bands of 1,600 rows with margins, with the sampled points of all curves and the stretches in the band"""
    xy = {k: np.round(s.pts).astype(np.int64) for k, s in enumerate(d.samples) if s is not None}
    middle = np.concatenate([xy[k][rows[rows[:, 0] == k, 2]] for k in xy]) if len(rows) else np.zeros((0, 2), int)
    for b in np.unique(middle[:, 1] // BAND):
        at, y0, y1 = np.flatnonzero(middle[:, 1] // BAND == b), b * BAND - MARGIN, (b + 1) * BAND + MARGIN
        image = np.full((y1 - y0, -(-(tiff.W + 2 * MARGIN) // 4) * 4, 3), 255, np.uint8)
        inked, inside = np.zeros(image.shape[:2], bool), (slice(max(-y0, 0), min(tiff.H, y1) - y0), slice(MARGIN, MARGIN + tiff.W))
        image[inside], inked[inside] = tiff.rows(max(0, y0), min(tiff.H, y1)), ink[max(0, y0):min(tiff.H, y1)] >= 128
        points, colour = [], {}
        for k, p in xy.items():
            x, y = p[(p[:, 1] >= y0) & (p[:, 1] < y1) & (p[:, 0] >= -MARGIN) & (p[:, 0] < tiff.W + MARGIN)].T + [[MARGIN], [-y0]]
            points.append(np.column_stack([np.full(len(x), k), x, y]))
            core = (y >= MARGIN) & (y < MARGIN + BAND)
            colour[k] = curve_colour(image, inked, x[core], y[core]) if core.any() else None
        n = rows[at, 4] - rows[at, 3]
        of, j = np.repeat(np.arange(len(at)), n), np.arange(n.sum()) - np.repeat(np.cumsum(n) - n - rows[at, 3], n)
        own = np.concatenate([xy[k][j[rows[at[of], 0] == k]] for k in xy]) + (MARGIN, -y0)
        yield dict(at=at, image=image, points=np.concatenate(points), middle=np.column_stack([rows[at, 0], middle[at] + (MARGIN, -y0)]),
                   stretch=np.column_stack([of, own]), colour=np.stack([colour[k] for k in rows[at, 0]]))


def reduced(image, points, s):
    """image reduced s times (darkest pixel of every block), the pixels of every curve, the number of curves at every pixel"""
    h, w = image.shape[0] // s, image.shape[1] // s
    blocks = image.view(h, s, w, s, 3).transpose(1, 2).reshape(h, w, s * s, 3)
    darkest = (blocks.sum(3, dtype=torch.int32) * s * s + torch.arange(s * s, device=image.device)).argmin(2)
    pixels = torch.unique((points[:, 0] * h + points[:, 2] // s) * w + points[:, 1] // s)
    return blocks.gather(2, darkest[:, :, None, None].expand(-1, -1, 1, 3))[:, :, 0], pixels, torch.bincount(pixels % (h * w), minlength=h * w)


def cut(image, pixels, count, middle, stretch, s):
    """crops (n, 4, 64, 64): the image and a mask with the bits 1 stretch, 2 its curve, 4 other curves"""
    (h, w), (curve, cx, cy) = image.shape[:2], (middle // torch.tensor([1, s, s], device=image.device)).T
    grid = torch.arange(SIZE, device=image.device) - SIZE // 2
    y, x = (cy[:, None] + grid).clamp(0, h - 1)[:, :, None], (cx[:, None] + grid).clamp(0, w - 1)[:, None]
    at = y * w + x
    key = curve[:, None, None] * h * w + at
    own = pixels[torch.searchsorted(pixels, key).clamp(max=len(pixels) - 1)] == key
    bits = own.byte() * 2 + (count[at] > own).byte() * 4
    of, dx, dy = stretch[:, 0], stretch[:, 1] // s - cx[stretch[:, 0]] + SIZE // 2, stretch[:, 2] // s - cy[stretch[:, 0]] + SIZE // 2
    ok = (dx >= 0) & (dx < SIZE) & (dy >= 0) & (dy < SIZE)
    bits[of[ok], dy[ok], dx[ok]] |= 1
    return torch.cat([image[y, x].permute(0, 3, 1, 2), bits[:, None]], 1)


def crops(b, device):
    """batches of (fine crops, crops of the reduced image, colours) of the stretches of a band"""
    b = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in b.items()}
    images = [(s, reduced(b["image"], b["points"], s)) for s in (1, 4)]
    for i in range(0, len(b["at"]), BATCH):
        own = b["stretch"][(b["stretch"][:, 0] >= i) & (b["stretch"][:, 0] < i + BATCH)] - torch.tensor([i, 0, 0], device=device)
        yield *(cut(*image, b["middle"][i:i + BATCH], own, s) for s, image in images), b["colour"][i:i + BATCH]


def training_crops(task):
    """crops of stretches in annotated windows, drawn with the number of their points that count, and the share of right ones"""
    wid, name, cell = task
    out = f"{WORK}/crops/{wid}.npz"
    if os.path.exists(out):
        return
    torch.set_num_threads(1)
    d = Drawing(parse_curves(cell))
    rated = np.concatenate([c for c in rate(d, *load_annotation(wid)) if c is not None], 1)
    rows, (right, counted) = stretches(d), (np.concatenate([[0], np.cumsum(v)]) for v in rated)
    start = np.concatenate([[0], np.cumsum([0 if s is None else len(s.pts) for s in d.samples])])[rows[:, 0]]
    right, counted = (v[start + rows[:, 4]] - v[start + rows[:, 3]] for v in (right, counted))
    use = np.flatnonzero(counted)
    if len(use) == 0:
        return
    if len(use) > 1500:
        use = np.sort(np.random.default_rng(int(wid, 16)).choice(use, 1500, replace=False, p=counted[use] / counted[use].sum()))
    at, batches = [], []
    with TiffRows(load_meta().path[wid]) as tiff:
        for b in bands(d, rows[use], tiff, np.load(f"{WORK}/maps/{name}/{wid}.npy", mmap_mode="r")):
            at.append(b["at"])
            batches.extend(crops(b, "cpu"))
    at, (fine, coarse, colour) = use[np.concatenate(at)], (torch.cat(v).numpy() for v in zip(*batches))
    np.savez_compressed(out + ".tmp.npz", fine=fine, coarse=coarse, colour=colour, share=(right[at] / counted[at]).astype(np.float32))
    os.replace(out + ".tmp.npz", out)


# ------------------------------------------------------------------------------------------------------------- network
class Critic(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        self.fine, self.coarse = (smp.encoders.get_encoder("resnet34", in_channels=9, depth=5, weights=weights) for _ in range(2))
        self.fine.maxpool = nn.Identity()
        self.head = nn.Sequential(nn.Linear(3 * 512, 256), nn.ReLU(inplace=True), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(self, fine, coarse, colour):
        mean, std = (torch.tensor(v, device=fine.device).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        colour = ((colour.float() / 255)[:, :, None, None] - mean) / std

        def channels(x):
            masks = torch.stack([x[:, 3] >> i & 1 for i in range(3)], 1).float()
            return torch.cat([(x[:, :3].float() / 255 - mean) / std, masks, colour.expand(-1, -1, SIZE, SIZE)], 1).contiguous(
                memory_format=torch.channels_last)

        a, b = self.fine(channels(fine))[-1], self.coarse(channels(coarse))[-1]
        return self.head(torch.cat([a.mean((2, 3)), a[:, :, 1:3, 1:3].mean((2, 3)), b.mean((2, 3))], 1))[:, 0]


class Batches(IterableDataset):
    """batches of 512 crops; every worker mixes eight wells at a time"""

    def __init__(self, wells, seed):
        self.wells, self.seed = list(wells), seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng, wells, rest = np.random.default_rng(self.seed + 1000 * info.id), list(self.wells), []
        np.random.default_rng(self.seed).shuffle(wells)
        wells = wells[info.id::info.num_workers]
        for i in range(0, len(wells), 8):
            files = [np.load(f"{WORK}/crops/{w}.npz") for w in wells[i:i + 8]]
            data = [np.concatenate(rest[k:k + 1] + [f[v] for f in files]) for k, v in enumerate(("fine", "coarse", "colour", "share"))]
            order = rng.permutation(len(data[0]))
            n = len(order) if i + 8 >= len(wells) else len(order) // 512 * 512
            for j in range(0, n, 512):
                yield [torch.from_numpy(v[order[j:j + 512]]) for v in data]
            rest = [v[order[n:]] for v in data]


def train(name, epochs=5, workers=6, device=torch.device("cuda")):
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    wells = sorted(f[:-4] for f in os.listdir(f"{WORK}/crops") if f.endswith(".npz"))
    wells, valid = (wells, []) if name == "all" else split(wells, int(name))
    total = sum(len(np.load(f"{WORK}/crops/{w}.npz")["share"]) for w in wells) // 512 * epochs
    torch.manual_seed(0)
    model = Critic("imagenet").to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    warm = min(1000, total // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    rng, loss_of, step, mean = torch.Generator(device).manual_seed(0), nn.BCEWithLogitsLoss(), 0, 0.0
    for epoch in range(epochs):
        for batch in DataLoader(Batches(wells, epoch), batch_size=None, num_workers=workers, pin_memory=True, prefetch_factor=4):
            fine, coarse, colour, share = (v.to(device, non_blocking=True) for v in batch)
            for axis in (3, 2):
                flip = torch.rand(len(fine), device=device, generator=rng) < 0.5
                fine[flip], coarse[flip] = fine[flip].flip(axis), coarse[flip].flip(axis)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(fine, coarse, colour)
            loss = loss_of(out.float(), share)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step < total - 1:
                schedule.step()
            step, mean = step + 1, mean + (loss.detach() - mean) * 0.01
            if step % 500 == 0:
                print(f"critic {name}: step {step} of {total}, loss {float(mean):.4f}", flush=True)
    if valid:
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            losses = [loss_of(model(*(v.to(device) for v in batch[:3])).float(), batch[3].to(device)).item()
                      for batch in DataLoader(Batches(valid, 0), batch_size=None, num_workers=2)]
        print(f"critic {name}: loss {np.mean(losses):.4f} on {len(valid)} other wells")
    torch.save(model.state_dict(), f"{WORK}/models/critic_{name}.pt")


# ------------------------------------------------------------------------------------------------------------- scores
class Wells(IterableDataset):
    """the bands of every well, then its scores: those of an older answer in the windows that did not change, nan elsewhere"""

    def __init__(self, tasks, name):
        self.tasks, self.name = tasks, name

    def __iter__(self):
        torch.set_num_threads(1)
        info, meta = torch.utils.data.get_worker_info(), load_meta()
        for wid, cell, old_cell in self.tasks[info.id::info.num_workers]:
            d = Drawing(parse_curves(cell))
            rows = stretches(d)
            scores = np.full(len(rows), np.nan, np.float32)
            if old_cell is not None:
                old, known = Drawing(parse_curves(old_cell)), np.load(f"{WORK}/critic/{self.name}/filled/{wid}.npy")
                first, old_first = (np.searchsorted(r[:, 1], np.arange(len(x.parts) + 1)) for r, x in ((rows, d), (stretches(old), old)))
                for i, j in d.unchanged(old, first, old_first):
                    scores[i] = known[j]
            new = np.flatnonzero(np.isnan(scores))
            with TiffRows(meta.path[wid]) as tiff:
                for b in bands(d, rows[new], tiff, np.load(f"{WORK}/maps/{self.name}/{wid}.npy", mmap_mode="r")):
                    yield wid, new[b["at"]], b
            yield wid, None, scores


@torch.no_grad()
def score(name, step, workers=8, device=torch.device("cuda")):
    """after the first step only the windows in which the curves changed since then get new scores"""
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    out = f"{WORK}/critic/{name}/{step}"
    os.makedirs(out, exist_ok=True)
    cells = read_answers(f"{WORK}/answers/{name}/{step}.csv.zip")
    old = read_answers(f"{WORK}/answers/{name}/filled.csv.zip") if step != "filled" else {}
    todo = sorted((w for w in cells if not os.path.exists(f"{out}/{w}.npy")), key=lambda w: -len(cells[w]))
    for critic in range(5) if name in FOLDS else ["all"]:
        model = Critic()
        model.load_state_dict(torch.load(f"{WORK}/models/critic_{critic}.pt", map_location="cpu"))
        model = model.to(device).to(memory_format=torch.channels_last).eval()
        tasks, found = [(w, cells[w], old.get(w)) for w in todo if critic in ("all", fifth(w))], {}
        for wid, at, b in DataLoader(Wells(tasks, name), batch_size=None, num_workers=workers, collate_fn=lambda x: x):
            if at is not None:
                q = []
                for x in crops(b, device):
                    n = len(x[0])
                    x = [torch.cat([v, v.new_zeros(-n % 256, *v.shape[1:])]) for v in x]  # few batch sizes
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        q.append(torch.sigmoid(model(*x).float())[:n])
                found.setdefault(wid, []).append((at, torch.cat(q).cpu().numpy()))
                continue
            for i, q in found.pop(wid, []):
                b[i] = q
            assert not np.isnan(b).any(), wid
            np.save(f"{out}/{wid}.tmp.npy", b)
            os.replace(f"{out}/{wid}.tmp.npy", f"{out}/{wid}.npy")


def on_segments(d, scores):
    """score at the middle of every segment of a drawing, between the middles of the stretches"""
    rows, out = stretches(d), np.full(len(d.length), np.nan, np.float32)
    cuts = np.searchsorted(rows[:, 1], np.arange(len(d.parts) + 1))
    for (_, a), o, i, j in zip(d.parts, d.first, cuts[:-1], cuts[1:]):
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
        out[o:o + len(a) - 1] = np.interp(0.5 * (s[:-1] + s[1:]), rows[i:j, 2] - rows[i, 3], scores[i:j].astype(float))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["crops", "train", "score"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("step", nargs="?")
    a = ap.parse_args()
    if a.command == "crops":
        os.makedirs(f"{WORK}/crops", exist_ok=True)
        run_pool(training_crops, [(w, f, c) for f in FOLDS for w, c in read_answers(f"{WORK}/answers/{f}/filled.csv.zip").items()])
    elif a.command == "train":
        train(a.name)
    else:
        score(a.name, a.step)


if __name__ == "__main__":
    main()
