"""Trains one U-Net on 1024 x 1024 crops. networks/train_all.py has the settings of every network."""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from networks.crops import UnetCrops, load_wells, seed_worker
from networks.unet import build_unet, cosine_lr, model_file, normalise, save


def ink_loss(logits, target, valid):
    """cross-entropy + dice inside the annotated area"""
    t, v = target.float(), valid.float()
    bce = (F.binary_cross_entropy_with_logits(logits, t, reduction="none") * v).sum() / v.sum().clamp(min=1)
    p = torch.sigmoid(logits) * v
    return bce + 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * v).sum() + 1)


def embedding_loss(emb, ids, dv=0.5, dd=1.5, max_px=40000):
    """discriminative loss: pixels of one curve close together (pull), means of two curves apart (push)"""
    B, D = emb.shape[:2]
    lab = ids.reshape(B, -1)
    pos = lab > 0
    npos = pos.sum(1)
    p = (max_px / npos.clamp(min=1).float()).clamp(max=1.0)
    bi, pi = torch.nonzero(pos & (npos >= 10)[:, None] & (torch.rand(lab.shape, device=lab.device) < p[:, None]), as_tuple=True)
    if bi.numel() == 0:
        return emb.sum() * 0, emb.sum() * 0, emb.sum() * 0
    e = emb.reshape(B, D, -1)[bi, :, pi]
    uniq, inv = torch.unique(bi.long() * 65536 + lab[bi, pi].long(), return_inverse=True)
    C, crop = uniq.numel(), uniq // 65536
    n = torch.bincount(inv, minlength=C).float()
    mu = torch.zeros(C, D, device=e.device).index_add_(0, inv, e) / n[:, None]
    pull = torch.zeros(C, device=e.device).index_add_(0, inv, torch.clamp((e - mu[inv]).norm(dim=1) - dv, min=0) ** 2) / n
    n_curves = torch.bincount(crop, minlength=B).float()

    def per_crop(v):
        return torch.zeros(B, device=e.device).index_add_(0, crop, v)

    same = (crop[:, None] == crop[None, :]) & ~torch.eye(C, dtype=torch.bool, device=e.device)
    push = torch.where(same, torch.clamp(2 * dd - torch.cdist(mu, mu), min=0) ** 2, torch.zeros((), device=e.device))
    pull = per_crop(pull) / n_curves.clamp(min=1)
    push = per_crop(push.sum(1)) / per_crop(same.sum(1).float()).clamp(min=1)
    size = per_crop(mu.norm(dim=1)) / n_curves.clamp(min=1)
    w = (n_curves > 0).float()
    return tuple((v * w).sum() / w.sum().clamp(min=1) for v in (pull, push, size))


def start_weights(model, name):
    """weights of a finished network; output channels that it does not have keep their initial values"""
    own, new = model.state_dict(), {}
    for k, v in torch.load(model_file(name), map_location="cpu", weights_only=True)["weights"].items():
        new[k] = v if own[k].shape == v.shape else torch.cat([v, own[k][len(v):]])
    model.load_state_dict(new, strict=False)
    print(f"start from {name}: {len(new)} tensors", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--parts", required=True, help="training batches")
    ap.add_argument("--val_parts", default="b12")
    ap.add_argument("--init", default="", help="network to start from; default: ImageNet encoder")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--rnn", type=int, default=1)
    ap.add_argument("--emb_dim", type=int, default=8)
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--soft_sigma", type=float, default=0.0, help="ink target: 0 = drawn lines of 3 px, else a Gaussian around the line")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--n_val", type=int, default=96)
    ap.add_argument("--keep_best", type=int, default=0, help="1: keep the weights of the best evaluation, not the last ones")
    ap.add_argument("--grad_ckpt", type=int, default=0, help="1: less GPU memory, about 25 %% slower")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda")
    np.random.seed(a.seed * 1000)
    torch.manual_seed(a.seed * 1000)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    targets = dict(count=bool(a.count), soft_sigma=a.soft_sigma)
    dl = torch.utils.data.DataLoader(UnetCrops(load_wells(a.parts), **targets), batch_size=a.bs, num_workers=a.workers, pin_memory=True,
                                     drop_last=True, persistent_workers=True, prefetch_factor=4, worker_init_fn=seed_worker)
    val = torch.utils.data.DataLoader(UnetCrops(load_wells(a.val_parts), augment=False, length=a.n_val, seed=1234, **targets),
                                      batch_size=a.bs, num_workers=8)
    cfg = dict(rnn=a.rnn, encoder=a.encoder, emb_dim=a.emb_dim, count=a.count)
    model = build_unet(cfg, pretrained=True)
    if a.grad_ckpt:
        for m in model.modules():
            if hasattr(m, "grad_checkpointing") and not type(m).__name__.startswith("Feature"):
                m.grad_checkpointing = True
    if a.init:
        start_weights(model, a.init)
    model = model.to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, a.steps, 500))
    step, best, state = 0, 1e9, model_file(f"resume/{a.name}")
    if os.path.exists(state):  # continue an interrupted training
        ck = torch.load(state, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck["best"]
        print(f"continue at step {step}", flush=True)
    os.makedirs(os.path.dirname(state), exist_ok=True)

    def losses(img, target, valid, ids):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(normalise(img, dev))
        out, target, valid = out.float(), target.to(dev, non_blocking=True), valid.to(dev, non_blocking=True)
        ink = target[:, -1:].float() / 254.0 if a.soft_sigma > 0 else target[:, :1]
        part = dict(ink=ink_loss(out[:, :1], ink, valid))
        if a.emb_dim:
            part["pull"], part["push"], size = embedding_loss(out[:, 1:1 + a.emb_dim], ids.to(dev, non_blocking=True).long())
            part["size"] = 0.001 * size
        if a.count:
            on = ((target[:, :1] > 0) & (valid > 0)).float()
            part["count"] = 0.5 * (F.smooth_l1_loss(out[:, -1:], target[:, 1:2].float(), reduction="none") * on).sum() / on.sum().clamp(min=1)
        return part, out[:, :1] > 0, target[:, :1].bool() & valid.bool(), valid.bool()

    it, t0, first = iter(dl), time.time(), step
    while step < a.steps:
        model.train()
        part = losses(*next(it))[0]
        opt.zero_grad(set_to_none=True)
        sum(part.values()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 100 == 0:
            print(f"step {step} " + " ".join(f"{k} {float(v):.4f}" for k, v in part.items()) + f" {(time.time() - t0) / (step - first):.3f} s/step", flush=True)
        if step % a.eval_every and step != a.steps:
            continue
        model.eval()
        tp, n_pred, n_true, emb = 0, 0, 0, 0.0
        with torch.no_grad():
            for batch in val:
                part, pred, true, valid = losses(*batch)
                tp, n_pred, n_true = tp + (pred & true).sum().item(), n_pred + (pred & valid).sum().item(), n_true + true.sum().item()
                emb += float(part.get("pull", 0) + part.get("push", 0)) * len(batch[0]) / a.n_val
        f1 = 2 * tp / max(n_pred + n_true, 1)
        print(f"evaluation at step {step}: ink F1 {f1:.4f}, pull + push {emb:.4f}", flush=True)
        if not a.keep_best or 1 - f1 + emb < best:
            best = 1 - f1 + emb
            torch.save(dict(cfg=cfg, weights=model.state_dict(), step=step), model_file(a.name) + ".tmp")
        save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, best=best), state)
    os.replace(model_file(a.name) + ".tmp", model_file(a.name))
    os.remove(state)


if __name__ == "__main__":
    main()
