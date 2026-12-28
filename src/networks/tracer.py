"""Seeded tracer: the head of the query decoder with a seed point on a curve in place of a learned query. It follows the curve
through all rows of the tile and says whether the seed lies on a curve at all."""
import torch
import torch.nn.functional as F
from torch import nn

from networks.decoder import MLP, PX, ROW_STEP, WIDTH, D, QueryHead, column_code, sine_embed, soft_columns


class TracerHead(QueryHead):
    def __init__(self):
        super().__init__()
        del self.qfeat, self.qpos
        self.prompt = MLP(D + WIDTH, WIDTH, WIDTH, 3)
        self.pnorm = nn.LayerNorm(WIDTH)
        self.skip = nn.Linear(D, D + PX, bias=False)  # direct path from the pixel under the seed to the curve vector
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.weight[:D] = 0.25 * torch.eye(D)

    def trace(self, fine, mems, xy):
        """fine, mems: features of one crop; xy: its seeds"""
        pos = torch.cat([sine_embed(xy[:, 1].float() + 0.5, WIDTH // 2), sine_embed(xy[:, 0].float() + 0.5, WIDTH // 2)], -1)
        f = sample_bilinear(fine[0], xy).float()
        q = self.pnorm(self.prompt(torch.cat([f, pos], -1)))[None]
        return self.run_layers(q, pos[None].to(q.dtype), mems, skip=self.skip(f)[None])

    def forward(self, unet_out, levels, seeds):
        fine, mems = self.features(unet_out, levels)
        return fine, [self.trace(fine[b:b + 1], [(m[b:b + 1], pe) for m, pe in mems], s[:, :2]) if len(s) else None for b, s in enumerate(seeds)]


def sample_bilinear(f, xy):
    """features (C, H, W) at the points x, y"""
    H, W = f.shape[1:]
    x, y = xy[:, 0].float().clamp(0, W - 1), xy[:, 1].float().clamp(0, H - 1)
    x0, y0 = x.floor().clamp(max=max(W - 2, 0)).long(), y.floor().clamp(max=max(H - 2, 0)).long()
    x1, y1 = (x0 + 1).clamp(max=W - 1), (y0 + 1).clamp(max=H - 1)
    fx, fy = (x - x0).to(f.dtype), (y - y0).to(f.dtype)
    top = f[:, y0, x0] * (1 - fx) + f[:, y0, x1] * fx
    bottom = f[:, y1, x0] * (1 - fx) + f[:, y1, x1] * fx
    return (top * (1 - fy) + bottom * fy).transpose(0, 1)


def tracer_loss(head, fine, outs, seeds, X, valid, row_off):
    """Column, presence and validity losses after every layer. seeds: per crop (x, y, index of the curve or -1);
    X: (crop, curve, row) annotated columns, valid: (crop, row, column) annotated area"""
    bce = F.binary_cross_entropy_with_logits
    B, _, H, W = fine.shape
    dev = fine.device
    rows = torch.arange(row_off, H, ROW_STEP, device=dev)
    code, xs = column_code(W, dev), torch.arange(W, device=dev, dtype=torch.float32)
    n_layers = max((len(o) for o in outs if o is not None), default=0)
    if n_layers == 0:
        return fine.sum() * 0, {}
    names = ("column", "presence", "presence_off", "valid")
    num = [{k: torch.zeros((), device=dev) for k in names} for _ in range(n_layers)]
    den = [{k: torch.zeros((), device=dev) for k in names} for _ in range(n_layers)]
    for b in range(B):
        if outs[b] is None:
            continue
        cid = seeds[b][:, 2].long()
        on = cid >= 0
        f, V, Xb = fine[b:b + 1, :, rows].float(), valid[b][rows].bool(), X[b][:, rows].float()
        xt = Xb[cid.clamp(min=0)].masked_fill(~on[:, None], float("nan"))
        has = ~torch.isnan(xt)
        x0 = torch.nan_to_num(xt, nan=0.0)
        seen = V.gather(1, x0.round().long().clamp(0, W - 1).T).T & has
        cols, w = soft_columns(x0, W)
        for (val, e, bias), n, d in zip(outs[b], num, den):
            lg = head.row_logits(e.float(), f, code)[0]
            lse = lg.logsumexp(-1)
            pres = head.presence(lg[None], bias.float(), lse[None])[0]
            ce = lse - (w * lg.gather(2, cols)).sum(-1)
            with torch.no_grad():
                xhat = torch.einsum("shw,w->sh", torch.exp(lg - lse[..., None]), xs)
                R = seen | (~has & V.gather(1, xhat.round().long().clamp(0, W - 1).T).T)
                r_on, r_off = (R & on[:, None]).float(), (R & ~on[:, None]).float()
            c = bce(pres, has.float(), reduction="none")
            for k, v, m in (("column", (ce * seen).sum(), seen.sum()), ("presence", (c * r_on).sum(), r_on.sum()),
                            ("presence_off", (c * r_off).sum(), r_off.sum()),
                            ("valid", bce(val[0].float(), on.float(), reduction="sum"), len(on))):
                n[k], d[k] = n[k] + v, d[k] + m
    parts = [{k: n[k] / d[k].clamp(min=1) for k in names} for n, d in zip(num, den)]
    total = sum(p["column"] + p["presence"] + 0.5 * p["presence_off"] + p["valid"] for p in parts)
    return total / n_layers, {k: v.detach() for k, v in parts[-1].items()}
