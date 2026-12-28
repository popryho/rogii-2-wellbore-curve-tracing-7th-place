"""Query decoder: 32 learned queries look at an image tile of up to 1728 columns and 1600 + 2 * 128 rows. Each query returns one
curve: a validity, and for every row the probability that the curve is present and a distribution over the columns."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from networks.unet import build_unet, model_file

D, PX, WIDTH, QUERIES, LAYERS = 64, 16, 256, 32, 6  # pixel features, column code, transformer width, queries, layers
SCALES, CHANNELS = (0, 1, 2), (256, 128, 64, 32, 16)  # decoder levels used as memory, channels of all decoder levels
UNET_OUT = 10  # output channels of the U-Net: ink, 8 x embedding, count
ROW_STEP = 4  # the loss uses every 4th row
TAPS = torch.arange(-3, 4)


def curve_rows(curves, y0, x0, h, w, min_rows=1):
    """mean column of every curve in the rows of a crop (nan: absent), and the index of the curve"""
    out, src = [], []
    for k, parts in enumerate(curves):
        sx, cnt = np.zeros(h), np.zeros(h)
        for a in parts:
            if len(a) < 2:
                continue
            a = np.asarray(a, np.float64)
            sa, sb = a[:-1, 1], a[1:, 1]
            idx = np.flatnonzero((np.minimum(sa, sb) <= y0 + h + 1) & (np.maximum(sa, sb) >= y0 - 1))
            if len(idx) == 0:
                continue
            b = a[idx[0]:idx[-1] + 2]
            if b[:, 0].max() < x0 - 1 or b[:, 0].min() > x0 + w:
                continue
            s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(b, axis=0).T))])
            t = np.append(np.arange(0.0, s[-1], 0.5), s[-1])
            px, py = np.interp(t, s, b[:, 0]) - x0, np.interp(t, s, b[:, 1]) - y0
            r = np.round(py).astype(np.int64)
            ok = (r >= 0) & (r < h) & (px >= 0) & (px <= w - 1)
            sx += np.bincount(r[ok], weights=px[ok], minlength=h)
            cnt += np.bincount(r[ok], minlength=h)
        if (cnt > 0).sum() >= min_rows:
            out.append(np.where(cnt > 0, sx / np.maximum(cnt, 1), np.nan))
            src.append(k)
    return np.array(out, np.float32).reshape(-1, h), np.array(src, np.int64)


# ---------------------------------------------------------------------------------------------------------------- model
def sine_embed(coords, dim, min_wl=4.0, max_wl=4096.0):
    n = dim // 2
    k = torch.arange(n, device=coords.device, dtype=torch.float32)
    wl = min_wl * (max_wl / min_wl) ** (k / max(n - 1, 1))
    ang = coords.float()[..., None] * (2 * math.pi / wl)
    return torch.cat([ang.sin(), ang.cos()], -1)


def pos2d(h, w, stride, dim, device):
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * stride
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * stride
    py, px = sine_embed(ys, dim // 2), sine_embed(xs, dim - dim // 2)
    return torch.cat([py[:, None].expand(h, w, -1), px[None].expand(h, w, -1)], -1).reshape(h * w, dim)


def column_code(W, device):
    return sine_embed(torch.arange(W, device=device, dtype=torch.float32), PX, min_wl=64.0)


class MLP(nn.Module):
    def __init__(self, din, dh, dout, n):
        super().__init__()
        dims = [din] + [dh] * (n - 1) + [dout]
        self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.gelu(layer(x))
        return self.layers[-1](x)


class QueryLayer(nn.Module):
    """cross-attention to the image, self-attention, feed-forward"""

    def __init__(self, d, nhead=8, ffn=1024):
        super().__init__()
        self.cross = nn.MultiheadAttention(d, nhead, batch_first=True)
        self.self_attn = nn.MultiheadAttention(d, nhead, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, q, qpos, mem, mpos):
        q = self.n1(q + self.cross(q + qpos, mem + mpos, mem, need_weights=False)[0])
        h = q + qpos
        q = self.n2(q + self.self_attn(h, h, q, need_weights=False)[0])
        return self.n3(q + self.ffn(q))


class QueryHead(nn.Module):
    """A query becomes a vector; its product with the pixel features of a row gives the column distribution of that row."""

    def __init__(self):
        super().__init__()
        d = WIDTH
        self.pix = nn.Sequential(nn.Conv2d(CHANNELS[4] + UNET_OUT + CHANNELS[3], D, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(D, D, 3, padding=1), nn.GELU(), nn.Conv2d(D, D, 1))
        self.mem_proj = nn.ModuleList([nn.Conv2d(CHANNELS[s], d, 1) for s in SCALES])
        self.level = nn.Embedding(len(SCALES), d)
        self.qfeat = nn.Embedding(QUERIES, d)
        self.qpos = nn.Embedding(QUERIES, d)
        self.layers = nn.ModuleList([QueryLayer(d) for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(d)
        self.cls = nn.Linear(d, 1)
        self.emb = MLP(d, d, D + PX, 3)
        self.pbias = nn.Linear(d, 1)
        self.pres = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.constant_(self.cls.bias, -1.5)
        nn.init.normal_(self.emb.layers[-1].weight, std=1e-3)
        nn.init.zeros_(self.emb.layers[-1].bias)

    def features(self, unet_out, levels):
        """pixel features at full resolution and the memory of the transformer: one (values, positions) pair per scale"""
        s1, s2 = levels[4], levels[3]
        fine = self.pix(torch.cat([s1, unet_out, F.interpolate(s2, size=s1.shape[2:], mode="bilinear", align_corners=False)], 1))
        mems = []
        for i, s in enumerate(SCALES):
            f = self.mem_proj[i](levels[s])
            h, w = f.shape[2:]
            pe = pos2d(h, w, fine.shape[2] // h, f.shape[1], f.device).to(f.dtype)[None]
            mems.append((f.flatten(2).transpose(1, 2) + self.level.weight[i].to(f.dtype), pe))
        return fine, mems

    def run_layers(self, q, qpos, mems, skip=None):
        """(validity logit, curve vector, presence bias) after every layer"""
        outs = []
        for i, layer in enumerate(self.layers):
            q = layer(q, qpos, *mems[i % len(mems)])
            o = self.norm(q)
            e = self.emb(o)
            outs.append((self.cls(o).squeeze(-1), e if skip is None else e + skip.to(e.dtype), self.pbias(o).squeeze(-1)))
        return outs

    def forward(self, unet_out, levels):
        fine, mems = self.features(unet_out, levels)
        B = fine.shape[0]
        return fine, self.run_layers(self.qfeat.weight[None].expand(B, -1, -1), self.qpos.weight[None].expand(B, -1, -1), mems)

    def row_logits(self, e, fine, code):
        """logits over the columns: (curve, row, column)"""
        lg = torch.einsum("bnd,bdhw->bnhw", e[..., :D], fine)
        return lg + torch.einsum("bnp,wp->bnw", e[..., D:], code)[:, :, None, :]

    def presence(self, lg, bias, lse):
        """logit that the curve is present in a row, from the height and the total of the column logits"""
        z = torch.stack([lg.amax(-1), lse - math.log(lg.shape[-1])], -1) * 0.1
        return self.pres(z).squeeze(-1) + bias[..., None]


class CurveModel(nn.Module):
    """U-Net + head. freeze: 1 = the whole U-Net is fixed, 2 = its encoder, 0 = nothing"""

    def __init__(self, unet, head, freeze=1):
        super().__init__()
        self.unet, self.head, self.freeze = unet, head, freeze
        for n, p in unet.named_parameters():
            p.requires_grad_(freeze == 0 or freeze == 2 and n.startswith(("decoder", "segmentation_head")))

    def train(self, mode=True):
        super().train(mode)
        self.unet.eval()  # batch norm statistics stay fixed
        if mode and self.freeze == 0:
            for m in self.unet.modules():
                if isinstance(m, nn.RNNBase):  # cuDNN needs training mode for the backward pass
                    m.train()
        return self

    def image_features(self, x):
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.freeze == 0):
            f = self.unet.encode(x)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.freeze != 1):
            return self.unet.decode_levels(f)

    def forward(self, x, *prompts):
        return self.head(*self.image_features(x), *prompts)


def load_curve_model(name, head_cls=QueryHead):
    ck = torch.load(model_file(name), map_location="cpu", weights_only=True)
    model = CurveModel(build_unet(ck["cfg"]), head_cls())
    model.unet.load_state_dict(ck["unet"])
    model.head.load_state_dict(ck["head"])
    return model.eval()


# ----------------------------------------------------------------------------------------------------------------- loss
def soft_columns(x, W, sigma=1.0):
    """7 columns around x and their Gaussian weights: the target of the column cross-entropy"""
    cols = (x.round().long()[..., None] + TAPS.to(x.device)).clamp(0, W - 1)
    w = torch.exp(-(cols.float() - x[..., None]) ** 2 / (2 * sigma ** 2))
    return cols, w / w.sum(-1, keepdim=True)


def query_loss(head, fine, outs, X, valid, row_off):
    """Hungarian matching of queries and annotated curves after every layer, then column, presence and validity losses.
    X: (crop, curve, row) annotated columns, valid: (crop, row, column) annotated area"""
    bce = F.binary_cross_entropy_with_logits
    B, _, H, W = fine.shape
    dev = fine.device
    rows = torch.arange(row_off, H, ROW_STEP, device=dev)
    fine, X, valid = fine[:, :, rows].float(), X[:, :, rows].float(), valid[:, rows].bool()
    M, H = X.shape[1:]
    has = ~torch.isnan(X)
    x0 = torch.nan_to_num(X, nan=0.0)
    xi = x0.round().long().clamp(0, W - 1)
    seen = valid.gather(2, xi.transpose(1, 2)).transpose(1, 2) & has  # row of a curve inside the annotated area
    usable = seen.sum(-1) >= 4
    n_seen = seen.sum(-1).clamp(min=1).float()
    code, xs = column_code(W, dev), torch.arange(W, device=dev, dtype=torch.float32)
    layers, costs = [], []
    for cls, e, bias in outs:
        cls, e, bias = cls.float(), e.float(), bias.float()
        N = cls.shape[1]
        lg = head.row_logits(e, fine, code)
        lse = lg.logsumexp(-1)
        pres = head.presence(lg, bias, lse)
        with torch.no_grad():
            xhat = torch.einsum("bnhw,w->bnh", torch.exp(lg - lse[..., None]), xs)
            inside = valid.gather(2, xhat.round().long().clamp(0, W - 1).transpose(1, 2)).transpose(1, 2)
            s = seen[:, None]
            c_dx = ((xhat[:, :, None] - x0[:, None]).abs().clamp(max=50.0) * s).sum(-1) / n_seen[:, None] / 50.0
            g = lg.gather(3, xi.transpose(1, 2)[:, None].expand(B, N, H, M)).permute(0, 1, 3, 2)
            c_ce = ((lse[:, :, None] - g).clamp(max=20.0) * s).sum(-1) / n_seen[:, None] / 20.0
            R = s | ((~has)[:, None] & inside[:, :, None])
            c_pres = bce(pres[:, :, None].expand(B, N, M, H), has[:, None].float().expand(B, N, M, H), reduction="none")
            c_pres = (c_pres * R).sum(-1) / R.sum(-1).clamp(min=1)
            costs.append(c_dx + c_ce + c_pres - torch.sigmoid(cls)[:, :, None])
        layers.append((cls, lg, lse, pres, inside, R))
    costs, use = torch.stack(costs).cpu().numpy(), usable.cpu().numpy()
    total = fine.new_zeros((), dtype=torch.float32)
    for cost, (cls, lg, lse, pres, inside, R) in zip(costs, layers):
        match = []
        for b in range(B):
            cols = np.flatnonzero(use[b])
            if len(cols):
                match += [(b, q, cols[c]) for q, c in zip(*linear_sum_assignment(cost[b][:, cols]))]
        bi, qi, gi = torch.as_tensor(np.asarray(match, np.int64).reshape(-1, 3).T, device=dev)
        free = torch.ones(cls.shape, dtype=torch.bool, device=dev)
        free[bi, qi] = False
        if len(match):
            cols, w = soft_columns(x0[bi, gi], W)
            ce = lse[bi, qi] - (w * lg[bi, qi].gather(2, cols)).sum(-1)
            on = seen[bi, gi].float()
            l_ce = (ce * on).sum() / on.sum().clamp(min=1)
            r = R[bi, qi, gi].float()
            l_pres = (bce(pres[bi, qi], has[bi, gi].float(), reduction="none") * r).sum() / r.sum().clamp(min=1)
        else:
            l_ce = l_pres = lg.sum() * 0
        r = (inside & free[..., None]).float()
        l_free = (bce(pres, torch.zeros_like(pres), reduction="none") * r).sum() / r.sum().clamp(min=1)
        t = (~free).float()
        w = torch.where(t > 0, torch.ones_like(t), torch.full_like(t, 0.2))
        l_cls = (bce(cls, t, reduction="none") * w).sum() / w.sum()
        total = total + l_ce + l_pres + 0.5 * l_free + l_cls
    return total / len(outs), dict(column=l_ce.detach(), presence=l_pres.detach(), valid=l_cls.detach(), matched=len(match))


# ------------------------------------------------------------------------------------------------------------- read-out
@torch.no_grad()
def read_out(head, fine, out, k=8, chunk=8):
    """of one crop: validity (n), best column (n, row), presence (n, row), and per row the k highest peaks of the column
    distribution with their mass"""
    with torch.autocast("cuda", enabled=False):
        cls, e, bias = (t.float() for t in out)
        W, fine, code, taps = fine.shape[-1], fine.float(), column_code(fine.shape[-1], fine.device), TAPS.to(fine.device)
        parts = []
        for q in range(0, cls.shape[1], chunk):
            lg = head.row_logits(e[:, q:q + chunk], fine, code)[0]
            n, H = lg.shape[:2]
            lse = lg.logsumexp(-1)
            pres = torch.sigmoid(head.presence(lg[None], bias[:, q:q + chunk], lse[None]))[0]
            cols = (lg.argmax(-1)[..., None] + taps).clamp(0, W - 1)
            x = (torch.softmax(lg.gather(-1, cols), -1) * cols.float()).sum(-1)
            prob = torch.exp(lg - lse[..., None])
            mass = F.avg_pool1d(prob.reshape(-1, 1, W), 7, stride=1, padding=3).reshape(n, H, W) * 7
            peak = mass == F.max_pool1d(mass.reshape(-1, 1, W), 15, stride=1, padding=7).reshape(n, H, W)
            pm, idx = torch.where(peak, mass, torch.zeros_like(mass)).topk(k, -1)
            cols = (idx[..., None] + taps).clamp(0, W - 1)
            w = prob.gather(-1, cols.reshape(n, H, -1)).reshape(n, H, k, 7)
            px = (w * cols.float()).sum(-1) / w.sum(-1).clamp(min=1e-12)
            parts.append((x, pres, px, pm))
        x, pres, px, pm = (torch.cat(v).cpu().numpy() for v in zip(*parts))
        return dict(valid=torch.sigmoid(cls[0]).cpu().numpy(), x=x, pres=pres, peak_x=px, peak_mass=pm.astype(np.float16))


def tile_columns(W, tile=1728, stride=864):
    """overlapping tiles (x0, x1) of a wide image; a curve belongs to the tile whose core (lo, hi) holds it"""
    if W <= tile:
        return [(0, W, -np.inf, np.inf)]
    n = int(np.ceil((W - tile) / stride)) + 1
    x0s = np.round(np.linspace(0, W - tile, n)).astype(int)
    mid = (x0s[:-1] + x0s[1:] + tile) / 2
    return [(int(x0), int(x0) + tile, lo, hi) for x0, lo, hi in zip(x0s, [-np.inf, *mid], [*mid, np.inf])]


# ------------------------------------------------------------------------------------------------------------- decoding
def best_path(peak_x, peak_mass, lam=0.05, cap=200.0):
    """Viterbi path through the peaks of every curve: mass of the peaks against sideways jumps"""
    Q, H, k = peak_x.shape
    em = -np.log(np.maximum(peak_mass.astype(np.float32), 1e-6))
    cost, back = em[:, 0].copy(), np.zeros((Q, H, k), np.int16)
    for y in range(1, H):
        tot = cost[:, None, :] + lam * np.minimum(np.abs(peak_x[:, y, :, None] - peak_x[:, y - 1, None, :]), cap)
        j = tot.argmin(-1)
        back[:, y] = j
        cost = em[:, y] + np.take_along_axis(tot, j[..., None], -1)[..., 0]
    path = np.zeros((Q, H), np.int64)
    path[:, -1] = cost.argmin(-1)
    for y in range(H - 1, 0, -1):
        path[:, y - 1] = back[np.arange(Q), y, path[:, y]]
    return np.take_along_axis(peak_x, path[..., None], -1)[..., 0]


def runs_of(mask):
    e = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return list(zip(e[::2], e[1::2]))


def rows_to_parts(x, on, y0, gap=0, jump=0, min_len=50):
    """integer polylines of the rows that are on: closes short gaps, cuts at jumps, drops short pieces"""
    on = on.copy()
    if gap:
        for s, e in runs_of(~on):
            if s > 0 and e < len(on) and e - s <= gap:
                on[s:e] = True
    parts = []
    for s, e in runs_of(on):
        cuts = [s, *(np.flatnonzero(np.abs(np.diff(x[s:e])) > jump) + s + 1 if jump else []), e]
        parts += [np.column_stack([np.round(x[a:b]), np.arange(a, b) + y0]).astype(np.int64) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= min_len]
    return parts


def count_along(count_map, x, on):
    """number of overlapping curves that the U-Net sees along a track"""
    ys = np.flatnonzero(on)
    if not len(ys):
        return 1
    W = count_map.shape[1]
    xi = np.clip(np.round(x[ys]).astype(int), 0, W - 1)
    v = np.max(np.stack([count_map[ys, np.clip(xi + d, 0, W - 1)] for d in range(-2, 3)]), 0) / 16.0
    return int(np.clip(np.floor(np.median(v) + 0.4), 1, 8))


def decode_queries(o, y0, lo, hi, count_map):
    """curves of the queries of one window (rows lo..hi of the image rows from y0 on). A query that repeats a better one is
    dropped, unless the count map shows several curves there; a curve counts only in the tile whose core holds it."""
    keep = np.flatnonzero(o["valid"] > 0.9)
    keep = keep[np.argsort(-o["valid"][keep])]
    X = o["x"].copy()
    if len(keep):
        X[keep] = best_path(o["peak_x"][keep], o["peak_mass"][keep])
    curves, kept = [], []
    for q in keep:
        x, on = X[q], o["pres"][q].astype(np.float32) > 0.5
        on[:lo] = on[hi:] = False
        same = sum(1 for on2, x2 in kept if on.any() and (np.abs(x[on & on2] - x2[on & on2]) <= 4.5).sum() >= 0.9 * on.sum())
        if same and same + 1 > count_along(count_map, x, on):
            continue
        parts = rows_to_parts(x, on, y0, jump=100)
        if not parts or not o["core"][q][0] <= np.median(np.concatenate([p[:, 0] for p in parts])) < o["core"][q][1]:
            continue
        kept.append((on, x))
        curves.append(parts)
    return curves
