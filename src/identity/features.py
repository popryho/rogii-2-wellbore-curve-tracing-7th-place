"""Evidence for an edit: colour, stroke, embedding and ink on both lines of a stretch, curve counts, the path at its ends, other sources."""
import cv2
import numpy as np

from identity.swaps import NEAR, touched
from matching import WINDOW
from router.tracks import IMAGE_TYPES

INK = 60  # darkness of a pixel that counts as ink
BOTH = ("col_score", "col_score2", "col_local", "ext_score", "v_cross", "v_straight", "v_k", "v_p", "cp_surk", "cp_defp", "np0", "prob_p",
        "dE_own_ownp", "cvote_k", "cvote_p", "style_k", "style_p", "cov_k", "e_score", "e_score2", "evote_k", "evote_p", "e_jump", "e_sep")


def rows(a, b):
    m = np.zeros(WINDOW, bool)
    m[max(0, a):max(0, b)] = True
    return m


def mean(v):
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def distance(a, b):
    return float(np.linalg.norm(a - b)) if a is not None and b is not None else np.nan


def compared(a, b):
    """-1: a is smaller, 1: b is smaller"""
    return (a - b) / (a + b + 1e-6) if np.isfinite(a) and np.isfinite(b) else np.nan


def colour_distance(a, b):
    return float(np.sqrt(((a["median"] - b["median"]) ** 2).sum())) if a and b else np.nan


def closer(v, own, other):
    """share of the values that are closer to `other` than to `own`"""
    return float((np.linalg.norm(v - other, axis=1) < np.linalg.norm(v - own, axis=1)).mean())


def curvature(x):
    d = np.abs(np.diff(x, 2)) if np.isfinite(x).sum() >= 3 else np.zeros(0)
    d = d[np.isfinite(d)]
    return (float(d.mean()), float(d.max())) if len(d) else (np.nan, np.nan)


def continued(x, r, to):
    """mean distance of the values `to` from the straight line through the rows r: a function of the other line"""
    r = r[np.isfinite(x[r])]
    if len(r) < 5:
        return lambda other: np.nan
    slope, at0 = np.linalg.lstsq(np.vstack([r, np.ones(len(r))]).T, x[r], rcond=None)[0]
    return lambda other: mean(np.abs(slope * to + at0 - other[to]))


class Evidence:
    """what the image and the maps show along every line of a window"""

    def __init__(self, lines, img, prob, counts, mask, emb, scale):
        self.lines, self.X, self.K, self.known = lines, lines.X, lines.K, np.isfinite(lines.X)
        r, known, W = np.arange(WINDOW), self.known, prob.shape[1]
        col = np.where(known, np.round(self.X), 0).astype(int)

        def beside(a, steps):
            return np.stack([a[r, np.clip(col + d, 0, W - 1)] for d in steps])

        def on_lines(v):
            return np.where(known, v, np.nan).astype(np.float32)

        dark = 255 - beside(img.min(2), (-1, 0, 1)).astype(int)
        best = dark.argmax(0)[None]
        lab = np.take_along_axis(beside(cv2.cvtColor(img, cv2.COLOR_RGB2LAB), (-1, 0, 1)), best[..., None], 0)[0].astype(np.float32)
        self.lab = lab * np.float32([100 / 255, 1, 1]) - np.float32([0, 128, 128])
        self.dark = on_lines(np.take_along_axis(dark, best, 0)[0])
        self.prob = on_lines(beside(prob, (-1, 0, 1)).max(0).astype(np.float32) / 255)
        self.count = {k: on_lines(beside(c, range(-2, 3)).max(0)) for k, c in counts.items()}
        self.emb, found = np.full((*col.shape, emb.shape[2]), np.nan, np.float32), ~known
        for d in (0, -1, 1, -2, 2):
            c = np.clip(col + d, 0, W - 1)
            new = mask[r, c] & ~found
            self.emb[new] = emb[np.broadcast_to(r, c.shape)[new], c[new]].astype(np.float32) / scale
            found |= new
        self.own = [self.alone(k) for k in range(self.K)]
        e = [e for *_, e in self.own if e is not None]
        d = [distance(a, b) for i, a in enumerate(e) for b in e[i + 1:]]
        self.unit = float(np.median(d)) if d and np.median(d) > 1e-6 else np.nan

    def alone(self, k):
        """colour, stroke and embedding of a curve in the rows where no other curve is within 6 px"""
        d = np.abs(np.delete(self.X[:self.K], k, 0) - self.X[k])
        m = self.known[k] & ~(d <= 6).any(0)
        colour, rest = self.colour(k, m), m if m.sum() >= 20 else self.known[k]
        return colour if colour and colour["n"] >= 20 else self.colour(k, self.known[k]), self.style(k, rest), self.embedding(k, rest)

    def colour(self, i, m):
        c = self.lab[i][m & (self.dark[i] >= INK)]
        if len(c) < 5:
            return None
        med = np.median(c, 0)
        return dict(median=med, n=len(c), pur=float((np.sqrt(((c - med) ** 2).sum(1)) <= 20).mean()), chroma=float(np.hypot(*med[1:])),
                    L=float(med[0]))

    def style(self, i, m):
        """share of the rows with ink, changes between ink and paper per 100 rows"""
        v = self.dark[i][m] >= INK
        return (float(v.mean()), float(100 * np.abs(np.diff(v.astype(int))).sum() / (len(v) - 1))) if len(v) >= 5 else (np.nan, np.nan)

    def embedding(self, i, m):
        e = self.emb[i][m]
        e = e[np.isfinite(e[:, 0])]
        return e.mean(0) if len(e) >= 5 else None


# In the names: k the curve, p the other line, ink and inp the stretch on k and on p, own and ownp the rest of k and of p.
def look(w, k, p, m, u, v):
    """does the stretch of k or that of p fit to the rest of k in colour, stroke and embedding?"""
    colour, style, emb = w.own[k]
    rest = w.known[p] & ~m
    colour_p, _, emb_p = w.own[p] if p < w.K else (w.colour(p, rest), None, w.embedding(p, rest))
    c = dict(ink=w.colour(k, m), inp=w.colour(p, m), own=colour, ownp=colour_p, ab=w.colour(k, rows(u - 20, u)), be=w.colour(k, rows(v + 1, v + 21)))
    f = {f"dE_{a}_{b}": colour_distance(c[a], c[b]) for a, b in (
        ("ink", "own"), ("inp", "own"), ("ink", "ownp"), ("inp", "ownp"), ("own", "ownp"), ("ink", "inp"), ("ab", "ink"), ("ab", "inp"),
        ("be", "ink"), ("be", "inp"))}
    f["col_score"], f["col_score2"] = f["dE_ink_own"] - f["dE_inp_own"], f["dE_inp_ownp"] - f["dE_ink_ownp"]
    f["col_local"] = mean(np.array([f["dE_ab_ink"], f["dE_be_ink"]])) - mean(np.array([f["dE_ab_inp"], f["dE_be_inp"]]))
    for name in ("own", "ownp", "ink", "inp"):
        f.update({f"{q}_{name}": c[name][q] if c[name] else np.nan for q in ("pur", "chroma", "L")})
    e_ink, e_inp = w.embedding(k, m), w.embedding(p, m)
    f.update(own_inkfrac=style[0], own_trans=style[1], e_score=compared(distance(e_ink, emb), distance(e_inp, emb)),
             e_score2=compared(distance(e_inp, emb_p), distance(e_ink, emb_p)), e_sep=distance(emb, emb_p) / w.unit,
             e_insep=distance(e_ink, e_inp) / w.unit, e_dk=distance(e_ink, emb) / w.unit, e_dp=distance(e_inp, emb) / w.unit)
    for q, i, own, other, own_e, other_e in (("k", k, colour, colour_p, emb, emb_p), ("p", p, colour_p, colour, emb_p, emb)):
        share, changes = w.style(i, m)
        ink, e = w.lab[i][m & (w.dark[i] >= INK)], w.emb[i][m]
        known = e[np.isfinite(e[:, 0])]
        f.update({f"inkrows_{q}": float(np.mean(w.dark[i][m] >= INK)), f"ink_{q}": mean(w.dark[i][m]), f"trans_{q}": changes,
                  f"style_{q}": abs(share - style[0]) + abs(changes - style[1]) / 20, f"e_cov_{q}": len(known) / len(e),
                  f"cvote_{q}": closer(ink, own["median"], other["median"]) if f["dE_own_ownp"] >= 10 and len(ink) >= 3 else np.nan,
                  f"evote_{q}": closer(known, own_e, other_e) if own_e is not None and other_e is not None and len(known) >= 3 else np.nan})
    jumps = []
    for outside, inside in ((rows(u - 10, u), rows(u, min(v + 1, u + 10))), (rows(v + 1, v + 11), rows(max(u, v - 9), v + 1))):
        e = w.embedding(k, outside & w.known[k])
        jumps.append(compared(distance(e, w.embedding(k, inside)), distance(e, w.embedding(p, inside))))
    return dict(f, e_jump=mean(np.array(jumps)))


def count_and_path(w, k, p, m, u, v):
    """ink, number of curves on both places against the count maps, the straight continuation at both ends, curvature"""
    X, xk, xp, r = w.X, w.X[k], w.X[p], np.arange(u, v + 1)
    on_k, on_p = np.abs(X[:w.K, r] - xk[r]) <= NEAR, np.abs(X[:w.K, r] - xp[r]) <= NEAR
    on_p[k] = False
    n_k, n_p, near = on_k.sum(0), on_p.sum(0), np.abs(xk - xp) <= NEAR
    f = {f"prob_{q}": mean(w.prob[i][r]) for q, i in (("k", k), ("p", p))}
    f.update({f"problo_{q}": float(np.mean(~(w.prob[i][r] >= 0.5))) for q, i in (("k", k), ("p", p))})
    out = w.count["cp"][k][w.known[k] & ~m]
    f.update(nk_med=float(np.median(n_k)), np_med=float(np.median(n_p)), cov_k=float(near.sum() / max(1, w.known[k].sum())),
             cov_p=float(near.sum() / max(1, w.known[p].sum())), cp_k_out=float(np.nanmedian(out)) if len(out) >= 5 else np.nan,
             np0=float(np.mean(n_p == 0)))
    for name, count in w.count.items():
        c_k, c_p = count[k][r], count[p][r]
        f.update({f"{name}_k": mean(c_k), f"{name}_p": mean(c_p), f"{name}_surk": float(np.mean(n_k > np.floor(c_k + 0.4))),
                  f"{name}_defp": float(np.mean(n_p + 1 <= np.floor(c_p + 0.4))), f"{name}_surk_m": mean(n_k - c_k),
                  f"{name}_defp_m": mean(c_p - n_p)})
    for end, before, first in (("top", np.arange(max(0, u - 20), u), np.arange(u, min(v, u + 9) + 1)),
                               ("bot", np.arange(v + 1, min(WINDOW, v + 21)), np.arange(max(u, v - 9), v + 1))):
        off = continued(xk, before, first)
        f[f"ext_{end}_k"], f[f"ext_{end}_p"] = off(xk), off(xp)
    f["ext_score"] = mean(np.array([f["ext_top_k"] - f["ext_top_p"], f["ext_bot_k"] - f["ext_bot_p"]]))
    new = np.where(m, xp, xk)
    f["curv_cur"], f["curvmax_cur"] = curvature(xk[max(0, u - 5):v + 6])
    f["curv_new"], f["curvmax_new"] = curvature(new[max(0, u - 5):v + 6])
    return f


def votes(w, k, p, u, v, source):
    """how many of the other lines, from all sources, follow k or p in the stretch and k in the 20 rows above and below"""
    other = np.delete(np.arange(len(w.X)), [k, p])
    X, source = w.X[other], source[other]

    def follow(i, r):
        r = r[w.known[i][r]]
        return (np.abs(X[:, r] - w.X[i, r]) <= 2).mean(1) >= 0.7 if len(r) else np.zeros(len(X), bool)

    r = np.arange(u, v + 1)
    on_k, on_p = follow(k, r), follow(p, r)
    ends = [follow(k, q) for q in (np.arange(max(0, u - 20), u), np.arange(v + 1, min(WINDOW, v + 21)))]
    f = dict(v_k=int(on_k.sum()), v_p=int(on_p.sum()), v_cross=sum(int((e & on_p).sum()) for e in ends),
             v_straight=sum(int((e & on_k).sum()) for e in ends))
    return dict(f, **{f"v_{q}_{s}": int((on & (source == s)).sum()) for s in "BDT" for q, on in (("k", on_k), ("p", on_p))})


def features(w, candidates, info, family):
    """one dict per candidate; info: source, track, trk_pred_k and trk_sw_k of every line"""
    per, out, source = np.zeros(w.K, int), [], np.array([i["source"] for i in info])
    for c in candidates:
        per[list(touched(c))] += 1
    types = {name: int(family == f) for name, f in IMAGE_TYPES.items()}
    for c in candidates:
        u, v, X = c["u"], c["v"], w.X
        m, d = rows(u, v + 1), np.abs(X[c["a"], u:v + 1] - X[c["b"], u:v + 1])
        f = dict(kind_X=int(c["kind"] == "X"), top_end=int(c["y0"] is None), bot_end=int(c["y1"] is None), win_ncand=len(candidates),
                 k_ncand=per[list(touched(c))].max(), n_div=v - u + 1, n_far=c["n_far"], u_rel=u / WINDOW, v_rel=v / WINDOW, dct=c["dct"],
                 dcb=c["dcb"], ft=c["ft"], fb=c["fb"], win_K=w.K, win_nsrc=len(X), **types, d_med=float(np.median(d)), d_max=float(d.max()),
                 d_mean=float(d.mean()))
        for k, p, prefix in ((c["a"], c["b"], "ab_"), (c["b"], c["a"], "ba_")) if c["kind"] == "X" else ((c["a"], c["b"], "kp_"),):
            g = dict(len_k=w.known[k].sum(), len_p=w.known[p].sum(), frac_k=(v - u + 1) / w.known[k].sum(), above_k=w.known[k, :u].sum(),
                     below_k=w.known[k, v + 1:].sum(), above_p=w.known[p, :u].sum(), below_p=w.known[p, v + 1:].sum(),
                     trk_pred_k=info[k]["p"], trk_sw_k=info[k]["switched"], nparts_k=len(w.lines.parts[k]), p_final=int(p < w.K),
                     same_trk=int(info[k]["track"] == info[p]["track"]) if p < w.K else -1,
                     dens30=int((np.abs(X[:w.K, u:v + 1] - np.nanmedian(X[k, u:v + 1])) <= 30).any(1).sum()),
                     **{f"src_{q}_{s}": int(source[i] == s) for q, i in (("k", k), ("p", p)) for s in "BDT"})
            g.update(look(w, k, p, m, u, v), **count_and_path(w, k, p, m, u, v), **votes(w, k, p, u, v, source))
            f.update({prefix + name: value for name, value in g.items()})
        if c["kind"] == "X":
            for name in BOTH:
                x = np.array([f["ab_" + name], f["ba_" + name]], float)
                f.update({"sym_sum_" + name: x.sum(), "sym_min_" + name: np.fmin(*x), "sym_max_" + name: np.fmax(*x)})
            f.update({f"sym_src{s}": f["ab_src_k_" + s] + f["ba_src_k_" + s] for s in "DTB"})
        out.append(f)
    return out
