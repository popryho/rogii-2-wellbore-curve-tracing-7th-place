"""Lines of an ink map: skeleton, segments between its junctions, segments with similar pixel embeddings grouped, one polyline
per connected part of a group. Points are (row, column) inside and (x, y) in everything that is returned."""
import math

import cv2
import numba as nb
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from common import Sets

EIGHT = np.ones((3, 3), bool)


@nb.njit(cache=True)
def trace(line):
    """pixels of all chains of a skeleton without junctions, one chain after the other, and where each chain begins"""
    h, w = line.shape
    idx = np.full((h, w), -1, np.int32)
    n = 0
    for y in range(h):
        for x in range(w):
            if line[y, x]:
                idx[y, x] = n
                n += 1
    pos = np.empty((n, 2), np.int32)
    n_near = np.zeros(n, np.int32)
    near = np.full((n, 8), -1, np.int32)
    for y in range(h):
        for x in range(w):
            i = idx[y, x]
            if i < 0:
                continue
            pos[i, 0], pos[i, 1] = y, x
            for yy in range(max(0, y - 1), min(h, y + 2)):
                for xx in range(max(0, x - 1), min(w, x + 2)):
                    if (yy != y or xx != x) and idx[yy, xx] >= 0:
                        near[i, n_near[i]] = idx[yy, xx]
                        n_near[i] += 1
    seen = np.zeros(n, np.bool_)
    order = np.empty((n, 2), np.int32)
    starts = [0]
    k = 0
    for closed in range(2):  # chains with an end first, then rings
        for s in range(n):
            if seen[s] or (closed == 0 and n_near[s] > 1):
                continue
            cur, prev = s, -1
            while cur >= 0:
                seen[cur] = True
                order[k] = pos[cur]
                k += 1
                nxt = -1
                for c in near[cur, : n_near[cur]]:
                    if c != prev and not seen[c]:
                        nxt = c
                        break
                prev, cur = cur, nxt
            starts.append(k)
    return order, starts


def segment_ends(segs, nodes):
    """junction at the first and at the last pixel of every segment, -1: free end"""
    ends = np.full((len(segs), 2), -1, np.int64)
    for s, q in enumerate(segs):
        for e, (y, x) in enumerate(q[[0, -1]].astype(int)):
            lab = nodes[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].ravel()
            lab = lab[lab > 0]
            if e == 1 and ends[s, 0] >= 0 and len(lab):
                other = lab[lab != ends[s, 0] + 1]
                lab = other if len(other) or len(q) == 1 else lab
            if len(lab):
                ends[s, e] = lab[0] - 1
    return ends


def skeleton_graph(prob):
    ink = prob >= 128
    if not ink.any():
        return [], np.zeros((0, 2), int), 0
    lab, _ = ndi.label(ink, structure=EIGHT)
    ink[(np.bincount(lab.ravel()) < 20)[lab]] = False
    skel = skeletonize(ink)
    junction = skel & (ndi.convolve(skel.astype(np.uint8), EIGHT.astype(np.uint8), mode="constant") >= 4)
    nodes, n_nodes = ndi.label(junction, structure=EIGHT)
    order, starts = trace(skel & ~junction)
    segs = [order[a:b].astype(np.float64) for a, b in zip(starts[:-1], starts[1:])]
    return segs, segment_ends(segs, nodes), n_nodes


def end_direction(q):
    d = q[min(12, len(q) - 1)] - q[0]
    n = math.hypot(*d)
    return d / n if n > 0 else np.zeros(2)


def one_stroke(ids, segs, ends, n_nodes):
    """a path that covers all segments of a connected part, from its top end; side branches there and back"""
    def node(s, e):
        return int(ends[s, e]) if ends[s, e] >= 0 else n_nodes + 2 * s + e

    at = {}
    for s in ids:
        for e in (0, 1):
            at.setdefault(node(s, e), []).append((s, e))
    row = {v: segs[inc[0][0]][-inc[0][1]][0] for v, inc in at.items()}
    start = min([v for v, inc in at.items() if len(inc) == 1] or list(at), key=row.get)
    for inc in at.values():
        inc.sort(key=lambda t: row[node(t[0], 1 - t[1])])
    used, seen, out, last, stack = set(), {start}, [], 0, [[start, 0, None]]
    while stack:
        v, i, arrive = stack[-1]
        if i < len(at[v]):
            stack[-1][1] += 1
            s, e = at[v][i]
            if s in used:
                continue
            used.add(s)
            pts = segs[s] if e == 0 else segs[s][::-1]
            out.append(pts)
            last = len(out)
            w = node(s, 1 - e)
            if w in seen:
                out.append(pts[::-1])
            else:
                seen.add(w)
                stack.append([w, 0, pts])
        else:
            stack.pop()
            if arrive is not None:
                out.append(arrive[::-1])
    return np.concatenate(out[:last])


def neighbours(segs, ends, keep, n_nodes):
    """pairs of segments that may belong to one curve: {(i, j): distance}, 0 at a common junction"""
    regions = Sets(n_nodes)  # junctions joined by segments of at most 25 pixels
    for s in keep:
        if len(segs[s]) <= 25 and min(ends[s]) >= 0:
            regions.join(*ends[s].tolist())
    at = {}
    for s in keep:
        for v in ends[s]:
            if v >= 0:
                at.setdefault(regions.find(int(v)), []).append(s)
    pairs = {(a, b): 0.0 for ss in at.values() for i, a in enumerate(sorted(set(ss))) for b in sorted(set(ss))[i + 1:]}
    free = [(s, segs[s] if e == 0 else segs[s][::-1]) for s in keep for e in (0, 1) if ends[s, e] < 0]
    if len(free) > 1:  # gaps of up to 40 pixels in the direction of both ends
        P, U = np.array([q[0] for _, q in free]), np.array([-end_direction(q) for _, q in free])
        for a, b in cKDTree(P).query_pairs(40.0, output_type="ndarray"):
            sa, sb = free[a][0], free[b][0]
            g = P[b] - P[a]
            d = math.hypot(*g)
            if sa != sb and not (d > 4 and (np.dot(U[a], g / d) < 0 or np.dot(U[b], -g / d) < 0)):
                pairs[min(sa, sb), max(sa, sb)] = d
    if keep:  # any two segments closer than 150 pixels
        sel = [np.unique(np.append(np.arange(0, len(segs[s]), 8), len(segs[s]) - 1)) for s in keep]
        P, owner = np.concatenate([segs[s][i] for s, i in zip(keep, sel)]), np.repeat(keep, [len(i) for i in sel])
        near = cKDTree(P).query_pairs(150.0, output_type="ndarray")
        near = near[owner[near[:, 0]] != owner[near[:, 1]]]
        dist = np.hypot(*(P[near[:, 0]] - P[near[:, 1]]).T)
        for a, b, d in zip(owner[near[:, 0]].tolist(), owner[near[:, 1]].tolist(), dist.tolist()):
            k = min(a, b), max(a, b)
            if pairs.get(k, math.inf) > d:
                pairs[k] = d
    return pairs


def lines(prob, emb, count, min_length, rounding):
    """[(parts, number of curves that lie on them)] of a window; `rounding` is added to the median curve count before floor"""
    segs, ends, n_nodes = skeleton_graph(prob)
    keep = [s for s in range(len(segs)) if len(segs[s]) >= 4 or min(ends[s]) >= 0]
    inner = [(q[3:-3] if len(q) > 12 else q).astype(np.int64) for q in segs]
    mean = np.array([emb[q[:, 0], q[:, 1]].astype(np.float64).mean(0) / 12.0 for q in inner])
    size = np.array([len(q) for q in segs], np.float64)
    pairs = neighbours(segs, ends, keep, n_nodes)
    group, total = Sets(len(segs)), mean * size[:, None] if len(segs) else mean
    for a, b in sorted(pairs, key=lambda k: np.linalg.norm(mean[k[0]] - mean[k[1]]) + 0.002 * pairs[k]):
        a, b = group.find(a), group.find(b)
        if a != b and np.linalg.norm(total[a] / size[a] - total[b] / size[b]) <= 2.0:
            group.join(a, b)
            total[b] += total[a]
            size[b] += size[a]
    members = {}
    for s in keep:
        members.setdefault(group.find(s), []).append(s)
    out = []
    for ss in members.values():
        if sum(len(segs[s]) for s in ss) < min_length / 2:
            continue
        connected, at = Sets(len(segs)), {}
        for s in ss:
            for v in ends[s]:
                if v >= 0:
                    connected.join(at.setdefault(int(v), s), s)
        parts = {}
        for s in ss:
            parts.setdefault(connected.find(s), []).append(s)
        strokes = [one_stroke(p, segs, ends, n_nodes)[:, ::-1] for p in parts.values()]
        strokes = sorted([q for q in strokes if len(q) >= 2], key=lambda q: q[:, 1].min())
        if strokes:
            y, x = np.concatenate([segs[s] for s in ss]).astype(np.int64).T
            out.append((strokes, int(np.clip(np.floor(np.median(count[y, x]) + rounding), 1, 8))))
    return out


def clip_rows(pts, ya, yb):
    inside = (pts[:, 1] >= ya) & (pts[:, 1] <= yb)
    e = np.flatnonzero(np.diff(np.concatenate([[0], inside.astype(np.int8), [0]])))
    return [pts[a:b] for a, b in zip(e[::2], e[1::2]) if b - a >= 2]


def simplify(pts, eps=0.8):
    pts = np.asarray(pts, float)
    if len(pts) <= 2:
        return np.round(pts).astype(np.int64)
    r = cv2.approxPolyDP(np.round(pts * 8).astype(np.int32).reshape(-1, 1, 2), eps * 8, False)
    return np.round(r.reshape(-1, 2) / 8.0).astype(np.int64)


def simplified(parts):
    return [q for q in map(simplify, parts) if len(q) >= 2]


def longest(pieces, most=300):
    """at most 300 pieces (x, length, parts, ...) of a window in their order"""
    return pieces if len(pieces) <= most else sorted(sorted(pieces, key=lambda p: -p[1])[:most], key=lambda p: p[0])


def pack_windows(windows):
    """curves of a well from the pieces of its windows: the k-th piece of every window goes to curve k"""
    windows = [longest(w) for w in windows]
    curves = [[] for _ in range(max(map(len, windows), default=0))]
    for w in windows:
        for c, piece in zip(curves, w):
            c.extend(piece[2])
    return [c for c in curves if c]
