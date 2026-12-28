"""The routed curves of a window, and which of them lie on the same line."""

import numpy as np

from common import Sets, load_pickle, load_sources
from matching import WINDOW
from pieces.extract import pack_windows, simplified
from router.tracks import together, tracks_of


def column_per_row(parts, ya):
    """mean column of the points of a curve in every row of the window, nan where it has none"""
    q = np.concatenate([np.asarray(a, float) for a in parts]) if len(parts) else np.zeros((0, 2))
    q = q[(q[:, 1] >= ya) & (q[:, 1] < ya + WINDOW)]
    r = q[:, 1].astype(int) - ya
    n = np.bincount(r, minlength=WINDOW)
    return np.where(n > 0, np.bincount(r, q[:, 0], minlength=WINDOW) / np.maximum(n, 1), np.nan)


def columns(curves, ya):
    return np.array([column_per_row(c, ya) for c in curves]).reshape(-1, WINDOW)


def on_one_line(a, b):
    n, close = together(a, b)
    return n >= 50 and n >= 0.5 * min(np.isfinite(a).sum(), np.isfinite(b).sum()) and close >= 0.9


class RoutedWindow:
    """
    sources  {B, D, T: curves}            track    {source: {index: track}}
    chosen   [(source, index)] of the curves that the router takes, curves: the same with integer coordinates
    X        their columns per row        groups   indices of the chosen curves that lie on one line, longest first
    """

    def __init__(self, sources, ya, route):
        self.sources, self.ya, self.route = sources, ya, route
        _, self.track, span = tracks_of(sources, ya)
        self.n_tracks = len(span)
        self.chosen = [(s, i) for s in sources for i in sorted(self.track[s]) if self.source_of(self.track[s][i]) == s]
        self.curves = [[np.asarray(q).astype(np.int64) for q in sources[s][i]] for s, i in self.chosen]
        self.X = columns(self.curves, ya)
        self.rows = np.isfinite(self.X).sum(1)
        sets = Sets(len(self.chosen))
        for a in range(len(self.X)):
            for b in range(a + 1, len(self.X)):
                if on_one_line(self.X[a], self.X[b]):
                    sets.join(a, b)
        groups = {}
        for i in range(len(self.X)):
            groups.setdefault(sets.find(i), []).append(i)
        self.groups = [sorted(g, key=lambda i: -self.rows[i]) for g in groups.values()]

    def source_of(self, track):
        return self.route.get((self.ya, track), ("B", 0.0))[0]

    def pieces(self, kept, drop=()):
        """[(x, length, parts, (source, index))]; `kept` are the pieces with their place and length, a dropped curve keeps its slot"""
        gone, out = {self.chosen[i] for i in drop}, []
        for s, curves in self.sources.items():
            new = []
            for i, parts in enumerate(curves):
                if self.source_of(self.track[s].get(i, -1)) != s:
                    continue
                q = simplified(parts)
                if q:
                    x, length = kept[i][:2] if s == "B" else (float(np.mean([a[:, 0].mean() for a in q])),
                                                              sum(np.hypot(*np.diff(a, axis=0).T).sum() for a in q))
                    new.append((x, length, [] if (s, i) in gone else q, (s, i)))
            out += new if s == "B" else sorted(new, key=lambda t: t[0])
        return sorted(out, key=lambda t: t[0])


def routed_curves(wid, name, version, route):
    """the curves of a well right after the router"""
    kept = {ya: w["kept"] for ya, w in load_pickle(f"pieces/{name}/{wid}.pkl").items()}
    return pack_windows([RoutedWindow(s, ya, route).pieces(kept[ya]) for ya, s in load_sources(name, wid, version).items()])
