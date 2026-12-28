"""Page breaks of printed logs: strips without ink that repeat at regular distances.

python -m wells.page_gaps   ->   wells/gaps.csv   id, first and last row of every strip, for the wells of b06 .. b12 and of the test set"""
import numpy as np
import pandas as pd

from chain.lines import MAIN
from common import WORK, TiffRows, load_families, load_meta, run_pool


def find_gaps(path):
    with TiffRows(path) as t:
        dark = np.concatenate([(t.rows(y, min(t.H, y + 4096)).min(2) < 200).sum(1) for y in range(0, t.H, 4096)])
        empty = np.diff(np.r_[0, (dark < 0.01 * t.W).astype(np.int8), 0])
        first, end = np.flatnonzero(empty == 1), np.flatnonzero(empty == -1)
        ok = (end - first >= 10) & (end - first <= 200) & (first > 0) & (end < t.H)
    first, end = first[ok], end[ok]
    if len(first) < 3 or np.median(end - first) < 12:
        return []
    step = np.diff(first)
    page = np.median(step)
    if page < 600:
        return []
    regular = np.abs(step - np.maximum(np.round(step / page), 1) * page) <= 25
    if regular.mean() < 0.6:
        return []
    keep = np.r_[regular, False] | np.r_[False, regular]
    return np.column_stack([first, end - 1])[keep].tolist()


if __name__ == "__main__":
    m, family = load_meta(), load_families()
    m = m[((m.split == "test") | (m.part >= "b06")) & m.index.map(family).isin(MAIN)]
    gaps = run_pool(find_gaps, list(m.path))
    pd.DataFrame([(w, *g) for w, found in zip(m.index, gaps) for g in found], columns=["id", "first", "last"]).to_csv(f"{WORK}/wells/gaps.csv", index=False)
