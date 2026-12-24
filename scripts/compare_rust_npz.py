"""Compare the Rust port's search output (B_{mode}_rs.npz) with the Python reference (B_{mode}.npz),
row by row: same (position, move) rows, same v0, and the same multiset of leaf values per row
(order within a row does not matter: the softmin and the depth-2 max ignore it).

Usage: python scripts/compare_rust_npz.py --modes d1full d1cand d2cand
Appends a section per mode to results/v3/rust_parity_full.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

SEARCH = Path("data/v3/search")
OUT = Path("results/v3/rust_parity_full.md")


def rows(z):
    n, vals = z["n"], z["vals"]  # load once (npz members are read on every access)
    start = np.r_[0, np.cumsum(n)[:-1]]
    return {(str(p), str(m)): (float(v), np.sort(vals[s:s + c]))
            for p, m, v, s, c in zip(z["pos_id"], z["move"], z["v0"], start, n)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["d1full", "d1cand"])
    ap.add_argument("--tol", type=float, default=1e-4)
    a = ap.parse_args()
    out = [] if OUT.exists() else ["# Rust port vs Python reference: full M10-subsample search output\n",
                                   "Each row is one (position, root move). A row matches when v0 and the sorted leaf "
                                   "values agree within the tolerance (values are stored as float32).\n"]
    for mode in a.modes:
        py, rs = np.load(SEARCH / f"B_{mode}.npz"), np.load(SEARCH / f"B_{mode}_rs.npz")
        rp, rr = rows(py), rows(rs)
        common = rp.keys() & rr.keys()
        n_count = n_val = 0
        max_v0 = max_leaf = 0.0
        bad_pos = set()
        for key in common:
            (v0p, lp), (v0r, lr) = rp[key], rr[key]
            max_v0 = max(max_v0, abs(v0p - v0r))
            if len(lp) != len(lr):
                n_count += 1
                bad_pos.add(key[0])
                continue
            if len(lp):
                d = float(np.max(np.abs(lp - lr)))
                max_leaf = max(max_leaf, d)
                if d > a.tol:
                    n_val += 1
                    bad_pos.add(key[0])
            if abs(v0p - v0r) > a.tol:
                n_val += 1
                bad_pos.add(key[0])
        n_pos = len(set(py["pos_id"].tolist()))
        lines = [f"## {mode}\n",
                 f"- rows: Python {len(rp):,}, Rust {len(rr):,}, in both {len(common):,}",
                 f"- leaves: Python {len(py['vals']):,}, Rust {len(rs['vals']):,}",
                 f"- rows with a different number of leaves: {n_count:,}",
                 f"- rows with a value difference > {a.tol:g}: {n_val:,}",
                 f"- positions with any mismatch: {len(bad_pos):,} of {n_pos:,}",
                 f"- largest difference: v0 {max_v0:.2e}, leaf {max_leaf:.2e}", ""]
        print("\n".join(lines), flush=True)
        out += lines
    with OUT.open("a") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
