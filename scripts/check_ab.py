"""Checks and timing for full width by alpha-beta (docs/design.md §3.12), on real positions with
the frozen evaluators.

1. b_values_ab == b_values_sel (full width / full width) bit for bit, at depths 2 and 3 on --n
   random positions, for several move orderings (ordering must not change values).
2. The same at depth 4 on the --n4 positions with the fewest legal moves (plain depth 4 is slow).
3. Plain full width at depth 3 in Rust == the Python reference on --npy small positions.
4. Timing per position at each --time-depths on --nt random positions, per ordering.

Usage: python scripts/check_ab.py [--n 30] [--n4 4] [--npy 2] [--nt 24] [--time-depths 3 4 5]
Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import chess
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ecp_core  # noqa: E402
from b_search import FIT, rust_evaluators  # noqa: E402
from ecp.search_b import Evaluator, Sel, b_values_sel  # noqa: E402
from ecp.v3data import add_descriptors, phase_index  # noqa: E402

FULL = (None, "habit", False, False)


def load():
    ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
    pos = pd.read_parquet("data/v3/old/processed/positions")
    pos = pos[pos.pos_id.isin(ids) & pos.split.isin(["train", "val"])].reset_index(drop=True)
    pos = add_descriptors(pos)
    cell = phase_index(pos, "six").astype(int)
    z = np.load(FIT)
    feats, W, mean, std = list(z["features"]), z["W_draws"].mean(axis=0), z["mean"], z["std"]
    idx = pos.band.astype(int).to_numpy() * W.shape[1] + cell
    return pos, idx, rust_evaluators(feats, W, mean, std), (feats, W, mean, std, cell)


def same(a, b) -> bool:
    return a[0] == b[0] and a[1] == b[1] and a[2] == b[2]  # exact float equality


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--n4", type=int, default=4)
    ap.add_argument("--npy", type=int, default=2)
    ap.add_argument("--nt", type=int, default=24)
    ap.add_argument("--time-depths", nargs="*", type=int, default=[3, 4, 5])
    ap.add_argument("--orders", nargs="+", type=int, default=[1, 2, 3, 99])
    a = ap.parse_args()
    pos, idx, evs, (feats, W, mean, std, cell) = load()
    rng = np.random.default_rng(0)
    nlegal = np.array([chess.Board(f).legal_moves.count() for f in pos.fen])
    fails = 0

    js = rng.choice(len(pos), a.n, replace=False)
    for depth in (2, 3):
        t_plain = t_ab = 0.0
        bad = 0
        for j in js:
            fen, ev = pos.fen[j], evs[idx[j]]
            t0 = time.time()
            ref = ecp_core.b_values_sel(fen, ev, depth, FULL, FULL)
            t_plain += time.time() - t0
            for o in a.orders:
                t0 = time.time()
                got = ecp_core.b_values_ab(fen, ev, depth, o)
                if o == 2:
                    t_ab += time.time() - t0
                bad += not same(ref, got)
        fails += bad
        print(f"check 1, depth {depth}: {a.n * len(a.orders) - bad}/{a.n * len(a.orders)} identical "
              f"(plain {t_plain:.1f}s, alpha-beta {t_ab:.1f}s)", flush=True)

    j4 = np.argsort(nlegal, kind="stable")[: a.n4]
    bad = 0
    for j in j4:
        fen, ev = pos.fen[j], evs[idx[j]]
        t0 = time.time()
        ref = ecp_core.b_values_sel(fen, ev, 4, FULL, FULL)
        tp = time.time() - t0
        for o in a.orders:
            bad += not same(ref, ecp_core.b_values_ab(fen, ev, 4, o))
        print(f"  depth 4, {nlegal[j]} legal moves: plain {tp:.1f}s", flush=True)
    fails += bad
    print(f"check 2, depth 4: {a.n4 * len(a.orders) - bad}/{a.n4 * len(a.orders)} identical", flush=True)

    jp = [j for j in np.argsort(nlegal, kind="stable") if nlegal[j] >= 8][: a.npy]
    bad = 0
    for j in jp:
        b = chess.Board(pos.fen[j])
        evp = Evaluator.from_fit(feats, W[pos.band[j], cell[j]], mean, std)
        ms, v0, lv = b_values_sel(b, evp, 3, Sel.parse("f"), Sel.parse("f"))
        msr, v0r, lvr = ecp_core.b_values_ab(pos.fen[j], evs[idx[j]], 3)
        ok = ([m.uci() for m in ms] == msr and np.allclose(v0, v0r, atol=1e-12)
              and all(len(x) == len(y) and np.allclose(x, y, atol=1e-12) for x, y in zip(lv, lvr)))
        bad += not ok
    fails += bad
    print(f"check 3, Python depth 3: {len(jp) - bad}/{len(jp)} match", flush=True)

    jt = rng.choice(len(pos), a.nt, replace=False)
    for depth in a.time_depths:
        for o in a.orders:
            if o == 99 and depth > 3:
                continue
            t0 = time.time()
            r = ecp_core.b_values_ab_batch([pos.fen[j] for j in jt], [int(idx[j]) for j in jt], evs, depth, o, 0)
            dt = time.time() - t0
            print(f"timing depth {depth}, order_min_d {o}: {dt:.1f}s for {a.nt} positions, 8 threads "
                  f"({dt / a.nt:.2f}s per position; {len(r[4]) // 4:,} leaves)", flush=True)
    print("ALL CHECKS PASS" if not fails else f"{fails} CHECKS FAILED", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
