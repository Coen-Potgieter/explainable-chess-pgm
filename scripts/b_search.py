"""Variant B search (docs/design.md §3.7) on the M10 subsample (train + validation positions with
Stockfish scores): for every legal move, v0 and the leaf values that the opponent's softmin is
taken over. The evaluator is the frozen v3f depth-0 fit (new data), for the position's band and
the root's phase cell.

Modes: d1full (depth 1, every reply), d1cand (depth 1, candidate replies, k = 6),
       d2cand (depth 2, candidate replies and follow-ups, k = 6).
Writes data/v3/search/B_{mode}.npz: pos_id, move (per row), v0, n (leaves per row), vals.

Usage: python scripts/b_search.py --modes d1cand d1full d2cand [--workers 7]
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.search_b import Evaluator, b_values  # noqa: E402
from ecp.v3data import add_descriptors, phase_index  # noqa: E402

FIT = Path("data/v3/fits/r2f_v3f_six.npz")
OUT = Path("data/v3/search")
MODES = {"d1full": (1, None), "d1cand": (1, 6), "d2cand": (2, 6)}
_ev, _mode = None, None


def _init(mode: str) -> None:
    global _ev, _mode
    z = np.load(FIT)
    _ev = (list(z["features"]), z["W_draws"].mean(axis=0), z["mean"], z["std"])
    _mode = MODES[mode]


def _one(task):
    pid, fen, band, cell = task
    feats, W, mean, std = _ev
    ev = Evaluator.from_fit(feats, W[band, cell], mean, std)
    moves, v0, leaves = b_values(chess.Board(fen), ev, *_mode)
    return pid, [m.uci() for m in moves], v0, leaves


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["d1cand", "d1full", "d2cand"])
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
    pos = pd.read_parquet("data/v3/old/processed/positions")
    pos = pos[pos.pos_id.isin(ids) & pos.split.isin(["train", "val"])].reset_index(drop=True)
    pos = add_descriptors(pos)
    cell = phase_index(pos, "six")
    tasks = list(zip(pos.pos_id, pos.fen, pos.band.astype(int), cell.astype(int)))
    OUT.mkdir(parents=True, exist_ok=True)
    for mode in a.modes:
        t0 = time.time()
        pids, moves, v0s, ns, vals = [], [], [], [], []
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(mode,)) as ex:
            for i, (pid, mv, v0, leaves) in enumerate(ex.map(_one, tasks, chunksize=8), 1):
                pids += [pid] * len(mv)
                moves += mv
                v0s += v0
                for lv in leaves:
                    ns.append(len(lv))
                    vals.extend(lv)
                if i % 1000 == 0:
                    print(f"  {mode}: {i:,}/{len(tasks):,} ({time.time() - t0:.0f}s)", flush=True)
        np.savez(OUT / f"B_{mode}.npz", pos_id=np.array(pids), move=np.array(moves),
                 v0=np.array(v0s, np.float32), n=np.array(ns, np.int32), vals=np.array(vals, np.float32))
        print(f"{mode}: {len(tasks):,} positions, {len(vals):,} leaves, {time.time() - t0:.0f}s", flush=True)
    print("BSEARCH EXIT 0", flush=True)


if __name__ == "__main__":
    main()
