"""Variant B search (docs/design.md §3.7) on the M10 subsample (train + validation positions with
Stockfish scores): for every legal move, v0 and the leaf values that the opponent's softmin is
taken over. The evaluator is the frozen v3f depth-0 fit (new data), for the position's band and
the root's phase cell.

Modes: d1full (depth 1, every reply), d1cand (depth 1, candidate replies, k = 6),
       d2cand (depth 2, candidate replies and follow-ups, k = 6).
Writes data/v3/search/B_{mode}.npz: pos_id, move (per row), v0, n (leaves per row), vals.

With --engine rust the search runs in the Rust port (ecp_core, docs/design.md §3.8; build with
`maturin develop --release` in rust/ecp_core) and writes B_{mode}_rs.npz, so the Python output
stays as the reference to compare against.

Usage: python scripts/b_search.py --modes d1cand d1full d2cand [--workers 7] [--engine python|rust]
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
CHUNK = 1000
MODES = {"d1full": (1, None), "d1cand": (1, 6), "d2cand": (2, 6), "d2full": (2, None)}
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


def rust_evaluators(feats, W, mean, std):
    """One evaluator per (band, cell), arranged in ecp_core's feature order."""
    import ecp_core
    evs = []
    for b in range(W.shape[0]):
        for c in range(W.shape[1]):
            ev = Evaluator.from_fit(feats, W[b, c], mean, std)
            idx = {n: i for i, n in enumerate(ev.phi_names)}
            order = [idx[n] for n in ecp_core.PHI]
            evs.append(([float(x) for x in ev.phi_mean[order]], [float(x) for x in ev.phi_scale[order]],
                        [float(x) for x in ev.psi_mean], [float(x) for x in ev.psi_scale]))
    return evs


def run_rust(mode: str, pos: pd.DataFrame, cell: np.ndarray, threads: int) -> None:
    import ecp_core
    z = np.load(FIT)
    feats, W, mean, std = list(z["features"]), z["W_draws"].mean(axis=0), z["mean"], z["std"]
    evs = rust_evaluators(feats, W, mean, std)
    idx = (pos.band.astype(int).to_numpy() * W.shape[1] + cell.astype(int)).tolist()
    depth, k = MODES[mode]
    t0 = time.time()
    fens, parts = pos.fen.tolist(), []
    for lo in range(0, len(fens), CHUNK):  # chunks: progress lines, and a crash names its chunk
        parts.append(ecp_core.b_values_batch(fens[lo:lo + CHUNK], idx[lo:lo + CHUNK], evs, depth, k, threads))
        print(f"  {mode}: {min(lo + CHUNK, len(fens)):,}/{len(fens):,} ({time.time() - t0:.0f}s)", flush=True)
    n_moves = np.concatenate([np.asarray(p[0], np.int64) for p in parts])
    moves = [m for p in parts for m in p[1]]
    v0 = np.concatenate([np.frombuffer(p[2], np.float32) for p in parts])
    n = np.concatenate([np.frombuffer(p[3], np.uint32) for p in parts]).astype(np.int32)
    vals = np.concatenate([np.frombuffer(p[4], np.float32) for p in parts])
    pids = np.repeat(pos.pos_id.to_numpy().astype(str), n_moves)
    np.savez(OUT / f"B_{mode}_rs.npz", pos_id=pids, move=np.array(moves), v0=v0, n=n, vals=vals)
    print(f"{mode} (rust): {len(pos):,} positions, {len(vals):,} leaves, {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["d1cand", "d1full", "d2cand"])
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--engine", choices=["python", "rust"], default="python")
    a = ap.parse_args()
    ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
    pos = pd.read_parquet("data/v3/old/processed/positions")
    pos = pos[pos.pos_id.isin(ids) & pos.split.isin(["train", "val"])].reset_index(drop=True)
    pos = add_descriptors(pos)
    cell = phase_index(pos, "six")
    tasks = list(zip(pos.pos_id, pos.fen, pos.band.astype(int), cell.astype(int)))
    OUT.mkdir(parents=True, exist_ok=True)
    if a.engine == "rust":
        for mode in a.modes:
            run_rust(mode, pos, cell, a.workers)
        print("BSEARCH EXIT 0", flush=True)
        return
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
