"""Add the round-2 redefined features (docs/plan-next.md, "Feature pruning") to an existing v3
build in place: one pass over data/v3/processed/moves, recomputing only the new columns.

    m_pop_gap = m_pop_strong - m_pop_band (from the stored columns)
    s_minor_balance, s_minor_x_locks, s_minor_x_pawns, s_rook_seventh_active, s_king_exposure_q
      (from the position after each move; v3features.redefined_state_features)

Usage: python scripts/add_v3r.py [--root data/v3/processed] [--workers 7]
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
from ecp.v3features import REDEFINED_STATE, redefined_state_features  # noqa: E402


def do_part(args) -> str:
    path, fens = args
    mv = pd.read_parquet(path)
    out = np.zeros((len(mv), len(REDEFINED_STATE)), dtype=np.float32)
    board, cur = None, None
    for i, (pid, uci) in enumerate(zip(mv["pos_id"].to_numpy(), mv["move"].to_numpy())):
        if pid != cur:
            board, cur = chess.Board(fens[pid]), pid
        us = board.turn
        board.push(chess.Move.from_uci(uci))
        f = redefined_state_features(board, us)
        board.pop()
        out[i] = [f[k] for k in REDEFINED_STATE]
    mv["m_pop_gap"] = (mv["m_pop_strong"] - mv["m_pop_band"]).astype(np.float32)
    for j, k in enumerate(REDEFINED_STATE):
        mv[f"s_{k}"] = out[:, j]
    tmp = path.with_suffix(".tmp")
    mv.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path.name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/v3/processed")
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    root = Path(a.root)
    pos = pd.read_parquet(root / "positions", columns=["pos_id", "fen"])
    fens_all = dict(zip(pos.pos_id, pos.fen))
    parts = sorted((root / "moves").glob("part-*.parquet"))
    jobs = []
    for p in parts:
        ids = pd.read_parquet(p, columns=["pos_id"])["pos_id"].unique()
        jobs.append((p, {i: fens_all[i] for i in ids}))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for n, name in enumerate(ex.map(do_part, jobs), 1):
            print(f"{name} done ({n}/{len(parts)}), {time.time() - t0:.0f}s", flush=True)
    print("ADD EXIT 0", flush=True)


if __name__ == "__main__":
    main()
