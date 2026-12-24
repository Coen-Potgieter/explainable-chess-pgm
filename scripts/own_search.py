"""Variant A calculation features (docs/design.md §3.6): our material-only search at depth k for
every legal move of the M10 subsample (train and validation positions with Stockfish scores).

Writes data/v3/search/A_d{k}.parquet with columns pos_id, move, loss (pawns vs the best move,
clipped at 15), nodes (per position).

Usage: python scripts/own_search.py --depths 1 2 3 [--workers 7]
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.search import root_values  # noqa: E402

OUT = Path("data/v3/search")
_depth = 1


def _init(depth: int) -> None:
    global _depth
    _depth = depth


def _one(task):
    pid, fen = task
    b = chess.Board(fen)
    moves, vals, nodes = root_values(b, _depth)
    best = max(vals)
    return [(pid, m.uci(), min(best - v, 15.0), nodes) for m, v in zip(moves, vals)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
    pos = pd.read_parquet("data/processed/positions", columns=["pos_id", "fen", "split"])
    pos = pos[pos.pos_id.isin(ids) & pos.split.isin(["train", "val"])]
    tasks = list(zip(pos.pos_id, pos.fen))
    OUT.mkdir(parents=True, exist_ok=True)
    for d in a.depths:
        t0, rows = time.time(), []
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(d,)) as ex:
            for i, r in enumerate(ex.map(_one, tasks, chunksize=32), 1):
                rows.extend(r)
                if i % 2000 == 0:
                    print(f"  depth {d}: {i:,}/{len(tasks):,} ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows, columns=["pos_id", "move", "loss", "nodes"]).to_parquet(OUT / f"A_d{d}.parquet", index=False)
        print(f"depth {d}: {len(tasks):,} positions in {time.time() - t0:.0f}s", flush=True)
    print("SEARCH EXIT 0", flush=True)


if __name__ == "__main__":
    main()
