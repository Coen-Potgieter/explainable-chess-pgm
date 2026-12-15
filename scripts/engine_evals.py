"""Stage 3 (for baseline B2 and the engine ablation): Stockfish evals of every legal move.

For a stratified subsample of positions (per split and band), runs Stockfish with
MultiPV = number of legal moves at a fixed depth, and records each move's centipawn loss
relative to the best move, from the mover's point of view.

Usage:
    python scripts/engine_evals.py --per-band train=1500 val=1000 test=1000 --depth 10

Writes data/processed/engine/evals.parquet with columns: pos_id, move, cp, cp_loss.
Other depths on the same positions (M10):
    python scripts/engine_evals.py --reuse train val --depth 4 --out-name evals_d4.parquet
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine
import pandas as pd

MATE_CP = 1500  # mate scores are mapped to +-1500 cp
CP_CLIP = 1500
SEED = 20261215

_engine: chess.engine.SimpleEngine | None = None
_depth = 10


def _init(depth: int) -> None:
    global _engine, _depth
    _engine = chess.engine.SimpleEngine.popen_uci("stockfish")
    _engine.configure({"Threads": 1, "Hash": 32})
    _depth = depth


def _eval(row: tuple[str, str]) -> list[dict]:
    pos_id, fen = row
    assert _engine is not None
    board = chess.Board(fen)
    n = board.legal_moves.count()
    infos = _engine.analyse(board, chess.engine.Limit(depth=_depth), multipv=n)
    out = []
    for info in infos:
        if "pv" not in info:
            continue
        cp = info["score"].pov(board.turn).score(mate_score=MATE_CP * 10)
        cp = max(-CP_CLIP, min(CP_CLIP, cp))
        out.append({"pos_id": pos_id, "move": info["pv"][0].uci(), "cp": cp})
    if out:
        best = max(r["cp"] for r in out)
        for r in out:
            r["cp_loss"] = best - r["cp"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-band", nargs="+", default=["train=1500", "val=1000", "test=1000"])
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reuse", nargs="*", default=None, metavar="SPLIT",
                    help="score the positions already in evals.parquet for these splits (for other depths)")
    ap.add_argument("--out-name", default="evals.parquet")
    args = ap.parse_args()
    quota = {k: int(v) for k, v in (s.split("=") for s in args.per_band)}

    pos = pd.read_parquet("data/processed/positions")
    pos = pos[pos["split"].isin(quota)]
    parts = []
    for split, n in quota.items():
        sp = pos[pos["split"] == split]
        n = min(n, int(sp["band"].value_counts().min()))
        parts.append(sp.groupby("band").sample(n=n, random_state=SEED))
    sample = pd.concat(parts)
    if args.reuse is not None:
        ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"])["pos_id"])
        allpos = pd.read_parquet("data/processed/positions", columns=["pos_id", "split", "fen"])
        sample = allpos[allpos["pos_id"].isin(ids) & allpos["split"].isin(args.reuse)]
    tasks = list(zip(sample["pos_id"], sample["fen"]))
    print(f"evaluating {len(tasks):,} positions at depth {args.depth}", file=sys.stderr)

    t0 = time.time()
    rows = []
    with Pool(args.workers, initializer=_init, initargs=(args.depth,)) as pool:
        for k, r in enumerate(pool.imap_unordered(_eval, tasks, chunksize=8), 1):
            rows.extend(r)
            if k % 1000 == 0:
                print(f"  {k:,}/{len(tasks):,} ({time.time() - t0:.0f}s)", file=sys.stderr)
    out = Path("data/processed/engine")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out / args.out_name, index=False)
    print(f"done: {len(rows):,} move evals in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
