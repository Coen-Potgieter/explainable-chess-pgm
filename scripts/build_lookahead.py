"""M9 data: move habits ψ, state features φ after every legal move (depth 0) and after every
reply to every legal move (depth 1, full width), for a band-stratified subsample.

Usage:
    python scripts/build_lookahead.py --train-per-band 4000 --val-per-band 1000

Reads data/processed/positions (FEN, played move) and data/processed/moves (only to recover
the square of the opponent's last capture, for `is_recapture`). Writes
data/processed/m9/{train,val}.npz.
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.dataset import PHASES  # noqa: E402
from ecp.lookahead import STATE_FEATURES, expand  # noqa: E402

SEED = 20261216
OUT = Path("data/processed/m9")


def _work(args):
    pos_id, fen, played, last_cap = args
    board = chess.Board(fen)
    moves, psi, phi0, phi1, counts = expand(board, last_cap, depth=1)
    ucis = [m.uci() for m in moves]
    return (pos_id, ucis.index(played), np.asarray(psi, np.float32), np.asarray(phi0, np.float32),
            np.asarray(phi1, np.float16).reshape(-1, len(STATE_FEATURES)), np.asarray(counts, np.int32))


def last_capture_squares(pos_ids: set[str]) -> dict[str, int | None]:
    mv = pd.read_parquet("data/processed/moves", columns=["pos_id", "move", "is_recapture"],
                         filters=[("pos_id", "in", list(pos_ids))])
    rec = mv[mv["is_recapture"] > 0].drop_duplicates("pos_id")
    return {p: chess.parse_square(m[2:4]) for p, m in zip(rec["pos_id"], rec["move"])}


def build(pos: pd.DataFrame, split: str, workers: int, out: Path) -> None:
    caps = last_capture_squares(set(pos["pos_id"]))
    tasks = [(p, f, m, caps.get(p)) for p, f, m in zip(pos["pos_id"], pos["fen"], pos["played"])]
    res = {}
    t0 = time.time()
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_work, tasks, chunksize=8), 1):
            res[r[0]] = r
            if k % 2000 == 0 or k == len(tasks):
                print(f"  {split}: {k:,}/{len(tasks):,} positions, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    order = [res[p] for p in pos["pos_id"]]
    n_moves = np.array([len(r[2]) for r in order], np.int32)
    np.savez(
        out / f"{split}.npz",
        pos_id=pos["pos_id"].to_numpy(str), band=pos["band"].to_numpy(np.int32),
        phase_idx=pos["phase"].map({p: i for i, p in enumerate(PHASES)}).to_numpy(np.int32),
        tactical=pos["tactical"].to_numpy(bool), n_moves=n_moves,
        chosen=np.array([r[1] for r in order], np.int32),
        psi=np.concatenate([r[2] for r in order]), phi0=np.concatenate([r[3] for r in order]),
        phi1=np.concatenate([r[4] for r in order]), n_replies=np.concatenate([r[5] for r in order]),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-band", type=int, default=4000)
    ap.add_argument("--val-per-band", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--engine-val", action="store_true",
                    help="instead: the validation positions that have Stockfish evals (val_engine.npz)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pos = pd.read_parquet("data/processed/positions",
                          columns=["pos_id", "split", "band", "phase", "tactical", "fen", "played"])
    if args.engine_val:
        ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"])["pos_id"])
        sub = pos[(pos["split"] == "val") & pos["pos_id"].isin(ids)].sort_values("pos_id").reset_index(drop=True)
        build(sub, "val_engine", args.workers, out)
        return
    for split, n in (("val", args.val_per_band), ("train", args.train_per_band)):
        sub = pos[pos["split"] == split].groupby("band").sample(n=n, random_state=SEED)
        sub = sub.sort_values("pos_id").reset_index(drop=True)
        build(sub, split, args.workers, out)


if __name__ == "__main__":
    main()
