"""Stage 2: sample positions from collected games and compute move features.

Usage:
    python scripts/build_features.py --games-per-band 4000 --positions-per-game 10

Reads data/interim/games.parquet. Writes Parquet parts to data/processed/positions/ (one row
per position) and data/processed/moves/ (one row per legal move, with float32 features).
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.features import FEATURES  # noqa: E402
from ecp.positions import process_game  # noqa: E402

SEED = 20261215


def _work(args):
    row, ppg = args
    return process_game(row, ppg, SEED)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="data/interim/games.parquet")
    ap.add_argument("--games-per-band", type=int, default=4000)
    ap.add_argument("--positions-per-game", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default="data/processed")
    args = ap.parse_args()

    games = pd.read_parquet(args.games)
    n = min(args.games_per_band, int(games["band"].value_counts().min()))
    games = games.groupby("band").sample(n=n, random_state=SEED).reset_index(drop=True)
    print(f"processing {len(games):,} games", file=sys.stderr)

    out = Path(args.out_dir)
    for sub in ("positions", "moves"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for f in (out / sub).glob("*.parquet"):
            f.unlink()

    def flush(part: int, pos_rows: list, move_rows: list) -> None:
        pd.DataFrame(pos_rows).to_parquet(out / "positions" / f"part-{part:04d}.parquet", index=False)
        mv = pd.DataFrame(move_rows)
        mv[FEATURES] = mv[FEATURES].astype("float32")
        mv.to_parquet(out / "moves" / f"part-{part:04d}.parquet", index=False)

    t0 = time.time()
    pos_rows, move_rows = [], []
    n_pos = n_mv = part = 0
    tasks = [(r, args.positions_per_game) for r in games.to_dict("records")]
    with Pool(args.workers) as pool:
        for k, (p, m) in enumerate(pool.imap_unordered(_work, tasks, chunksize=20), 1):
            pos_rows.extend(p)
            move_rows.extend(m)
            if k % 2000 == 0 or k == len(tasks):
                if pos_rows:
                    flush(part, pos_rows, move_rows)
                    part += 1
                    n_pos += len(pos_rows)
                    n_mv += len(move_rows)
                    pos_rows, move_rows = [], []
                el = time.time() - t0
                print(f"  {k:,}/{len(tasks):,} games, {n_pos:,} positions, {el:.0f}s", file=sys.stderr)

    print(f"done in {time.time() - t0:.0f}s: {n_pos:,} positions, {n_mv:,} move rows", file=sys.stderr)


if __name__ == "__main__":
    main()
