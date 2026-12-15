"""Stage 1: stream a Lichess monthly dump and collect filtered games per rating band.

Usage:
    curl -s <dump-url> | zstd -dc | python scripts/collect_games.py --per-band 15000

Reads PGN text from stdin and stops as soon as every band reaches its quota, which also
stops the download. Writes data/interim/games.parquet.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.pgn_stream import N_BANDS, band_label, iter_raw_games, passes_filters  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-band", type=int, default=15000)
    ap.add_argument("--max-games", type=int, default=50_000_000, help="scan limit")
    ap.add_argument("--out", default="data/interim/games.parquet")
    args = ap.parse_args()

    counts = [0] * N_BANDS
    rows = []
    scanned = 0
    t0 = time.time()
    stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
    for g in iter_raw_games(stdin):
        scanned += 1
        band = passes_filters(g)
        if band is not None and counts[band] < args.per_band:
            counts[band] += 1
            h = g.headers
            rows.append(
                {
                    "game_id": h.get("Site", "").rsplit("/", 1)[-1],
                    "band": band,
                    "white_elo": int(h["WhiteElo"]),
                    "black_elo": int(h["BlackElo"]),
                    "time_control": h.get("TimeControl"),
                    "event": h.get("Event"),
                    "result": h.get("Result"),
                    "termination": h.get("Termination"),
                    "eco": h.get("ECO"),
                    "utc_date": h.get("UTCDate"),
                    "utc_time": h.get("UTCTime"),
                    "movetext": g.movetext,
                }
            )
        if scanned % 200_000 == 0:
            rate = scanned / (time.time() - t0)
            print(f"scanned={scanned:,} ({rate:,.0f}/s) counts={counts}", file=sys.stderr)
        if min(counts) >= args.per_band or scanned >= args.max_games:
            break

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"scanned {scanned:,} games in {time.time() - t0:.0f}s; kept {len(df):,}", file=sys.stderr)
    for b in range(N_BANDS):
        print(f"  band {band_label(b)}: {counts[b]:,}", file=sys.stderr)


if __name__ == "__main__":
    main()
