"""v3 stage 1: stream a whole Lichess monthly dump; sample games uniformly over the month per
band, split by player, and keep the opening moves of every training game for popularity counts.

Usage:
    curl -s <dump-url> | zstd -dc | python scripts/collect_v3.py

Filters (as v2, plus time control): rated rapid, TimeControl 600+0 or 600+5, both players in
the same 200-point band (1000-2399), normal termination or time forfeit, >= 20 plies, clocks.

Split by player: each player is train/val/test by a hash of the lower-cased username
(80/10/10). A game is a test game if either player is a test player, else val if either is a
val player, else train. Training games therefore contain no val/test players; val/test
positions are later restricted to moves made by val/test players.

Outputs (data/v3/interim/):
* games.parquet: a uniform reservoir sample of RESERVOIR qualifying games per band (whole
  games: headers, players, split, movetext).
* openings/part-*.parquet: first OPENING_PLIES SAN moves of every qualifying training game in
  the month (any band pairing allowed: both ratings stored), for the popularity tables.
* collect.json: config and counts.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.pgn_stream import N_BANDS, iter_raw_games, passes_filters  # noqa: E402

OUT = Path("data/v3/interim")
TIME_CONTROLS = {"600+0", "600+5"}
RESERVOIR = 30_000
OPENING_PLIES = 16
SEED = 20261223

_COMMENT = re.compile(r"\{[^}]*\}")
_MOVENUM = re.compile(r"^\d+\.+$")
_RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


def player_split(name: str) -> str:
    h = int(hashlib.sha1(name.lower().encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else ("val" if h < 90 else "test")


def game_split(white: str, black: str) -> str:
    s = {player_split(white), player_split(black)}
    return "test" if "test" in s else ("val" if "val" in s else "train")


def san_moves(movetext: str, n: int) -> list[str]:
    out = []
    for tok in _COMMENT.sub(" ", movetext).split():
        if _MOVENUM.match(tok) or tok in _RESULTS:
            continue
        out.append(tok.rstrip("?!"))
        if len(out) == n:
            break
    return out


def _opening_ok(h: dict) -> bool:
    """Count-pool filter: rated rapid in our time controls, a finished game, ratings present."""
    if not h.get("Event", "").startswith("Rated") or "Rapid" not in h.get("Event", ""):
        return False
    if h.get("TimeControl") not in TIME_CONTROLS or h.get("Result") not in ("1-0", "0-1", "1/2-1/2"):
        return False
    return h.get("Termination") in ("Normal", "Time forfeit")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-games", type=int, default=10**9, help="scan limit (for tests)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "openings").mkdir(parents=True, exist_ok=True)
    for f in (out / "openings").glob("*.parquet"):
        f.unlink()

    rng = random.Random(SEED)
    seen = [0] * N_BANDS  # qualifying games per band
    res: list[list[dict]] = [[] for _ in range(N_BANDS)]
    ops: list[tuple] = []
    n_ops = part = scanned = 0
    t0 = time.time()

    def flush_ops() -> None:
        nonlocal ops, part, n_ops
        if ops:
            pd.DataFrame(ops, columns=["white_elo", "black_elo", "moves"]).to_parquet(
                out / "openings" / f"part-{part:04d}.parquet", index=False)
            part += 1
            n_ops += len(ops)
            ops = []

    stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
    for g in iter_raw_games(stdin):
        scanned += 1
        h = g.headers
        if _opening_ok(h):
            w, b = h.get("White", ""), h.get("Black", "")
            if player_split(w) == "train" and player_split(b) == "train":
                try:
                    ops.append((int(h["WhiteElo"]), int(h["BlackElo"]), " ".join(san_moves(g.movetext, OPENING_PLIES))))
                except (KeyError, ValueError):
                    pass
                if len(ops) >= 1_000_000:
                    flush_ops()
            band = passes_filters(g) if h.get("TimeControl") in TIME_CONTROLS else None
            if band is not None and "Rapid" in h.get("Event", ""):
                seen[band] += 1
                row = {"game_id": h.get("Site", "").rsplit("/", 1)[-1], "band": band, "white": w, "black": b,
                       "split": game_split(w, b), "white_elo": int(h["WhiteElo"]), "black_elo": int(h["BlackElo"]),
                       "time_control": h.get("TimeControl"), "event": h.get("Event"), "result": h.get("Result"),
                       "termination": h.get("Termination"), "eco": h.get("ECO"), "utc_date": h.get("UTCDate"),
                       "utc_time": h.get("UTCTime"), "movetext": g.movetext}
                if len(res[band]) < RESERVOIR:
                    res[band].append(row)
                else:
                    j = rng.randrange(seen[band])
                    if j < RESERVOIR:
                        res[band][j] = row
        if scanned % 1_000_000 == 0:
            el = time.time() - t0
            print(f"scanned={scanned:,} ({scanned / el:,.0f}/s, {el / 60:.0f} min) qualifying={seen} "
                  f"openings={n_ops + len(ops):,} last_date={h.get('UTCDate')}", file=sys.stderr, flush=True)
        if scanned >= args.max_games:
            break

    flush_ops()
    games = pd.DataFrame([r for band in res for r in band])
    games.to_parquet(out / "games.parquet", index=False)
    info = {"seed": SEED, "reservoir": RESERVOIR, "time_controls": sorted(TIME_CONTROLS), "opening_plies": OPENING_PLIES,
            "scanned": scanned, "qualifying_per_band": seen, "kept_per_band": [len(r) for r in res],
            "opening_games": n_ops, "split_counts": games.split.value_counts().to_dict(),
            "dates": [games.utc_date.min(), games.utc_date.max()], "seconds": round(time.time() - t0)}
    (out / "collect.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
