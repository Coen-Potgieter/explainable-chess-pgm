"""Opening names for the demo: web/public/model/openings.json from Lichess's chess-openings table.

Source: https://github.com/lichess-org/chess-openings (CC0), commit 48a8c0e, files a-e.tsv
(eco, name, pgn), downloaded to data/external/chess-openings/.

Keys are positions, not move orders, so transpositions get their name: the first three FEN fields
(placement, side to move, castling rights). The en passant field is left out because python-chess
and chess.js write it under different rules. When several lines reach the same position, the
deepest line's name is kept (the most specific one).

Output: {"source": ..., "positions": {key: [eco, name]}}.
Usage: python scripts/build_openings.py
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import chess.pgn
import pandas as pd

SRC = Path("data/external/chess-openings")
OUT = Path("web/public/model/openings.json")


def key(board: chess.Board) -> str:
    return " ".join(board.fen().split()[:3])


def main() -> None:
    df = pd.concat([pd.read_csv(SRC / f"{c}.tsv", sep="\t") for c in "abcde"], ignore_index=True)
    best: dict[str, tuple[int, str, str]] = {}
    for eco, name, pgn in df[["eco", "name", "pgn"]].itertuples(index=False):
        game = chess.pgn.read_game(io.StringIO(pgn))
        board = game.board()
        n = 0
        for mv in game.mainline_moves():
            board.push(mv)
            n += 1
        k = key(board)
        if k not in best or n > best[k][0]:
            best[k] = (n, eco, name)
    out = {"source": "lichess-org/chess-openings@48a8c0e (CC0)",
           "positions": {k: [eco, name] for k, (_, eco, name) in sorted(best.items())}}
    OUT.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    print(f"{len(df)} lines -> {len(best)} positions, {OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
