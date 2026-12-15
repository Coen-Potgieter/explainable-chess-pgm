"""Sample positions from collected games and compute features for every legal move."""

from __future__ import annotations

import hashlib
import io
import random

import chess
import chess.pgn

from ecp.features import FEATURES, game_phase, is_tactical_position, move_features, position_context

MIN_CLOCK_SECONDS = 30


def split_of(game_id: str) -> str:
    """Deterministic 80/10/10 train/val/test split by game id."""
    h = int(hashlib.sha1(game_id.encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else ("val" if h < 90 else "test")


def _base_seconds(time_control: str) -> float:
    try:
        return float(time_control.split("+")[0])
    except (ValueError, AttributeError):
        return float("nan")


def process_game(row: dict, positions_per_game: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Return (position rows, move rows) for up to `positions_per_game` sampled plies.

    Eligible plies: the mover had at least MIN_CLOCK_SECONDS before moving, and more than
    one legal move. Sampling is uniform over eligible plies, seeded by game id.
    """
    game = chess.pgn.read_game(io.StringIO(row["movetext"]))
    if game is None:
        return [], []
    nodes = list(game.mainline())
    if not nodes:
        return [], []

    base = _base_seconds(row["time_control"])
    # Clock before ply i for the mover = their clock after their previous move.
    clocks_after = [n.clock() for n in nodes]
    clock_before = []
    for i in range(len(nodes)):
        prev = clocks_after[i - 2] if i >= 2 else base
        clock_before.append(prev if prev is not None else float("nan"))

    rng = random.Random(f"{seed}-{row['game_id']}")
    board = game.board()
    candidates = []
    for i, node in enumerate(nodes):
        cb = clock_before[i]
        if cb == cb and cb >= MIN_CLOCK_SECONDS and board.legal_moves.count() > 1:
            candidates.append(i)
        board.push(node.move)
    chosen = set(rng.sample(candidates, min(positions_per_game, len(candidates))))
    if not chosen:
        return [], []

    pos_rows, move_rows = [], []
    board = game.board()
    last_capture_sq = None
    split = split_of(row["game_id"])
    for i, node in enumerate(nodes):
        played = node.move
        if i in chosen:
            pos_id = f"{row['game_id']}-{i}"
            ctx = position_context(board, last_capture_sq)
            legal = list(board.legal_moves)
            feats = [move_features(board, m, ctx) for m in legal]
            mover_white = board.turn == chess.WHITE
            pos_rows.append(
                {
                    "pos_id": pos_id,
                    "game_id": row["game_id"],
                    "split": split,
                    "band": row["band"],
                    "mover_elo": row["white_elo"] if mover_white else row["black_elo"],
                    "opp_elo": row["black_elo"] if mover_white else row["white_elo"],
                    "ply": i,
                    "phase": game_phase(board),
                    "tactical": is_tactical_position(board, ctx, feats),
                    "in_check": board.is_check(),
                    "clock": clock_before[i],
                    "n_legal": len(legal),
                    "fen": board.fen(),
                    "played": played.uci(),
                }
            )
            for m, f in zip(legal, feats):
                move_rows.append({"pos_id": pos_id, "move": m.uci(), "chosen": m == played, **f})
        last_capture_sq = played.to_square if board.is_capture(played) else None
        board.push(played)
    return pos_rows, move_rows


__all__ = ["process_game", "split_of", "FEATURES"]
