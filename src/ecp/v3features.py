"""v3 features: the evaluator's features (lookahead.py) plus the candidates agreed in
docs/plan-next.md (discussion 2).

Evaluator at depth 0:  Q(s, a) = r · ψ(s, a) + v · φ(s_a)
* ψ: move habits = lookahead.MOVE_FEATURES + NEW_MOVE (the kind of move).
* φ: position after the move, from the mover's perspective = lookahead.STATE_FEATURES +
  NEW_STATE (mostly "own minus opponent").

Popularity features (pop_band, pop_strong) need the opening tables built from training games
(see `PopularityTables`); they are constant (so cancel) when the position is out of book.

Pure python-chess + numpy, like features.py, so the demo can run it in the browser.
"""

from __future__ import annotations

import math

import chess

from ecp.features import VAL, attacks_on_zone, material
from ecp.lookahead import MOVE_FEATURES, STATE_FEATURES, root_balance, state_features
from ecp.lookahead import move_features as base_move_features

NEW_STATE = [
    "rook_seventh",        # rooks on the 7th rank (relative), own minus opponent
    "outposts",            # knights/bishops on an outpost, own minus opponent
    "bishop_pair",         # has two or more bishops, own minus opponent
    "bishop_vs_knight",    # +1 our only minors are bishops vs their only knights; -1 the reverse
    "bad_bishop",          # own pawns on own bishops' square colour / 8, own minus opponent
    "king_pawn_dist_end",  # endgame only: mean distance king-to-pawns / 7, own minus opponent
]
NEW_MOVE = [
    "creates_fork",   # the moved piece attacks >= 2 enemy pieces that are the king, worth more, or undefended
    "pins",           # the move adds an absolute pin on an enemy piece
    "responds_last",  # captures or attacks the piece the opponent just moved
    "knight_rim",     # knight moves to the a- or h-file
    "pop_band",       # log share of this move among the mover's band in this opening line
    "pop_strong",     # the same among 2200+ players ("mainline")
]
# Round 2 (docs/plan-next.md, "Feature pruning"): replacements for features that the ablation
# showed to be empty or redundant. Computed on the position after the move, own minus opponent.
REDEFINED_STATE = [
    "minor_balance",        # (own bishops - own knights) - (their bishops - their knights)
    "minor_x_locks",        # minor_balance x central locked pawn pairs (c-f files) / 4
    "minor_x_pawns",        # minor_balance x pawns on the board / 16
    "rook_seventh_active",  # rooks on the 7th that attack enemy pawns there or confine their king to its 8th
    "king_exposure_q",      # king_exposure, only while a queen is on the board (tested, worth nothing)
    "king_engaged_end",     # endgame only (non-pawn material <= 13): enemy attacks on our king's zone
]
REDEFINED_MOVE = ["pop_gap"]  # pop_strong - pop_band: how much more 2200+ players favour the move
DROPPED = ["m_creates_fork", "m_pop_strong", "s_bad_bishop", "s_bishop_vs_knight", "s_rook_seventh",
           "s_king_exposure"]
PSI = MOVE_FEATURES + NEW_MOVE
PHI = STATE_FEATURES + NEW_STATE
V3_FEATURES = [f"m_{k}" for k in PSI] + [f"s_{k}" for k in PHI]
V3R_FEATURES = ([f for f in V3_FEATURES if f not in DROPPED] + [f"m_{k}" for k in REDEFINED_MOVE]
                + [f"s_{k}" for k in REDEFINED_STATE if k != "king_engaged_end"])
# Final candidate (docs/feature-decisions.md, round 2 results): v3r without the minor-piece/openness
# features and with king_exposure_q replaced by king_engaged_end.
V3F_FEATURES = ([f for f in V3R_FEATURES if f not in ("s_minor_balance", "s_minor_x_locks", "s_minor_x_pawns",
                                                      "s_king_exposure_q")] + ["s_king_engaged_end"])

OPENING_PLIES = 16
STRONG_ELO = 2200


# --------------------------------------------------------------------------- state features


def _outpost(board: chess.Board, sq: chess.Square, color: chess.Color) -> bool:
    r = chess.square_rank(sq) if color == chess.WHITE else 7 - chess.square_rank(sq)
    if not 3 <= r <= 5:
        return False
    if not board.attackers(color, sq) & board.pieces(chess.PAWN, color):
        return False
    f = chess.square_file(sq)
    for ef in (f - 1, f + 1):
        if not 0 <= ef <= 7:
            continue
        for esq in board.pieces(chess.PAWN, not color):
            if chess.square_file(esq) != ef:
                continue
            er = chess.square_rank(esq) if color == chess.WHITE else 7 - chess.square_rank(esq)
            if er > r:  # an enemy pawn ahead of the square on an adjacent file can still attack it
                return False
    return True


def _outposts(board: chess.Board, color: chess.Color) -> int:
    pieces = board.pieces(chess.KNIGHT, color) | board.pieces(chess.BISHOP, color)
    return sum(_outpost(board, sq, color) for sq in pieces)


def _rook_seventh(board: chess.Board, color: chess.Color) -> int:
    rank = 6 if color == chess.WHITE else 1
    return sum(chess.square_rank(sq) == rank for sq in board.pieces(chess.ROOK, color))


def _bad_bishop(board: chess.Board, color: chess.Color) -> float:
    pawns = board.pieces(chess.PAWN, color)
    total = 0
    for b in board.pieces(chess.BISHOP, color):
        light = bool(chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[b])
        mask = chess.BB_LIGHT_SQUARES if light else chess.BB_DARK_SQUARES
        total += len(pawns & chess.SquareSet(mask))
    return total / 8.0


def _minors(board: chess.Board, color: chess.Color) -> tuple[int, int]:
    return len(board.pieces(chess.BISHOP, color)), len(board.pieces(chess.KNIGHT, color))


def _king_pawn_dist(board: chess.Board, color: chess.Color) -> float:
    k = board.king(color)
    pawns = board.pieces(chess.PAWN, chess.WHITE) | board.pieces(chess.PAWN, chess.BLACK)
    if k is None or not pawns:
        return 0.0
    return sum(chess.square_distance(k, p) for p in pawns) / len(pawns) / 7.0


def new_state_features(board: chess.Board, us: chess.Color) -> list[float]:
    them = not us
    f = dict.fromkeys(NEW_STATE, 0.0)
    f["rook_seventh"] = float(_rook_seventh(board, us) - _rook_seventh(board, them))
    f["outposts"] = float(_outposts(board, us) - _outposts(board, them))
    bu, nu = _minors(board, us)
    bt, nt = _minors(board, them)
    f["bishop_pair"] = float((bu >= 2) - (bt >= 2))
    if bu and not nu and nt and not bt:
        f["bishop_vs_knight"] = 1.0
    elif nu and not bu and bt and not nt:
        f["bishop_vs_knight"] = -1.0
    f["bad_bishop"] = _bad_bishop(board, us) - _bad_bishop(board, them)
    npm = material(board, chess.WHITE, pawns=False) + material(board, chess.BLACK, pawns=False)
    if npm <= 13:
        f["king_pawn_dist_end"] = _king_pawn_dist(board, us) - _king_pawn_dist(board, them)
    return [f[k] for k in NEW_STATE]


def central_locks(board: chess.Board) -> int:
    """White pawn on the c-f files with a black pawn directly in front of it."""
    n = 0
    for sq in board.pieces(chess.PAWN, chess.WHITE):
        if 2 <= chess.square_file(sq) <= 5 and sq + 8 < 64 and board.piece_at(sq + 8) == chess.Piece(chess.PAWN, chess.BLACK):
            n += 1
    return n


def _rook_seventh_active(board: chess.Board, color: chess.Color) -> int:
    rank = 6 if color == chess.WHITE else 1
    back = 7 if color == chess.WHITE else 0
    them = not color
    pawns = [sq for sq in board.pieces(chess.PAWN, them) if chess.square_rank(sq) == rank]
    k = board.king(them)
    king_back = k is not None and chess.square_rank(k) == back
    n = 0
    for r in board.pieces(chess.ROOK, color):
        if chess.square_rank(r) != rank:
            continue
        att = board.attacks(r)
        if king_back or any(p in att for p in pawns):
            n += 1
    return n


def redefined_state_features(board: chess.Board, us: chess.Color) -> dict[str, float]:
    them = not us
    bu, nu = _minors(board, us)
    bt, nt = _minors(board, them)
    bal = float((bu - nu) - (bt - nt))
    pawns = len(board.pieces(chess.PAWN, chess.WHITE)) + len(board.pieces(chess.PAWN, chess.BLACK))
    queens = board.pieces(chess.QUEEN, chess.WHITE) | board.pieces(chess.QUEEN, chess.BLACK)
    npm = material(board, chess.WHITE, pawns=False) + material(board, chess.BLACK, pawns=False)
    exposure = float(attacks_on_zone(board, them, us))
    return {
        "minor_balance": bal,
        "minor_x_locks": bal * central_locks(board) / 4.0,
        "minor_x_pawns": bal * pawns / 16.0,
        "rook_seventh_active": float(_rook_seventh_active(board, us) - _rook_seventh_active(board, them)),
        "king_exposure_q": exposure if queens else 0.0,
        "king_engaged_end": exposure if npm <= 13 else 0.0,
    }


# --------------------------------------------------------------------------- move features


def _pinned_count(board: chess.Board, color: chess.Color) -> int:
    return sum(board.is_pinned(color, sq) for sq in chess.SquareSet(board.occupied_co[color])
               if board.piece_type_at(sq) != chess.KING)


def new_move_features(board: chess.Board, move: chess.Move, last_move: chess.Move | None,
                      pins_before: int) -> dict[str, float]:
    """Tactical/reactive move features (popularity is added separately)."""
    us, them = board.turn, not board.turn
    piece = board.piece_type_at(move.from_square)
    f = {"knight_rim": float(piece == chess.KNIGHT and chess.square_file(move.to_square) in (0, 7))}
    last_sq = last_move.to_square if last_move is not None else None
    captures_last = last_sq is not None and move.to_square == last_sq
    board.push(move)
    to = move.to_square
    mover_val = VAL[board.piece_type_at(to)]
    targets = 0
    for sq in board.attacks(to) & chess.SquareSet(board.occupied_co[them]):
        pt = board.piece_type_at(sq)
        if pt == chess.PAWN:
            continue
        if pt == chess.KING or VAL[pt] > mover_val or not board.is_attacked_by(them, sq):
            targets += 1
    f["creates_fork"] = float(targets >= 2)
    f["pins"] = float(_pinned_count(board, them) > pins_before)
    attacks_last = (last_sq is not None and not captures_last and board.color_at(last_sq) == them
                    and last_sq in board.attacks(to))
    f["responds_last"] = float(captures_last or attacks_last)
    board.pop()
    return f


# --------------------------------------------------------------------------- popularity


def band_of(elo: int) -> int | None:
    return (elo - 1000) // 200 if 1000 <= elo < 2400 else None


class PopularityTables:
    """counts[pool][prefix] = {san: count}; pool = band index 0..6 or "strong".

    prefix = the game's SAN moves so far joined by spaces ("" at the start). Transpositions are
    not merged (an admitted simplification): the same position reached in a different move
    order is looked up separately.
    """

    def __init__(self, counts: dict):
        self.counts = counts

    def share(self, pool, prefix: str, sans: list[str], exclude: str | None = None) -> list[float] | None:
        """log((c_m + 1) / (N + n)) for each legal move, or None if the line is out of book.
        `exclude`: the played move of a training game that is itself in the counts
        (leave-one-out, so a game doesn't vote for its own move)."""
        table = self.counts.get(pool, {}).get(prefix)
        if not table:
            return None
        c = dict(table)
        if exclude is not None and c.get(exclude, 0) > 0:
            c[exclude] -= 1
        n = sum(c.values())
        if n == 0:
            return None
        return [math.log((c.get(s, 0) + 1) / (n + len(sans))) for s in sans]


def popularity(tables: PopularityTables | None, board: chess.Board, moves: list[chess.Move], sans_so_far: list[str],
               mover_elo: int, loo_band: str | None = None, loo_strong: str | None = None) -> tuple[list[float], list[float]]:
    """(pop_band, pop_strong) per legal move; zeros when out of book (constant, so they cancel)."""
    zeros = [0.0] * len(moves)
    if tables is None or len(sans_so_far) >= OPENING_PLIES:
        return zeros, zeros
    prefix = " ".join(sans_so_far)
    sans = [board.san(m) for m in moves]
    b = band_of(mover_elo)
    pb = tables.share(b, prefix, sans, loo_band) if b is not None else None
    ps = tables.share("strong", prefix, sans, loo_strong)
    return pb or zeros, ps or zeros


# --------------------------------------------------------------------------- all features of a position


def position_features(board: chess.Board, last_capture_sq: int | None, last_move: chess.Move | None,
                      pop: tuple[list[float], list[float]] | None = None) -> tuple[list[chess.Move], list[list[float]]]:
    """V3_FEATURES for every legal move (ψ then φ of the position after the move)."""
    us = board.turn
    rb = root_balance(board)
    moves = list(board.legal_moves)
    pins_before = _pinned_count(board, not us)
    pb, ps = pop if pop is not None else ([0.0] * len(moves), [0.0] * len(moves))
    rows = []
    for i, m in enumerate(moves):
        psi = base_move_features(board, m, last_capture_sq)
        nm = new_move_features(board, m, last_move, pins_before)
        nm["pop_band"], nm["pop_strong"] = pb[i], ps[i]
        board.push(m)
        phi = state_features(board, us, rb) + new_state_features(board, us)
        board.pop()
        rows.append(psi + [nm[k] for k in NEW_MOVE] + phi)
    return moves, rows


__all__ = ["V3_FEATURES", "V3R_FEATURES", "V3F_FEATURES", "REDEFINED_STATE", "REDEFINED_MOVE", "DROPPED",
           "redefined_state_features", "central_locks", "PSI", "PHI", "NEW_STATE", "NEW_MOVE", "PopularityTables", "popularity",
           "position_features", "band_of", "OPENING_PLIES", "STRONG_ELO"]
