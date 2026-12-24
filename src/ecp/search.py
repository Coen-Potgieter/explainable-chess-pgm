"""Our own transparent search (docs/design.md §3.6).

Negamax with alpha-beta to a fixed depth, then quiescence (captures and promotions; all
evasions when in check). The leaf evaluation is swappable: variant A uses material only;
variant B (principle-scored leaves) will reuse the same search with a different `leaf`.

Depth k: the root move, then k - 1 further full-width plies, then quiescence. Every root move
gets an exact value (full window), like Stockfish's MultiPV.

Pure python-chess, so it can run in the demo.
"""

from __future__ import annotations

from typing import Callable

import chess

PIECE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
MATE = 100.0
INF = 1e9

Leaf = Callable[[chess.Board], float]  # value for the side to move


def material_leaf(board: chess.Board) -> float:
    us, them = board.turn, not board.turn
    return float(sum(PIECE[pt] * (len(board.pieces(pt, us)) - len(board.pieces(pt, them))) for pt in PIECE))


def _terminal(board: chess.Board) -> float | None:
    if board.is_checkmate():
        return -MATE
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0
    return None


def _victim_value(board: chess.Board, m: chess.Move) -> int:
    if board.is_en_passant(m):
        return 1
    p = board.piece_type_at(m.to_square)
    return PIECE[p] if p else 0


def _noisy(board: chess.Board) -> list[chess.Move]:
    """Captures and promotions, most valuable victim first, cheapest attacker first."""
    ms = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]
    ms.sort(key=lambda m: (-(_victim_value(board, m) + (PIECE[m.promotion] if m.promotion else 0)),
                           PIECE[board.piece_type_at(m.from_square)]))
    return ms


def quiesce(board: chess.Board, alpha: float, beta: float, leaf: Leaf, counter: list[int]) -> float:
    counter[0] += 1
    t = _terminal(board)
    if t is not None:
        return t
    if board.is_check():
        moves = list(board.legal_moves)
    else:
        stand = leaf(board)
        if stand >= beta:
            return stand
        alpha = max(alpha, stand)
        moves = _noisy(board)
    best = -INF if board.is_check() else alpha
    for m in moves:
        board.push(m)
        v = -quiesce(board, -beta, -alpha, leaf, counter)
        board.pop()
        if v > best:
            best = v
        if v > alpha:
            alpha = v
        if alpha >= beta:
            break
    return best


def quiesce_pv(board: chess.Board, alpha: float = -INF, beta: float = INF,
               leaf: Leaf = material_leaf) -> tuple[float, list[chess.Move]]:
    """Material quiescence (as `quiesce`) that also returns its best line."""
    t = _terminal(board)
    if t is not None:
        return t, []
    in_check = board.is_check()
    if in_check:
        best, line, moves = -INF, [], list(board.legal_moves)
    else:
        best, line = leaf(board), []
        if best >= beta:
            return best, []
        alpha = max(alpha, best)
        moves = _noisy(board)
    for m in moves:
        board.push(m)
        v, sub = quiesce_pv(board, -beta, -alpha, leaf)
        board.pop()
        v = -v
        if v > best:
            best, line = v, [m] + sub
        if v > alpha:
            alpha = v
        if alpha >= beta:
            break
    return best, line


def resolve_pv(board: chess.Board, alpha: float = -INF, beta: float = INF, leaf: Leaf = material_leaf,
               qdepth: int = 0, max_q: int = 6, max_check_q: int = 2) -> tuple[float, list[chess.Move]]:
    """Lean material quiescence for resolving variant B's leaves (design.md §3.7).

    As `quiesce_pv`, but (1) at most `max_q` plies; (2) check evasions are searched only in the
    first `max_check_q` plies (later, the side in check stands pat); (3) only captures and
    promotions are generated, and stalemate is not detected. About 50x fewer nodes on real
    positions, where capture-check-evasion chains made `quiesce_pv` explode."""
    if board.is_check() and qdepth < max_check_q:
        moves = list(board.legal_moves)
        if not moves:
            return -MATE, []
        best, line = -INF, []
    else:
        best, line = leaf(board), []
        if best >= beta or qdepth >= max_q:
            return best, []
        alpha = max(alpha, best)
        moves = list(board.generate_legal_captures())
        rank = chess.BB_RANK_7 if board.turn == chess.WHITE else chess.BB_RANK_2
        pawns7 = board.pieces_mask(chess.PAWN, board.turn) & rank
        if pawns7:
            moves += [m for m in board.generate_legal_moves(from_mask=pawns7) if m.promotion and not board.is_capture(m)]
        moves.sort(key=lambda m: -(_victim_value(board, m) + (PIECE[m.promotion] if m.promotion else 0)))
    for m in moves:
        board.push(m)
        v, sub = resolve_pv(board, -beta, -alpha, leaf, qdepth + 1, max_q, max_check_q)
        board.pop()
        v = -v
        if v > best:
            best, line = v, [m] + sub
        if v > alpha:
            alpha = v
        if alpha >= beta:
            break
    return best, line


def quiesce_line(board: chess.Board, leaf: Leaf = material_leaf) -> list[chess.Move]:
    """The best line of the material quiescence search from this position (empty if standing pat
    is best). Variant B evaluates principles at the end of this line (design.md §3.7), using the
    lean `resolve_pv`."""
    return resolve_pv(board, leaf=leaf)[1]


def negamax(board: chess.Board, depth: int, alpha: float, beta: float, leaf: Leaf, counter: list[int]) -> float:
    if depth <= 0:
        return quiesce(board, alpha, beta, leaf, counter)
    counter[0] += 1
    t = _terminal(board)
    if t is not None:
        return t
    moves = list(board.legal_moves)
    moves.sort(key=lambda m: -(_victim_value(board, m) if board.is_capture(m) else -1))
    best = -INF
    for m in moves:
        board.push(m)
        v = -negamax(board, depth - 1, -beta, -alpha, leaf, counter)
        board.pop()
        if v > best:
            best = v
        if v > alpha:
            alpha = v
        if alpha >= beta:
            break
    return best


def root_values(board: chess.Board, depth: int, leaf: Leaf = material_leaf) -> tuple[list[chess.Move], list[float], int]:
    """(legal moves, exact value of each for the side to move, nodes searched)."""
    counter = [0]
    moves = list(board.legal_moves)
    vals = []
    for m in moves:
        board.push(m)
        vals.append(-negamax(board, depth - 1, -INF, INF, leaf, counter))
        board.pop()
    return moves, vals, counter[0]


def move_losses(board: chess.Board, depth: int, leaf: Leaf = material_leaf, clip: float = 15.0) -> dict[str, float]:
    """Pawns lost by each legal move (UCI) against the best move at this depth, clipped."""
    moves, vals, _ = root_values(board, depth, leaf)
    best = max(vals)
    return {m.uci(): min(best - v, clip) for m, v in zip(moves, vals)}


__all__ = ["material_leaf", "quiesce", "quiesce_pv", "resolve_pv", "quiesce_line", "negamax", "root_values", "move_losses", "MATE", "PIECE"]
