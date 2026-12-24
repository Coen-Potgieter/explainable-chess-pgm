"""M9: the choice model as an explicit position evaluator, so that lookahead is coherent.

    Q_0(s, a) = r · ψ(s, a) + V(s_a)                          (no lookahead)
    Q_1(s, a) = r · ψ(s, a) + softmin_τ over replies a' of V(s_{a a'})
    V(t)      = v · φ(t)
    P(a | s)  = softmax_a Q_d(s, a)

* ψ(s, a): MOVE_FEATURES, habits about the kind of move (piece moved, check, capture ...).
* φ(t): STATE_FEATURES, properties of a position, always from the perspective of the
  player who moves at the root ("us"), whichever side is to move in t. Side-to-move terms
  (swing, threat, mate_threat) are signed for us: "the side to move can win 3" is +3 if we
  are to move and -3 if they are.
* softmin_τ(x) = -τ log mean exp(-x / τ): τ → 0 is a best-reply opponent, τ → ∞ a uniformly
  random one.

Pure python-chess, like features.py, so it can run in the browser demo.
"""

from __future__ import annotations

import chess
import numpy as np

from ecp.features import (
    CENTER,
    START_MINORS,
    attacks_on_zone,
    centralisation,
    file_openness,
    is_passed,
    material,
    max_loss,
    null_pushed,
    pawn_shield,
    pawn_structure,
    relative_rank,
)

STATE_FEATURES = [
    "material",       # own minus opponent material, pawns
    "swing",          # best SEE capture for the side to move (signed for us)
    "threat",         # best SEE capture for the side NOT to move if it could move again (signed)
    "mate_threat",    # side to move has a mate in 1 (+1 us, -1 them)
    "mated",          # checkmate on the board (+1 they are mated, -1 we are)
    "center_control",  # attacks on d4 e4 d5 e5, own minus opponent
    "mobility",       # own legal moves / 10
    "opp_mobility",   # opponent legal moves / 10
    "king_shield",    # pawn shield, own minus opponent
    "king_exposure",  # opponent attacks on own king zone
    "king_pressure",  # own attacks on opponent king zone
    "isolated",       # isolated pawns, own minus opponent
    "doubled",        # doubled pawns, own minus opponent
    "passed",         # passed pawns weighted by rank / 7, own minus opponent
    "undeveloped",    # minors on their home squares, own minus opponent
    "rook_files",     # rook file openness, own minus opponent
    "king_centre_end",  # king centralisation, own minus opponent, if endgame material
    "king_centre_mid",  # the same, otherwise
    "simplify",       # root material lead (capped) x minus non-pawn material
]

MOVE_FEATURES = [
    "is_capture",
    "is_check",
    "is_recapture",
    "promotes",
    "underpromotes",
    "castles",
    "forfeits_castling",
    "early_queen",
    "retreat",
    "advance",
    "center_pawn",
    "piece_knight",
    "piece_bishop",
    "piece_rook",
    "piece_queen",
    "piece_king",
]

_PIECES = [("piece_knight", chess.KNIGHT), ("piece_bishop", chess.BISHOP), ("piece_rook", chess.ROOK),
           ("piece_queen", chess.QUEEN), ("piece_king", chess.KING)]


def _castle_rights(board: chess.Board, color: chess.Color) -> int:
    return bin(board.castling_rights & (chess.BB_RANK_1 if color == chess.WHITE else chess.BB_RANK_8)).count("1")


def move_features(board: chess.Board, move: chess.Move, last_capture_sq: int | None) -> list[float]:
    us = board.turn
    piece = board.piece_type_at(move.from_square)
    is_cap = board.is_capture(move)
    castles = board.is_castling(move)
    to_rank, from_rank = relative_rank(move.to_square, us), relative_rank(move.from_square, us)
    rights_before = _castle_rights(board, us)
    board.push(move)
    lost = rights_before - _castle_rights(board, us)
    board.pop()
    f = {
        "is_capture": float(is_cap),
        "is_check": float(board.gives_check(move)),
        "is_recapture": float(is_cap and last_capture_sq == move.to_square),
        "promotes": float(move.promotion == chess.QUEEN),
        "underpromotes": float(move.promotion is not None and move.promotion != chess.QUEEN),
        "castles": float(castles),
        "forfeits_castling": float(lost > 0 and not castles),
        "early_queen": float(piece == chess.QUEEN and board.fullmove_number <= 10),
        "retreat": float(piece not in (chess.PAWN, chess.KING) and to_rank < from_rank),
        "advance": (to_rank - from_rank) / 7.0 if piece != chess.KING else 0.0,
        "center_pawn": float(piece == chess.PAWN and move.to_square in CENTER),
    }
    for name, pt in _PIECES:
        f[name] = float(piece == pt)
    return [f[k] for k in MOVE_FEATURES]


def _mate_in_one(board: chess.Board) -> bool:
    for m in board.legal_moves:
        if board.gives_check(m):
            board.push(m)
            mate = board.is_checkmate()
            board.pop()
            if mate:
                return True
    return False


def _passed_score(board: chess.Board, color: chess.Color) -> float:
    return sum(relative_rank(sq, color) / 7.0 for sq in board.pieces(chess.PAWN, color) if is_passed(board, sq, color))


def _undeveloped(board: chess.Board, color: chess.Color) -> int:
    minors = board.pieces_mask(chess.KNIGHT, color) | board.pieces_mask(chess.BISHOP, color)
    return sum(1 for sq in START_MINORS[color] if minors & chess.BB_SQUARES[sq])


def _rook_files(board: chess.Board, color: chess.Color) -> float:
    return sum(file_openness(board, chess.square_file(sq), color) for sq in board.pieces(chess.ROOK, color))


def _king_centre(board: chess.Board, color: chess.Color) -> float:
    k = board.king(color)
    return float(centralisation(k)) if k is not None else 0.0


def root_balance(board: chess.Board) -> float:
    """Capped material lead of the side to move at the root, in [-1, 1]. Used by `simplify`."""
    us = board.turn
    return max(-5, min(5, material(board, us) - material(board, not us))) / 5.0


def state_features(board: chess.Board, us: chess.Color, root_bal: float, tactical: bool = True) -> list[float]:
    """φ(t) for the position on `board`, from the perspective of `us`.

    tactical=False skips `swing`, `threat` and `mate_threat` (left at 0): the search's leaves
    don't use them, because quiescence plays the captures out (design.md §3.7)."""
    them = not us
    stm = board.turn
    sign = 1.0 if stm == us else -1.0
    f = dict.fromkeys(STATE_FEATURES, 0.0)
    f["material"] = float(material(board, us) - material(board, them))

    if board.is_checkmate():
        f["mated"] = sign * -1.0  # the side to move is mated
    elif not board.is_stalemate():
        nb = null_pushed(board)
        if tactical:
            f["swing"] = sign * max_loss(board, not stm)[0]
            f["threat"] = -sign * max_loss(nb, stm)[0]
            f["mate_threat"] = sign * float(_mate_in_one(board))
        own, opp = board.legal_moves.count() / 10.0, nb.legal_moves.count() / 10.0
        f["mobility"], f["opp_mobility"] = (own, opp) if stm == us else (opp, own)

    f["center_control"] = float(sum(len(board.attackers(us, s)) - len(board.attackers(them, s)) for s in CENTER))
    f["king_shield"] = float(pawn_shield(board, us) - pawn_shield(board, them))
    f["king_exposure"] = float(attacks_on_zone(board, them, us))
    f["king_pressure"] = float(attacks_on_zone(board, us, them))
    iso_u, dbl_u = pawn_structure(board, us)
    iso_t, dbl_t = pawn_structure(board, them)
    f["isolated"] = float(iso_u - iso_t)
    f["doubled"] = float(dbl_u - dbl_t)
    f["passed"] = _passed_score(board, us) - _passed_score(board, them)
    f["undeveloped"] = float(_undeveloped(board, us) - _undeveloped(board, them))
    f["rook_files"] = _rook_files(board, us) - _rook_files(board, them)
    npm = material(board, chess.WHITE, pawns=False) + material(board, chess.BLACK, pawns=False)
    kc = _king_centre(board, us) - _king_centre(board, them)
    f["king_centre_end" if npm <= 13 else "king_centre_mid"] = kc
    f["simplify"] = root_bal * -npm / 3.0
    return [f[k] for k in STATE_FEATURES]


def expand(board: chess.Board, last_capture_sq: int | None, depth: int = 1):
    """Features of every legal move and, for depth 1, of every reply.

    Returns (moves, psi, phi0, phi1, reply_count):
      moves:       legal moves at the root, in board.legal_moves order
      psi:         per move, MOVE_FEATURES
      phi0:        per move, STATE_FEATURES of the position after the move
      phi1:        per (move, reply), STATE_FEATURES after the reply, grouped by move
      reply_count: per move, number of replies (0 if the move ends the game)
    """
    us = board.turn
    rb = root_balance(board)
    moves = list(board.legal_moves)
    psi, phi0, phi1, counts = [], [], [], []
    for m in moves:
        psi.append(move_features(board, m, last_capture_sq))
        board.push(m)
        phi0.append(state_features(board, us, rb))
        n = 0
        if depth >= 1 and not board.is_game_over(claim_draw=False):
            for r in list(board.legal_moves):
                board.push(r)
                phi1.append(state_features(board, us, rb))
                board.pop()
                n += 1
        counts.append(n)
        board.pop()
    return moves, psi, phi0, phi1, counts


def move_values(board: chess.Board, last_capture_sq: int | None, r: np.ndarray, v: np.ndarray, tau: float,
                std: dict, depth: int) -> tuple[list[chess.Move], np.ndarray]:
    """Q_d(s, a) for every legal move, for one band's weights (numpy only, for playing).

    std: {"psi_mean", "psi_std", "phi_mean", "phi_std"} from training.
    """
    moves, psi, phi0, phi1, counts = expand(board, last_capture_sq, depth=depth)
    psi = (np.asarray(psi) - std["psi_mean"]) / std["psi_std"]
    phi0 = (np.asarray(phi0) - std["phi_mean"]) / std["phi_std"]
    q = psi @ r + phi0 @ v
    if depth >= 1 and len(phi1):
        x = ((np.asarray(phi1, dtype=np.float64) - std["phi_mean"]) / std["phi_std"]) @ v
        start = 0
        for i, n in enumerate(counts):
            if n:
                y = -x[start:start + n] / tau
                m = y.max()
                q[i] = psi[i] @ r - tau * (m + np.log(np.mean(np.exp(y - m))))
                start += n
    return moves, q
