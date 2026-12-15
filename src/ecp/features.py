"""Move features for the choice model: tactical signals and human-style principles.

Every feature is a function of (position, move), from the mover's perspective. Where the
design doc says "change in X", we often compute X after the move instead. In a conditional
logit, any term that is constant across a position's legal moves cancels in the softmax, so
"after" and "after minus before" give identical likelihoods. "After" is cheaper to compute.

No search is used beyond static exchange evaluation (SEE) and 1-ply mate checks.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess

# Piece values in pawns. The king is never "captured"; its value only orders attackers.
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}

CENTER = [chess.D4, chess.E4, chess.D5, chess.E5]

TACTICAL_FEATURES = [
    "see_gain",
    "is_capture",
    "hangs_value",
    "threat_value",
    "escapes",
    "is_check",
    "is_mate",
    "allows_mate",
    "is_recapture",
    "promotes",
]

PRINCIPLE_FEATURES = [
    "develops",
    "castles",
    "forfeits_castling",
    "center_control",
    "center_pawn",
    "mobility",
    "opp_mobility",
    "king_shield",
    "king_exposure",
    "king_pressure",
    "passed_push",
    "creates_isolated",
    "creates_doubled",
    "simplify_when_ahead",
    "early_queen",
    "rook_open_file",
    "king_activity",
    "retreat",
    "advance",
    "piece_knight",
    "piece_bishop",
    "piece_rook",
    "piece_queen",
    "piece_king",
]

FEATURES = TACTICAL_FEATURES + PRINCIPLE_FEATURES


# --------------------------------------------------------------------------- helpers


def see_square(board: chess.Board, sq: chess.Square) -> int:
    """Material the side to move can win by capturing on `sq`, with best play (>= 0).

    Uses legal captures only, so pins and x-rays are handled by the move generator.
    The capturer always uses its least valuable legal attacker; either side may stop.
    """
    target = board.piece_type_at(sq)
    if target is None or target == chess.KING:
        return 0
    caps = [
        m
        for m in board.generate_legal_captures(chess.BB_ALL, chess.BB_SQUARES[sq])
        if m.to_square == sq
    ]
    if not caps:
        return 0
    m = min(caps, key=lambda mv: VAL[board.piece_type_at(mv.from_square)])
    gain = VAL[target]
    if m.promotion:
        gain += VAL[m.promotion] - 1
    board.push(m)
    val = gain - see_square(board, sq)
    board.pop()
    return max(0, val)


def captured_value(board: chess.Board, move: chess.Move) -> int:
    if board.is_en_passant(move):
        return 1
    pt = board.piece_type_at(move.to_square)
    return VAL[pt] if pt else 0


def see_move(board: chess.Board, move: chess.Move) -> int:
    """Net material from making `move`, including the opponent's best recapture sequence."""
    gain = captured_value(board, move)
    if move.promotion:
        gain += VAL[move.promotion] - 1
    board.push(move)
    loss = see_square(board, move.to_square)
    board.pop()
    return gain - loss


def max_loss(board: chess.Board, color: chess.Color, exclude: int | None = None) -> tuple[int, dict]:
    """Largest material `color` would lose to a capture by the side to move (`not color`).

    Returns (max loss, {square: loss}) over `color`'s non-king pieces that are attacked.
    `board.turn` must be `not color`.
    """
    losses = {}
    for sq in chess.SquareSet(board.occupied_co[color] & ~board.kings):
        if sq == exclude or not board.is_attacked_by(not color, sq):
            continue
        loss = see_square(board, sq)
        if loss:
            losses[sq] = loss
    return (max(losses.values()) if losses else 0), losses


def null_pushed(board: chess.Board) -> chess.Board:
    """A copy of `board` with the side to move flipped (a 'pass')."""
    b = board.copy(stack=False)
    b.push(chess.Move.null())
    return b


def king_zone(sq: chess.Square) -> chess.SquareSet:
    return chess.SquareSet(chess.BB_KING_ATTACKS[sq] | chess.BB_SQUARES[sq])


def attacks_on_zone(board: chess.Board, attacker: chess.Color, king_color: chess.Color) -> int:
    ksq = board.king(king_color)
    if ksq is None:
        return 0
    return sum(len(board.attackers(attacker, s)) for s in king_zone(ksq))


def pawn_shield(board: chess.Board, color: chess.Color) -> int:
    """Own pawns on the king's file and adjacent files, one or two ranks in front.

    Only counted when the king is on its first two ranks; otherwise 0.
    """
    ksq = board.king(color)
    if ksq is None:
        return 0
    rank = chess.square_rank(ksq) if color == chess.WHITE else 7 - chess.square_rank(ksq)
    if rank > 1:
        return 0
    f = chess.square_file(ksq)
    step = 1 if color == chess.WHITE else -1
    n = 0
    for df in (-1, 0, 1):
        ff = f + df
        if not 0 <= ff <= 7:
            continue
        for dr in (1, 2):
            rr = chess.square_rank(ksq) + step * dr
            if 0 <= rr <= 7:
                p = board.piece_at(chess.square(ff, rr))
                if p and p.piece_type == chess.PAWN and p.color == color:
                    n += 1
    return n


def relative_rank(sq: chess.Square, color: chess.Color) -> int:
    r = chess.square_rank(sq)
    return r if color == chess.WHITE else 7 - r


def is_passed(board: chess.Board, sq: chess.Square, color: chess.Color) -> bool:
    f, r = chess.square_file(sq), chess.square_rank(sq)
    for ff in (f - 1, f, f + 1):
        if not 0 <= ff <= 7:
            continue
        for s in chess.SquareSet(board.pieces_mask(chess.PAWN, not color) & chess.BB_FILES[ff]):
            rr = chess.square_rank(s)
            if (color == chess.WHITE and rr > r) or (color == chess.BLACK and rr < r):
                return False
    return True


def pawn_structure(board: chess.Board, color: chess.Color) -> tuple[int, int]:
    """(isolated pawns, extra pawns on doubled files) for `color`."""
    files = [len(chess.SquareSet(board.pieces_mask(chess.PAWN, color) & chess.BB_FILES[f])) for f in range(8)]
    isolated = sum(
        n for f, n in enumerate(files) if n and (f == 0 or not files[f - 1]) and (f == 7 or not files[f + 1])
    )
    doubled = sum(n - 1 for n in files if n > 1)
    return isolated, doubled


def material(board: chess.Board, color: chess.Color, pawns: bool = True) -> int:
    types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN] if pawns else [
        chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
    return sum(VAL[pt] * len(board.pieces(pt, color)) for pt in types)


def file_openness(board: chess.Board, f: int, color: chess.Color) -> float:
    """1 for an open file, 0.5 for half-open (no own pawns), 0 otherwise."""
    own = board.pieces_mask(chess.PAWN, color) & chess.BB_FILES[f]
    opp = board.pieces_mask(chess.PAWN, not color) & chess.BB_FILES[f]
    if own:
        return 0.0
    return 0.5 if opp else 1.0


def centralisation(sq: chess.Square) -> float:
    """Negative Chebyshev-ish distance to the centre: 0 in the centre, -3 in a corner."""
    f, r = chess.square_file(sq), chess.square_rank(sq)
    return -(max(abs(2 * f - 7), abs(2 * r - 7)) // 2)


START_MINORS = {
    chess.WHITE: {chess.B1, chess.G1, chess.C1, chess.F1},
    chess.BLACK: {chess.B8, chess.G8, chess.C8, chess.F8},
}


# --------------------------------------------------------------------------- phases


def game_phase(board: chess.Board) -> str:
    """Observed phase: 'endgame' if non-pawn material on the board <= 13 pawns (both sides
    combined), else 'opening' before move 11, else 'middlegame'."""
    npm = material(board, chess.WHITE, pawns=False) + material(board, chess.BLACK, pawns=False)
    if npm <= 13:
        return "endgame"
    return "opening" if board.fullmove_number <= 10 else "middlegame"


# --------------------------------------------------------------------------- main


@dataclass
class PositionContext:
    """Per-position quantities computed once and shared by all legal moves."""

    us: chess.Color
    loss_before: dict  # own square -> material at risk before moving
    iso_before: int
    dbl_before: int
    npm_before: int
    balance: int  # own material minus opponent material, in pawns
    castling_rights_before: int
    last_capture_sq: int | None


def position_context(board: chess.Board, last_capture_sq: int | None) -> PositionContext:
    us = board.turn
    _, loss_before = max_loss(null_pushed(board), us)
    iso, dbl = pawn_structure(board, us)
    npm = material(board, chess.WHITE, pawns=False) + material(board, chess.BLACK, pawns=False)
    bal = material(board, us) - material(board, not us)
    rights = bin(board.castling_rights & (chess.BB_RANK_1 if us == chess.WHITE else chess.BB_RANK_8)).count("1")
    return PositionContext(us, loss_before, iso, dbl, npm, bal, rights, last_capture_sq)


def move_features(board: chess.Board, move: chess.Move, ctx: PositionContext) -> dict[str, float]:
    """Compute all features for one legal move. `board` is restored before returning."""
    us, them = ctx.us, not ctx.us
    piece = board.piece_type_at(move.from_square)
    is_cap = board.is_capture(move)
    f: dict[str, float] = {}

    # --- before-move quantities that depend on the move
    f["see_gain"] = see_move(board, move)
    f["is_capture"] = float(is_cap)
    f["is_check"] = float(board.gives_check(move))
    f["is_recapture"] = float(is_cap and ctx.last_capture_sq == move.to_square)
    f["promotes"] = float(move.promotion == chess.QUEEN)
    f["escapes"] = float(ctx.loss_before.get(move.from_square, 0))
    f["castles"] = float(board.is_castling(move))
    f["develops"] = float(piece in (chess.KNIGHT, chess.BISHOP) and move.from_square in START_MINORS[us])
    f["early_queen"] = float(piece == chess.QUEEN and board.fullmove_number <= 10)
    to_rank, from_rank = relative_rank(move.to_square, us), relative_rank(move.from_square, us)
    f["retreat"] = float(piece not in (chess.PAWN, chess.KING) and to_rank < from_rank)
    f["advance"] = (to_rank - from_rank) / 7.0 if piece != chess.KING else 0.0
    f["center_pawn"] = float(piece == chess.PAWN and move.to_square in CENTER)
    f["rook_open_file"] = (
        file_openness(board, chess.square_file(move.to_square), us)
        - file_openness(board, chess.square_file(move.from_square), us)
        if piece == chess.ROOK
        else 0.0
    )
    f["king_activity"] = (
        float(centralisation(move.to_square) - centralisation(move.from_square)) if piece == chess.KING else 0.0
    )
    for name, pt in [("piece_knight", chess.KNIGHT), ("piece_bishop", chess.BISHOP), ("piece_rook", chess.ROOK),
                     ("piece_queen", chess.QUEEN), ("piece_king", chess.KING)]:
        f[name] = float(piece == pt)

    # --- after-move quantities
    board.push(move)
    try:
        f["is_mate"] = float(board.is_checkmate())
        # Opponent to move: what do we leave hanging (excluding the moved piece, which
        # see_gain already prices)?
        f["hangs_value"], _ = max_loss(board, us, exclude=move.to_square)
        f["opp_mobility"] = board.legal_moves.count() / 10.0
        f["allows_mate"] = 0.0
        if not f["is_mate"]:
            for reply in board.legal_moves:
                if board.gives_check(reply):
                    board.push(reply)
                    mate = board.is_checkmate()
                    board.pop()
                    if mate:
                        f["allows_mate"] = 1.0
                        break
        # Our view after a 'pass' by the opponent: our threats and our mobility.
        nb = null_pushed(board)
        f["threat_value"], _ = max_loss(nb, them)
        f["mobility"] = nb.legal_moves.count() / 10.0

        f["center_control"] = float(sum(len(board.attackers(us, s)) for s in CENTER))
        f["king_shield"] = float(pawn_shield(board, us))
        f["king_exposure"] = float(attacks_on_zone(board, them, us))
        f["king_pressure"] = float(attacks_on_zone(board, us, them))
        iso, dbl = pawn_structure(board, us)
        f["creates_isolated"] = float(iso - ctx.iso_before)
        f["creates_doubled"] = float(dbl - ctx.dbl_before)
        f["passed_push"] = (
            relative_rank(move.to_square, us) / 7.0
            if piece == chess.PAWN and is_passed(board, move.to_square, us)
            else 0.0
        )
        npm_after = material(board, chess.WHITE, pawns=False) + material(board, chess.BLACK, pawns=False)
        bal = max(-5, min(5, ctx.balance)) / 5.0
        f["simplify_when_ahead"] = bal * (ctx.npm_before - npm_after) / 3.0
        rights = bin(board.castling_rights & (chess.BB_RANK_1 if us == chess.WHITE else chess.BB_RANK_8)).count("1")
        lost = ctx.castling_rights_before - rights
        f["forfeits_castling"] = float(lost > 0 and not f["castles"])
    finally:
        board.pop()

    return {k: float(f[k]) for k in FEATURES}


def is_tactical_position(board: chess.Board, ctx: PositionContext, feats: list[dict]) -> bool:
    """A position is 'tactical' if the mover is in check, has a piece en prise, or has a
    move that wins material by SEE. Otherwise it is 'quiet'."""
    return board.is_check() or bool(ctx.loss_before) or any(x["see_gain"] > 0 for x in feats)
