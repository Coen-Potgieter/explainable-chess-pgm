import math

import chess

from ecp.v3features import (
    NEW_MOVE,
    NEW_STATE,
    PSI,
    V3_FEATURES,
    PopularityTables,
    new_move_features,
    new_state_features,
    popularity,
    position_features,
)


def _move_feats(fen, uci, last=None):
    b = chess.Board(fen)
    from ecp.v3features import _pinned_count

    return new_move_features(b, chess.Move.from_uci(uci), chess.Move.from_uci(last) if last else None,
                             _pinned_count(b, not b.turn))


def test_knight_fork_king_and_rook():
    # White knight e5 jumps to f7, forking the king on h8 and the rook on d8.
    fen = "3r3k/8/8/4N3/8/8/8/4K3 w - - 0 1"
    assert _move_feats(fen, "e5f7")["creates_fork"] == 1.0
    assert _move_feats(fen, "e5d3")["creates_fork"] == 0.0


def test_pin_against_king():
    # Bb5 pins the c6 knight to the e8 king.
    fen = "4k3/8/2n5/8/8/8/8/4KB2 w - - 0 1"
    assert _move_feats(fen, "f1b5")["pins"] == 1.0
    assert _move_feats(fen, "f1d3")["pins"] == 0.0


def test_responds_last_move():
    # Black just played ...Nc6 (b8c6); d4-d5 attacks it, Bb5 too; h3 doesn't.
    fen = "r1bqkbnr/pppppppp/2n5/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 1 2"
    assert _move_feats(fen, "d4d5", last="b8c6")["responds_last"] == 1.0
    assert _move_feats(fen, "h2h3", last="b8c6")["responds_last"] == 0.0
    assert _move_feats(fen, "d4d5", last=None)["responds_last"] == 0.0


def test_knight_rim():
    fen = chess.STARTING_FEN
    assert _move_feats(fen, "g1h3")["knight_rim"] == 1.0
    assert _move_feats(fen, "g1f3")["knight_rim"] == 0.0


def test_state_features_rook_seventh_outpost_bishops():
    # White: rook on c7, knight on d5 supported by e4 with no black c/e pawns ahead; two bishops.
    b = chess.Board("4k3/2R5/8/3N4/4P3/8/8/2B1KB2 w - - 0 1")
    f = dict(zip(NEW_STATE, new_state_features(b, chess.WHITE)))
    assert f["rook_seventh"] == 1.0
    assert f["outposts"] == 1.0
    assert f["bishop_pair"] == 1.0
    # From Black's view everything flips.
    g = dict(zip(NEW_STATE, new_state_features(b, chess.BLACK)))
    assert g["rook_seventh"] == -1.0 and g["outposts"] == -1.0 and g["bishop_pair"] == -1.0


def test_no_outpost_if_enemy_pawn_can_attack():
    b = chess.Board("4k3/8/2p5/3N4/4P3/8/8/4K3 w - - 0 1")  # c6 pawn already attacks d5
    b2 = chess.Board("4k3/2p5/8/3N4/4P3/8/8/4K3 w - - 0 1")  # c7 pawn can still come to c6
    assert dict(zip(NEW_STATE, new_state_features(b2, chess.WHITE)))["outposts"] == 0.0
    assert dict(zip(NEW_STATE, new_state_features(b, chess.WHITE)))["outposts"] == 0.0


def test_popularity_share_and_leave_one_out():
    t = PopularityTables({3: {"": {"e4": 3, "d4": 1}}, "strong": {}})
    b = chess.Board()
    moves = list(b.legal_moves)
    pb, ps = popularity(t, b, moves, [], mover_elo=1650)
    sans = [b.san(m) for m in moves]
    n = 4 + len(moves)
    assert math.isclose(pb[sans.index("e4")], math.log(4 / n))
    assert math.isclose(pb[sans.index("a3")], math.log(1 / n))
    assert ps == [0.0] * len(moves)  # out of book for strong players: constant, cancels
    pb2, _ = popularity(t, b, moves, [], mover_elo=1650, loo_band="e4")
    assert math.isclose(pb2[sans.index("e4")], math.log(3 / (3 + len(moves))))
    # Out of the opening window, or another band: zeros.
    assert popularity(t, b, moves, ["x"] * 16, 1650)[0] == [0.0] * len(moves)
    assert popularity(t, b, moves, [], 1250)[0] == [0.0] * len(moves)


def test_position_features_shape():
    b = chess.Board()
    moves, rows = position_features(b, None, None)
    assert len(moves) == 20 and all(len(r) == len(V3_FEATURES) for r in rows)
    assert len(PSI) == 16 + len(NEW_MOVE)


def test_redefined_state_features():
    from ecp.v3features import central_locks, redefined_state_features
    # White: two bishops vs black's two knights; d4/d5 and e4/e5 locked; the a2 pawn is not locked.
    b = chess.Board("4k3/8/2n1n3/3pp3/3PP3/8/P7/2B1KB2 w - - 0 1")
    assert central_locks(b) == 2
    f = redefined_state_features(b, chess.WHITE)
    assert f["minor_balance"] == 4.0          # (2 - 0) - (0 - 2)
    assert f["minor_x_locks"] == 4.0 * 2 / 4
    assert f["minor_x_pawns"] == 4.0 * 5 / 16
    assert f["king_exposure_q"] == 0.0         # no queens
    assert redefined_state_features(b, chess.BLACK)["minor_balance"] == -4.0


def test_rook_seventh_active():
    from ecp.v3features import redefined_state_features
    # Rook on c7 attacking the b7 pawn counts; with no pawns on the 7th and the king off the 8th it doesn't.
    assert redefined_state_features(chess.Board("8/1pR5/8/4k3/8/8/8/4K3 w - - 0 1"), chess.WHITE)["rook_seventh_active"] == 1.0
    assert redefined_state_features(chess.Board("8/2R5/8/4k3/8/8/8/4K3 w - - 0 1"), chess.WHITE)["rook_seventh_active"] == 0.0
    assert redefined_state_features(chess.Board("6k1/2R5/8/8/8/8/8/4K3 w - - 0 1"), chess.WHITE)["rook_seventh_active"] == 1.0


def test_king_exposure_gated_on_queens():
    from ecp.v3features import redefined_state_features
    b = chess.Board("4k3/8/8/8/8/8/3q4/4K3 w - - 0 1")   # black queen next to the white king
    assert redefined_state_features(b, chess.WHITE)["king_exposure_q"] > 0


def test_king_engaged_end_only_in_endgames():
    from ecp.v3features import redefined_state_features
    end = chess.Board("4k3/8/8/8/8/8/3r4/4K3 w - - 0 1")          # rook next to the white king, endgame
    assert redefined_state_features(end, chess.WHITE)["king_engaged_end"] > 0
    mid = chess.Board("r3k3/8/8/8/8/8/3q4/R2QK2R w - - 0 1")     # queens and rooks on: not an endgame
    assert redefined_state_features(mid, chess.WHITE)["king_engaged_end"] == 0.0
