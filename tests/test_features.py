import chess
import pytest

from ecp.features import (
    FEATURES,
    centralisation,
    game_phase,
    move_features,
    pawn_shield,
    pawn_structure,
    position_context,
    see_move,
)


def feats(fen: str, uci: str, last_capture_sq=None) -> dict:
    b = chess.Board(fen)
    ctx = position_context(b, last_capture_sq)
    before = b.fen()
    out = move_features(b, chess.Move.from_uci(uci), ctx)
    assert b.fen() == before, "board must be restored"
    return out


# ------------------------------------------------------------------ SEE


def test_see_free_piece():
    # White queen takes an undefended knight.
    b = chess.Board("4k3/8/8/3n4/8/8/8/3QK3 w - - 0 1")
    assert see_move(b, chess.Move.from_uci("d1d5")) == 3


def test_see_defended_pawn_by_queen_loses():
    # Qxd5 where d5 pawn is defended by e6 pawn: win 1, lose 9.
    b = chess.Board("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1")
    assert see_move(b, chess.Move.from_uci("d1d5")) == -8


def test_see_equal_trade():
    # Nxd5 nxd5? Knight takes knight defended by pawn: +3 -3 = 0.
    b = chess.Board("4k3/8/4p3/3n4/8/4N3/8/4K3 w - - 0 1")
    assert see_move(b, chess.Move.from_uci("e3d5")) == 0


def test_see_quiet_move_into_attack():
    # Knight to a square attacked by a pawn loses the knight.
    b = chess.Board("4k3/8/4p3/8/8/8/8/2N1K3 w - - 0 1")
    assert see_move(b, chess.Move.from_uci("c1b3")) == 0
    b = chess.Board("4k3/8/4p3/8/8/4N3/8/4K3 w - - 0 1")  # e6 pawn guards d5
    assert see_move(b, chess.Move.from_uci("e3d5")) == -3


# ------------------------------------------------------------------ tactical features


def test_hangs_value_when_defender_moves():
    # Knight on c3 defends the e4 pawn? Use: white rook a1 defends knight a5 attacked by
    # black bishop c7. Moving the rook off the a-file leaves the knight hanging.
    fen = "4k3/2b5/8/N7/8/8/8/R3K3 w - - 0 1"
    assert feats(fen, "a1b1")["hangs_value"] == 3
    assert feats(fen, "a1a2")["hangs_value"] == 0


def test_threat_value():
    # Rook to the d-file attacks an undefended black queen on d8.
    fen = "3q3k/8/8/8/8/8/8/R3K3 w - - 0 1"
    assert feats(fen, "a1d1")["threat_value"] == 9
    assert feats(fen, "a1b1")["threat_value"] == 0


def test_escapes():
    # White knight on d5 attacked by e6 pawn; moving it away escapes 3.
    fen = "4k3/8/4p3/3N4/8/8/8/4K3 w - - 0 1"
    assert feats(fen, "d5c3")["escapes"] == 3
    assert feats(fen, "e1d1")["escapes"] == 0


def test_mate_and_allows_mate():
    # Back-rank mate available: Ra8#.
    fen = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"
    assert feats(fen, "a1a8")["is_mate"] == 1
    # Fool's mate: after 1.f3 e5, 2.g4?? allows Qh4#, 2.e4 does not.
    fen2 = "rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2"
    assert feats(fen2, "g2g4")["allows_mate"] == 1
    assert feats(fen2, "e2e4")["allows_mate"] == 0


def test_recapture():
    fen = "4k3/8/8/3p4/4P3/8/8/4K3 b - - 0 1"
    b = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 b - - 0 1")
    assert feats(fen, "d5e4", last_capture_sq=chess.E4)["is_recapture"] == 1
    assert feats(fen, "d5e4", last_capture_sq=None)["is_recapture"] == 0
    assert b.is_capture(chess.Move.from_uci("d5e4"))


# ------------------------------------------------------------------ principle features


def test_start_position_features():
    start = chess.STARTING_FEN
    nf3 = feats(start, "g1f3")
    assert nf3["develops"] == 1 and nf3["piece_knight"] == 1
    e4 = feats(start, "e2e4")
    assert e4["center_pawn"] == 1 and e4["develops"] == 0
    assert e4["center_control"] > feats(start, "a2a3")["center_control"]
    assert e4["mobility"] > feats(start, "h2h3")["mobility"]


def test_castling_and_forfeit():
    fen = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"
    assert feats(fen, "e1g1")["castles"] == 1
    assert feats(fen, "e1g1")["forfeits_castling"] == 0
    assert feats(fen, "e1f1")["forfeits_castling"] == 1
    assert feats(fen, "h1g1")["forfeits_castling"] == 1


def test_retreat_and_advance():
    fen = "4k3/8/8/3N4/8/8/8/4K3 w - - 0 1"
    assert feats(fen, "d5b4")["retreat"] == 1
    assert feats(fen, "d5c7")["retreat"] == 0
    assert feats(fen, "d5c7")["advance"] == pytest.approx(2 / 7)


def test_pawn_structure_and_shield():
    b = chess.Board("4k3/8/8/8/8/2P5/P1P5/6K1 w - - 0 1")
    iso, dbl = pawn_structure(b, chess.WHITE)
    assert iso == 3 and dbl == 1  # a2 isolated, c2+c3 isolated, doubled c-file
    b = chess.Board("4k3/8/8/8/8/8/5PPP/6K1 w - - 0 1")
    assert pawn_shield(b, chess.WHITE) == 3


def test_passed_push():
    fen = "4k3/8/8/3P4/8/8/8/4K3 w - - 0 1"
    assert feats(fen, "d5d6")["passed_push"] == pytest.approx(5 / 7)


def test_simplify_when_ahead():
    # White is up a rook and trades queens.
    fen = "4k3/8/3q4/8/8/3Q4/8/R3K3 w - - 0 1"
    up = feats(fen, "d3d6")
    assert up["simplify_when_ahead"] > 0


def test_king_activity_and_centralisation():
    assert centralisation(chess.D4) == 0 and centralisation(chess.A1) == -3
    fen = "8/8/8/8/8/8/k7/6K1 w - - 0 1"
    assert feats(fen, "g1f2")["king_activity"] == 1


def test_phase():
    assert game_phase(chess.Board()) == "opening"
    assert game_phase(chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 0 40")) == "endgame"


def test_all_features_present_and_finite():
    b = chess.Board()
    ctx = position_context(b, None)
    for m in b.legal_moves:
        out = move_features(b, m, ctx)
        assert list(out) == FEATURES
        assert all(v == v for v in out.values())
