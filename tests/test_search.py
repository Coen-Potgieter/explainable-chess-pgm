import chess

from ecp.search import material_leaf, move_losses, root_values


def test_material_leaf_side_to_move():
    b = chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
    assert material_leaf(b) == 9.0
    b.turn = chess.BLACK
    assert material_leaf(b) == -9.0


def test_depth1_sees_hanging_queen_after_quiescence():
    # Qd1-d5 puts the queen where the e6 pawn takes it: loses 9 vs the best (safe) move.
    b = chess.Board("4k3/8/4p3/8/8/8/8/3QK3 w - - 0 1")
    loss = move_losses(b, 1)
    assert loss["d1d5"] == 9.0
    assert loss["d1d2"] == 0.0


def test_depth1_resolves_exchange_sequence():
    # Nxe5? wins a pawn, then ...Nxe5 and the knight is lost for a pawn: net -2.
    # (Pawns on a2/h7 so the end position isn't a draw by insufficient material.)
    b = chess.Board("4k3/7p/2n5/4p3/8/5N2/P7/4K3 w - - 0 1")
    loss = move_losses(b, 1)
    assert loss["f3e5"] == 2.0


def test_mate_in_one_found():
    b = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    moves, vals, _ = root_values(b, 1)
    best = moves[vals.index(max(vals))]
    assert best.uci() == "a1a8" and max(vals) == 100.0


def test_checking_fork_found_through_check_evasions():
    # Nc7+ forks king and rook: quiescence searches all evasions when in check, then Nxa8, so
    # even depth 1 sees the rook won (+5 vs the start); a quiet move keeps the balance (-2).
    b = chess.Board("r3k3/7p/8/1N6/8/8/P7/4K3 w - - 0 1")
    for d in (1, 2):
        vals = dict(zip([m.uci() for m in root_values(b, d)[0]], root_values(b, d)[1]))
        assert vals["b5c7"] == 3.0 and vals["a2a3"] == -2.0


def test_quiesce_line_follows_the_exchange():
    from ecp.search import quiesce_line, quiesce
    # White to move can take e5 with the knight, but ...Nxe5 recaptures: best is to stand pat.
    b = chess.Board("4k3/7p/2n5/4p3/8/5N2/P7/4K3 w - - 0 1")
    assert quiesce_line(b) == []
    # Black just left a rook en prise on d5 to the e4 pawn: the line is exd5.
    b2 = chess.Board("4k3/7p/8/3r4/4P3/8/P7/4K3 w - - 0 1")
    assert [m.uci() for m in quiesce_line(b2)] == ["e4d5"]
    assert quiesce(b2, -1e9, 1e9, material_leaf, [0]) == material_leaf(b2) + 5
