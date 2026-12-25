"""The Rust port (ecp_core) must reproduce the Python reference exactly (docs/design.md §3.8).

Skipped if the extension is not built (`cd rust/ecp_core && maturin develop --release`).
The large check is scripts/check_rust_parity.py; these are quick, fixed cases.
"""

import random

import chess
import numpy as np
import pytest

ecp_core = pytest.importorskip("ecp_core")

from ecp.lookahead import move_features, root_balance  # noqa: E402
from ecp.search import resolve_pv  # noqa: E402
from ecp.search_b import Evaluator, b_values, phi_tilde, searched_moves  # noqa: E402

FENS = [
    chess.STARTING_FEN,
    "r3k2r/8/8/8/1b6/8/8/R3K2R w KQkq - 0 1",          # castling, one side through attack
    "8/8/8/8/k2Pp2Q/8/8/4K3 b - d3 0 1",               # en passant that would expose the king
    "8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1",               # legal en passant
    "1n2k3/2P5/8/8/8/8/8/4K3 w - - 0 1",               # promotions, with capture
    "4k3/8/8/8/8/5n2/8/r3K3 w - - 0 1",                # double check
    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",                  # stalemate
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "2kr1b1r/ppp1q1pp/3p1n2/8/3nPQ2/1BNP4/PPP3PP/R1B2RK1 b - - 4 11",
]


def _evaluator(seed=0):
    from ecp.lookahead import MOVE_FEATURES
    from ecp.v3features import V3F_FEATURES
    rng = np.random.default_rng(seed)
    feats = list(V3F_FEATURES)
    W, mean, std = rng.normal(size=len(feats)), rng.normal(size=len(feats)) * 0.1, rng.uniform(0.5, 2, len(feats))
    ev = Evaluator.from_fit(feats, W, mean, std)
    assert len(ev.psi_mean) == len(MOVE_FEATURES)
    idx = {n: i for i, n in enumerate(ev.phi_names)}
    order = [idx[n] for n in ecp_core.PHI]
    evr = ([float(x) for x in ev.phi_mean[order]], [float(x) for x in ev.phi_scale[order]],
           [float(x) for x in ev.psi_mean], [float(x) for x in ev.psi_scale])
    return ev, evr


@pytest.mark.parametrize("fen", FENS)
def test_moves_and_features(fen):
    b = chess.Board(fen)
    assert ecp_core.legal_moves(fen) == [m.uci() for m in b.legal_moves]
    assert ecp_core.legal_captures(fen) == [m.uci() for m in b.generate_legal_captures()]
    ev, _ = _evaluator()
    rb = root_balance(b)
    assert ecp_core.root_balance(fen) == rb
    for us in (chess.WHITE, chess.BLACK):
        py = dict(zip(ev.phi_names, phi_tilde(b, us, rb, ev.phi_names)))
        rs = dict(zip(ecp_core.PHI, ecp_core.phi(fen, us, rb)))
        assert all(abs(py[n] - rs[n]) < 1e-12 for n in ev.phi_names)
    for m in b.legal_moves:
        assert ecp_core.move_features(fen, m.uci(), None) == move_features(b, m, None)


@pytest.mark.parametrize("fen", FENS)
def test_resolve_and_search(fen):
    b = chess.Board(fen)
    v, line = resolve_pv(b)
    assert ecp_core.resolve_pv(fen) == (v, [m.uci() for m in line])
    ev, evr = _evaluator(1)
    if not b.is_game_over():
        assert set(ecp_core.searched_moves(fen, evr, 6, None)) == {m.uci() for m in searched_moves(b, ev, 6, None)}
    for depth, k in [(1, None), (1, 6)]:
        ms, v0, lv = b_values(b, ev, depth, k)
        msr, v0r, lvr = ecp_core.b_values(fen, evr, depth, k)
        assert [m.uci() for m in ms] == msr
        assert np.allclose(v0, v0r, atol=1e-12)
        for x, y in zip(lv, lvr):
            assert np.allclose(sorted(x), sorted(y), atol=1e-12)


def test_argsort_matches_numpy():
    rng = random.Random(0)
    for _ in range(2000):
        n = rng.randint(1, 60)
        x = [rng.randint(0, rng.randint(1, 6)) * 0.37 for _ in range(n)]
        assert ecp_core.np_argsort(x) == np.argsort(np.array(x)).tolist()


@pytest.mark.parametrize("fen", FENS)
def test_leaf_phi(fen):
    """b_leaf_phi (joint fit, design §3.9): Rust == Python, and scoring it gives b_values' leaves."""
    from ecp.search_b import b_leaf_phi
    b = chess.Board(fen)
    ev, evr = _evaluator(2)
    order = [list(ecp_core.PHI).index(n) for n in ev.phi_names]
    for depth, k in [(1, None), (1, 6), (2, 6)]:
        ms, lp = b_leaf_phi(b, ev, depth, k)
        _, _, lv = b_values(b, ev, depth, k)
        msr, lr = ecp_core.b_leaf_phi(fen, evr, depth, k)
        assert [m.uci() for m in ms] == msr
        for x, y, vals in zip(lp, lr, lv):
            y = np.array(y).reshape(-1, 20)[:, order]
            assert x.shape == y.shape and np.allclose(x, y, atol=1e-12)
            assert np.allclose([ev.value(f) for f in x], vals, atol=1e-12)


SELS = ["f", "h6", "p6", "v6", "d6", "h6r", "d3c", "h12"]


@pytest.mark.parametrize("fen", FENS)
def test_select_and_b_values_sel(fen):
    """Candidate selection (design §3.10): Rust == Python, and h6/h6 == b_values with k = 6."""
    from ecp.search_b import Sel, b_values_sel, select_moves
    b = chess.Board(fen)
    ev, evr = _evaluator(3)
    t = lambda s: (s.k, s.rank, s.reduce, s.calibrate)  # noqa: E731
    root = (not b.turn, 0.2)
    for name in SELS:
        s = Sel.parse(name)
        py = select_moves(b, ev, s, None, root)
        rs = ecp_core.select_moves(fen, evr, t(s), None, root)
        assert rs == ([m.uci() for m in py[0]], [m.uci() for m in py[1]])
    assert b_values_sel(b, ev, 2, Sel(6), Sel(6)) == b_values(b, ev, 2, 6)
    for r, f in [("f", "h6"), ("h6", "f"), ("p6", "p6"), ("h6r", "h6"), ("p3r", "p6"), ("d6", "v6"),
                 ("d3c", "v3"), ("d6c", "f")]:
        ms, v0, lv = b_values_sel(b, ev, 2, Sel.parse(r), Sel.parse(f))
        msr, v0r, lvr = ecp_core.b_values_sel(fen, evr, 2, t(Sel.parse(r)), t(Sel.parse(f)))
        assert [m.uci() for m in ms] == msr
        assert np.allclose(v0, v0r, atol=1e-12)
        assert all(len(x) == len(y) and np.allclose(x, y, atol=1e-12) for x, y in zip(lv, lvr))


@pytest.mark.parametrize("fen", FENS)
def test_b_values_deep(fen):
    """The depth ladder's recursion (design §3.11) at depths 3 and 4: Rust == Python."""
    from ecp.search_b import Sel, b_values_sel
    b = chess.Board(fen)
    ev, evr = _evaluator(4)
    t = lambda s: (s.k, s.rank, s.reduce, s.calibrate)  # noqa: E731
    for depth, r, f in [(3, "d2c", "v2"), (3, "h2", "p2"), (4, "d1c", "v1")]:
        ms, v0, lv = b_values_sel(b, ev, depth, Sel.parse(r), Sel.parse(f))
        msr, v0r, lvr = ecp_core.b_values_sel(fen, evr, depth, t(Sel.parse(r)), t(Sel.parse(f)))
        assert [m.uci() for m in ms] == msr
        assert np.allclose(v0, v0r, atol=1e-12)
        assert all(len(x) == len(y) and np.allclose(x, y, atol=1e-12) for x, y in zip(lv, lvr))


@pytest.mark.parametrize("fen", FENS)
def test_b_values_ab(fen):
    """Full width by alpha-beta (design §3.12) == plain full width, bit for bit, for any ordering."""
    _, evr = _evaluator(5)
    full = (None, "habit", False, False)
    nlegal = chess.Board(fen).legal_moves.count()
    for depth in (1, 2, 3) if nlegal <= 30 else (1, 2):
        ref = ecp_core.b_values_sel(fen, evr, depth, full, full)
        for order in (1, 2, 99):
            assert ecp_core.b_values_ab(fen, evr, depth, order) == ref
