import chess
import numpy as np

from ecp.explain import PositionView, rating_contrast, render_contrast
from ecp.features import FEATURES


def test_contrast_wording_has_correct_signs():
    """Weak band loves captures, strong band doesn't. Move c (d4) is 'a capture', move a (e4)
    is not. The explanation must say d4 is the capture and the strong player is put off by it."""
    board = chess.Board()
    moves = [chess.Move.from_uci("e2e4"), chess.Move.from_uci("d2d4")]
    F = len(FEATURES)
    cap = FEATURES.index("is_capture")
    X = np.zeros((2, F), dtype=np.float32)
    X[1, cap] = 1.0
    W = np.zeros((10, 2, 1, F), dtype=np.float32)  # (S, B, P, F)
    W[:, 0, 0, cap] = 2.0  # weak band likes captures
    W[:, 1, 0, cap] = -1.0  # strong band dislikes them
    W += np.random.default_rng(0).normal(scale=0.01, size=W.shape).astype(np.float32)
    view = PositionView(board, moves, X, phase_idx=0)
    con = rating_contrast(view, W, band_weak=0, band_strong=1, top=1)
    assert con is not None
    assert con.move_strong == moves[0] and con.move_weak == moves[1]
    t = con.terms[0]
    assert t.feature == "is_capture" and t.mean > 0 and t.dx < 0 and t.dw < 0 and t.credible
    text = render_contrast(view, con, "weak", "strong")
    assert "d4 is a capture more than e4" in text
    assert "more put off by" in text
