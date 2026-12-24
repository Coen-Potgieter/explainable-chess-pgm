"""Explanations from the choice model.

Because utilities are linear, explanations are exact decompositions:

* **Why move a over move c (for one band)?**
      U_b(a) - U_b(c) = sum_f w_b[f] * (x_a[f] - x_c[f])
  and each term is a feature's contribution to the preference.

* **Why does band b' prefer a while band b prefers c (rating contrast)?**
      [U_b'(a) - U_b'(c)] - [U_b(a) - U_b(c)] = sum_f (w_b'[f] - w_b[f]) * (x_a[f] - x_c[f])
  and each term says how much the difference in how the two bands weight feature f
  pushes the stronger band towards a.

With posterior draws of W, each contribution gets a credible interval.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np

from ecp.features import FEATURES, move_features, position_context

# Plain-language phrasing for each feature, used in rendered explanations. "+" reads as
# "the move does more of this".
PHRASES = {
    "see_gain": "wins material (after exchanges)",
    "is_capture": "is a capture",
    "hangs_value": "leaves material hanging",
    "threat_value": "creates a threat on enemy material",
    "escapes": "rescues a piece that was under attack",
    "is_check": "gives check",
    "is_mate": "delivers checkmate",
    "allows_mate": "allows mate in one",
    "is_recapture": "recaptures",
    "promotes": "promotes a pawn",
    "develops": "develops a minor piece",
    "castles": "castles",
    "forfeits_castling": "gives up castling rights",
    "center_control": "controls the centre",
    "center_pawn": "puts a pawn in the centre",
    "mobility": "increases own mobility",
    "opp_mobility": "leaves the opponent more moves",
    "king_shield": "keeps the king's pawn shield",
    "king_exposure": "lets enemy pieces bear on the king",
    "king_pressure": "attacks the enemy king",
    "passed_push": "pushes a passed pawn",
    "creates_isolated": "creates isolated pawns",
    "creates_doubled": "creates doubled pawns",
    "simplify_when_ahead": "trades pieces when ahead",
    "early_queen": "brings the queen out early",
    "rook_open_file": "puts a rook on an open file",
    "king_activity": "activates the king",
    "retreat": "retreats a piece",
    "advance": "advances a piece",
    "piece_knight": "moves a knight",
    "piece_bishop": "moves a bishop",
    "piece_rook": "moves a rook",
    "piece_queen": "moves the queen",
    "piece_king": "moves the king",
}


@dataclass
class PositionView:
    board: chess.Board
    moves: list[chess.Move]
    X: np.ndarray  # standardised features (n_moves, F)
    phase_idx: int
    raw: np.ndarray | None = None  # unstandardised features, shown in rendered explanations


def featurize(board: chess.Board, mean: np.ndarray, std: np.ndarray, phase_idx: int,
              last_capture_sq: int | None = None) -> PositionView:
    ctx = position_context(board, last_capture_sq)
    moves = list(board.legal_moves)
    feats = [move_features(board, m, ctx) for m in moves]  # once per move, not once per feature
    raw = np.array([[d[f] for f in FEATURES] for d in feats], dtype=np.float32)
    return PositionView(board, moves, (raw - mean) / std, phase_idx, raw)


def move_probs(W_bp: np.ndarray, X: np.ndarray) -> np.ndarray:
    u = X @ W_bp
    u = u - u.max()
    p = np.exp(u)
    return p / p.sum()


@dataclass
class Term:
    """One feature's contribution to the strong band's extra preference for move a over c."""

    feature: str
    mean: float  # posterior mean of (w_strong - w_weak)[f] * (x_a - x_c)[f]
    q05: float
    q95: float
    dx: float  # x_a - x_c (standardised): > 0 means move a has more of the feature
    dw: float  # posterior mean of w_strong - w_weak: > 0 means the strong band likes it more
    raw_a: float | None = None  # unstandardised feature value for move a / move c
    raw_c: float | None = None

    @property
    def credible(self) -> bool:
        return self.q05 > 0 or self.q95 < 0


@dataclass
class Contrast:
    move_strong: chess.Move
    move_weak: chess.Move
    p_strong: dict  # band -> prob of move_strong
    p_weak: dict
    terms: list[Term]


CASTLES, PIECE_KING = FEATURES.index("castles"), FEATURES.index("piece_king")


def rating_contrast(view: PositionView, W_draws: np.ndarray, band_weak: int, band_strong: int,
                    top: int = 4) -> Contrast | None:
    """Explain why the strong band's most likely move differs from the weak band's.

    W_draws: (S, B, P, F) posterior draws. Returns None if both bands agree on the top move.
    Castling sets both `castles` and `piece_king`; when one of the two moves is castling,
    the king-move term is merged into the castling term so the explanation isn't split.
    """
    p = view.phase_idx
    W_mean = W_draws.mean(axis=0)
    pw = move_probs(W_mean[band_weak, p], view.X)
    ps = move_probs(W_mean[band_strong, p], view.X)
    a, c = int(ps.argmax()), int(pw.argmax())
    if a == c:
        return None
    return pair_contrast(view, W_draws, band_weak, band_strong, a, c, top)


def pair_contrast(view: PositionView, W_draws: np.ndarray, band_weak: int, band_strong: int, a: int, c: int,
                  top: int = 4) -> Contrast:
    """Decompose why the strong band prefers move index a over move index c more than the
    weak band does: sum_f (w_strong - w_weak)[f] * (x_a - x_c)[f], with posterior intervals."""
    p = view.phase_idx
    W_mean = W_draws.mean(axis=0)
    pw = move_probs(W_mean[band_weak, p], view.X)
    ps = move_probs(W_mean[band_strong, p], view.X)
    dx = view.X[a] - view.X[c]  # (F,)
    dW = W_draws[:, band_strong, p] - W_draws[:, band_weak, p]  # (S, F)
    contrib = dW * dx  # (S, F)
    dw_mean = dW.mean(0)
    if abs(dx[CASTLES]) > 1e-9:
        contrib[:, CASTLES] += contrib[:, PIECE_KING]
        contrib[:, PIECE_KING] = 0.0
        dw_mean[CASTLES] = contrib[:, CASTLES].mean() / dx[CASTLES]  # effective weight change
    mean = contrib.mean(0)
    lo, hi = np.percentile(contrib, [5, 95], axis=0)
    order = np.argsort(-np.abs(mean))[:top]
    return Contrast(
        move_strong=view.moves[a],
        move_weak=view.moves[c],
        p_strong={band_weak: float(pw[a]), band_strong: float(ps[a])},
        p_weak={band_weak: float(pw[c]), band_strong: float(ps[c])},
        terms=[Term(FEATURES[i], float(mean[i]), float(lo[i]), float(hi[i]), float(dx[i]), float(dw_mean[i]),
                    None if view.raw is None else float(view.raw[a, i]),
                    None if view.raw is None else float(view.raw[c, i]))
               for i in order],
    )


def render_contrast(view: PositionView, con: Contrast, label_weak: str, label_strong: str) -> str:
    """Each line states the two facts that make up a term: which move has more of the
    feature, and whether the stronger band is more drawn to or more put off by it."""
    b = view.board
    s_san, w_san = b.san(con.move_strong), b.san(con.move_weak)
    bw, bs = list(con.p_strong)
    lines = [
        f"A {label_weak} player most likely plays {w_san} (p={con.p_weak[bw]:.2f}); "
        f"a {label_strong} player prefers {s_san} (p={con.p_strong[bs]:.2f}, vs {con.p_weak[bs]:.2f} for {w_san}).",
        f"What pushes the stronger player from {w_san} towards {s_san} (+) or back (-):",
    ]
    for t in con.terms:
        more, less = (s_san, w_san) if t.dx > 0 else (w_san, s_san)
        feeling = "more drawn to" if t.dw > 0 else "more put off by"
        name = "castles (net of moving the king)" if t.feature == "castles" else PHRASES[t.feature]
        flag = "" if t.credible else "  [not credible: 90% interval spans 0]"
        vals = ""
        if t.raw_a is not None and t.raw_c is not None:
            v_more, v_less = (t.raw_a, t.raw_c) if t.dx > 0 else (t.raw_c, t.raw_a)
            vals = f" ({v_more:g} vs {v_less:g})"
        lines.append(f"  {t.mean:+.2f} [{t.q05:+.2f}, {t.q95:+.2f}]  {more} {name} more than {less}{vals}; "
                     f"a {label_strong} player is {feeling} this.{flag}")
    return "\n".join(lines)


def why_move(view: PositionView, W_bp: np.ndarray, a: int, c: int, top: int = 4) -> list[tuple[str, float]]:
    """Per-feature contributions to U(a) - U(c) for one weight vector."""
    contrib = W_bp * (view.X[a] - view.X[c])
    order = np.argsort(-np.abs(contrib))[:top]
    return [(FEATURES[i], float(contrib[i])) for i in order]
