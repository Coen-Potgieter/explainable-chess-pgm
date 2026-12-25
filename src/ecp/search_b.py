"""Variant B: principles looked ahead (docs/design.md §3.7).

The evaluator V_b,c(t) = v_b,c · z(φ̃(t)) uses the frozen depth-0 v3f position weights (band b,
phase cell c of the root), with φ̃ = the v3f position features without swing, threat and
mate_threat, from the root mover's perspective. Leaves are first resolved by the material
quiescence of search.py; φ̃ is evaluated at the end of its best line.

For every legal root move a this module returns
    v0(a)      V at the position after a (static, no quiescence)
    leaves(a)  depth 1: V(resolve(s_aa')) for each searched reply a'
               depth 2: max over our searched follow-ups a'' of V(resolve(s_aa'a'')) for each a'
               (V(s_aa') when the game ended after a')
The opponent's softmin over `leaves(a)` (with τ_b) is applied when fitting, so the search runs
once per position.

Searched moves below the root: all of them (full width), or candidates = forcing moves (captures,
promotions, checks) + the k quiet moves with the highest habit utility r_b,c · z(ψ) for the side
to move (the opponent's band = the player's band, since games are same-band).

Pure python-chess + numpy, so it can run in the demo.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np

from ecp.lookahead import MOVE_FEATURES, STATE_FEATURES, move_features, root_balance, state_features
from ecp.search import quiesce_line
from ecp.v3features import NEW_STATE, new_state_features, redefined_state_features

PROXIES = ("s_swing", "s_threat", "s_mate_threat")


@dataclass
class Evaluator:
    """Frozen weights for one (band, phase cell): position features and move habits."""

    phi_names: list[str]
    phi_mean: np.ndarray
    phi_scale: np.ndarray  # weight / std, so V = sum(scale * (raw - mean))
    psi_mean: np.ndarray
    psi_scale: np.ndarray  # habit weight / std, for ranking quiet candidates

    @classmethod
    def from_fit(cls, features: list[str], W: np.ndarray, mean: np.ndarray, std: np.ndarray) -> "Evaluator":
        """W: (F,) weights on standardised features for one band and cell; mean/std: (F,)."""
        idx = {f: i for i, f in enumerate(features)}
        phi = [f for f in features if f.startswith("s_") and f not in PROXIES]
        psi = [f"m_{k}" for k in MOVE_FEATURES]
        pi, si = [idx[f] for f in phi], [idx[f] for f in psi]
        return cls(phi, mean[pi], W[pi] / std[pi], mean[si], W[si] / std[si])

    def value(self, raw: np.ndarray) -> float:
        return float(np.dot(self.phi_scale, raw - self.phi_mean))

    def habit(self, raw: np.ndarray) -> float:
        return float(np.dot(self.psi_scale, raw - self.psi_mean))


def phi_tilde(board: chess.Board, us: chess.Color, root_bal: float, names: list[str]) -> np.ndarray:
    f = dict(zip((f"s_{k}" for k in STATE_FEATURES), state_features(board, us, root_bal, tactical=False)))
    f.update(zip((f"s_{k}" for k in NEW_STATE), new_state_features(board, us)))
    f.update({f"s_{k}": v for k, v in redefined_state_features(board, us).items()})
    return np.array([f[n] for n in names], dtype=np.float64)


def leaf_value(board: chess.Board, ev: Evaluator, us: chess.Color, root_bal: float) -> float:
    """V at the end of the material quiescence line from this position."""
    line = quiesce_line(board)
    for m in line:
        board.push(m)
    v = ev.value(phi_tilde(board, us, root_bal, ev.phi_names))
    for _ in line:
        board.pop()
    return v


def searched_moves(board: chess.Board, ev: Evaluator, k: int | None,
                   last_capture_sq: int | None) -> list[chess.Move]:
    """All legal moves (k None) or forcing moves + the k most habitual quiet moves."""
    moves = list(board.legal_moves)
    if k is None:
        return moves
    forcing, quiet = [], []
    for m in moves:
        (forcing if board.is_capture(m) or m.promotion or board.gives_check(m) else quiet).append(m)
    if len(quiet) > k:
        util = [ev.habit(np.asarray(move_features(board, m, last_capture_sq))) for m in quiet]
        quiet = [quiet[i] for i in np.argsort(util)[::-1][:k]]
    return forcing + quiet


def _cap(board: chess.Board, m: chess.Move) -> int | None:
    return m.to_square if board.is_capture(m) else None


def b_values(board: chess.Board, ev: Evaluator, depth: int, k: int | None = 6
             ) -> tuple[list[chess.Move], list[float], list[list[float]]]:
    """(root moves, v0 per move, leaf values per move) for depth 1 or 2."""
    us = board.turn
    rb = root_balance(board)
    roots = list(board.legal_moves)
    v0s, leaves = [], []
    for a in roots:
        ca = _cap(board, a)
        board.push(a)
        v0s.append(ev.value(phi_tilde(board, us, rb, ev.phi_names)))
        vals = []
        if not board.is_game_over():
            for r in searched_moves(board, ev, k, ca):
                cr = _cap(board, r)
                board.push(r)
                if depth == 1 or board.is_game_over():
                    vals.append(leaf_value(board, ev, us, rb) if depth == 1 else
                                ev.value(phi_tilde(board, us, rb, ev.phi_names)))
                else:
                    best = -np.inf
                    for f in searched_moves(board, ev, k, cr):
                        board.push(f)
                        best = max(best, leaf_value(board, ev, us, rb))
                        board.pop()
                    vals.append(best)
                board.pop()
        board.pop()
        leaves.append(vals)
    return roots, v0s, leaves


def leaf_phi(board: chess.Board, us: chess.Color, root_bal: float, names: list[str]) -> np.ndarray:
    """φ̃ at the end of the material quiescence line from this position (leaf_value before v)."""
    line = quiesce_line(board)
    for m in line:
        board.push(m)
    f = phi_tilde(board, us, root_bal, names)
    for _ in line:
        board.pop()
    return f


def b_leaf_phi(board: chess.Board, ev: Evaluator, depth: int, k: int | None = 6
               ) -> tuple[list[chess.Move], list[np.ndarray]]:
    """For the joint fit (docs/design.md §3.9): (root moves, leaf φ̃ per move, shape (n, 20)).

    Same tree as b_values. Depth 2: the leaf of each reply is our follow-up with the highest
    value under `ev` (the first on ties, as b_values' max), so ev.value(leaf) == b_values' leaf.
    """
    us = board.turn
    rb = root_balance(board)
    roots = list(board.legal_moves)
    n_phi = len(ev.phi_names)
    leaves = []
    for a in roots:
        ca = _cap(board, a)
        board.push(a)
        feats = []
        if not board.is_game_over():
            for r in searched_moves(board, ev, k, ca):
                cr = _cap(board, r)
                board.push(r)
                if depth == 1:
                    feats.append(leaf_phi(board, us, rb, ev.phi_names))
                elif board.is_game_over():
                    feats.append(phi_tilde(board, us, rb, ev.phi_names))
                else:
                    best, best_f = -np.inf, None
                    for f in searched_moves(board, ev, k, cr):
                        board.push(f)
                        x = leaf_phi(board, us, rb, ev.phi_names)
                        v = ev.value(x)
                        if v > best:
                            best, best_f = v, x
                        board.pop()
                    feats.append(best_f)
                board.pop()
        board.pop()
        leaves.append(np.array(feats, dtype=np.float64).reshape(-1, n_phi))
    return roots, leaves


@dataclass(frozen=True)
class Sel:
    """Move selection at a node (docs/design.md §3.10): k None = full width; rank "habit",
    "policy" (habit + V after the move), "value" (V after the move) or "danger" (replies: lowest
    depth-1 value from the root mover's side); reduce (replies only): unselected replies keep their
    depth-1 value, plus the searched replies' mean (depth 2 − depth 1) if calibrate."""

    k: int | None = 6
    rank: str = "habit"
    reduce: bool = False
    calibrate: bool = False

    @classmethod
    def parse(cls, s: str) -> "Sel":
        """'f' = full; 'h6' / 'p6' / 'v6' / 'd6' = habit / policy / value / danger with k = 6;
        trailing 'r' = reduce, 'c' = calibrated reduce."""
        if s == "f":
            return cls(None)
        red, cal = s[-1] in "rc", s[-1] == "c"
        body = s[:-1] if red else s
        ranks = {"h": "habit", "p": "policy", "v": "value", "d": "danger"}
        return cls(int(body[1:]), ranks[body[0]], red, cal)


def select_moves(board: chess.Board, ev: Evaluator, sel: Sel, last_capture_sq: int | None,
                 root: tuple[chess.Color, float] | None = None
                 ) -> tuple[list[chess.Move], list[chess.Move]]:
    """(searched, rest): forcing + the top-k quiet moves by the chosen utility; rest are the other
    quiet moves in legal order. Policy/value use V of the position after the move from the
    mover's side (root balance of this node); danger = −V(resolve(after the move)) from the root
    mover's side, `root` = (root mover, root balance)."""
    moves = list(board.legal_moves)
    if sel.k is None:
        return moves, []
    forcing, quiet = [], []
    for m in moves:
        (forcing if board.is_capture(m) or m.promotion or board.gives_check(m) else quiet).append(m)
    if len(quiet) <= sel.k:
        return forcing + quiet, []
    if sel.rank in ("habit", "policy"):
        util = [ev.habit(np.asarray(move_features(board, m, last_capture_sq))) for m in quiet]
    else:
        util = [0.0] * len(quiet)
    if sel.rank in ("policy", "value"):
        me, rb = board.turn, root_balance(board)
        for i, m in enumerate(quiet):
            board.push(m)
            util[i] = util[i] + ev.value(phi_tilde(board, me, rb, ev.phi_names))
            board.pop()
    elif sel.rank == "danger":
        us, rb = root
        for i, m in enumerate(quiet):
            board.push(m)
            util[i] = -leaf_value(board, ev, us, rb)
            board.pop()
    top = np.argsort(util)[::-1][:sel.k]
    picked = set(int(i) for i in top)
    return forcing + [quiet[i] for i in top], [m for i, m in enumerate(quiet) if i not in picked]


def _q_us(board: chess.Board, ev: Evaluator, d: int, us: chess.Color, rb: float, reply: Sel, follow: Sel,
          last_cap: int | None) -> float:
    """Q_us (design §3.11): our move at `board`, d plies left."""
    if d == 0:
        return leaf_value(board, ev, us, rb)
    if board.is_game_over():
        return ev.value(phi_tilde(board, us, rb, ev.phi_names))
    best = -np.inf
    for f in select_moves(board, ev, follow, last_cap, (us, rb))[0]:
        cf = _cap(board, f)
        board.push(f)
        best = max(best, _q_opp(board, ev, d - 1, us, rb, reply, follow, cf))
        board.pop()
    return best


def _q_opp(board: chess.Board, ev: Evaluator, d: int, us: chess.Color, rb: float, reply: Sel, follow: Sel,
           last_cap: int | None) -> float:
    """Q_opp (design §3.11): a later opponent node, hard min, d plies left."""
    if d == 0:
        return leaf_value(board, ev, us, rb)
    if board.is_game_over():
        return ev.value(phi_tilde(board, us, rb, ev.phi_names))
    return min(_reply_values(board, ev, d, us, rb, reply, follow, last_cap))


def _reply_values(board: chess.Board, ev: Evaluator, d: int, us: chess.Color, rb: float, reply: Sel,
                  follow: Sel, last_cap: int | None) -> list[float]:
    """Values of the opponent's replies at `board` (d plies left including the reply): the searched
    ones, then (reply.reduce) the unselected ones at depth 1, calibrated by the searched replies'
    mean (deep − depth 1), summed in order."""
    searched, rest = select_moves(board, ev, reply, last_cap, (us, rb))
    vals, diff = [], 0.0
    for r in searched:
        cr = _cap(board, r)
        board.push(r)
        vals.append(_q_us(board, ev, d - 1, us, rb, reply, follow, cr))
        if reply.calibrate and rest:
            diff += vals[-1] - leaf_value(board, ev, us, rb)
        board.pop()
    if reply.reduce:
        shift = diff / len(searched) if reply.calibrate and rest else 0.0
        for r in rest:
            board.push(r)
            vals.append(leaf_value(board, ev, us, rb) + shift)
            board.pop()
    return vals


def b_values_sel(board: chess.Board, ev: Evaluator, depth: int, reply: Sel, follow: Sel
                 ) -> tuple[list[chess.Move], list[float], list[list[float]]]:
    """b_values with separate selections for the opponent's replies and our follow-ups (§3.10),
    at any depth (§3.11): leaves(a) = the values of the opponent's first replies, each looked
    ahead depth − 1 more plies (our nodes max, later opponent nodes min). With reply.reduce,
    unselected replies get V(resolve(position after the reply)) (calibrated: plus the searched
    replies' mean deep − depth-1 shift), after the searched ones. Sel(6) / Sel(6) at depth 1 or 2
    gives b_values(..., k=6)."""
    us = board.turn
    rb = root_balance(board)
    roots = list(board.legal_moves)
    v0s, leaves = [], []
    for a in roots:
        ca = _cap(board, a)
        board.push(a)
        v0s.append(ev.value(phi_tilde(board, us, rb, ev.phi_names)))
        leaves.append([] if board.is_game_over() else _reply_values(board, ev, depth, us, rb, reply, follow, ca))
        board.pop()
    return roots, v0s, leaves

__all__ = ["Evaluator", "phi_tilde", "leaf_value", "leaf_phi", "searched_moves", "b_values", "b_leaf_phi",
           "Sel", "select_moves", "b_values_sel", "PROXIES"]
