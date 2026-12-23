"""v3 helpers: material descriptors, phase schemes, and weighted / game-clustered evaluation."""

from __future__ import annotations

import chess
import numpy as np
import pandas as pd

from ecp.features import material

PHASE_SCHEMES = {
    "none": ["all"],
    "three": ["opening", "middlegame", "endgame"],
    "six": ["opening", "mid_queens", "mid_noqueens", "end_queen", "end_rook", "end_minor"],
}


def descriptors(fen: str) -> dict:
    """Crisp material descriptors of a position (both sides combined)."""
    b = chess.Board(fen)
    return {
        "queens": len(b.pieces(chess.QUEEN, chess.WHITE)) + len(b.pieces(chess.QUEEN, chess.BLACK)),
        "rooks": len(b.pieces(chess.ROOK, chess.WHITE)) + len(b.pieces(chess.ROOK, chess.BLACK)),
        "minors": sum(len(b.pieces(pt, c)) for pt in (chess.KNIGHT, chess.BISHOP) for c in (chess.WHITE, chess.BLACK)),
        "npm": material(b, chess.WHITE, pawns=False) + material(b, chess.BLACK, pawns=False),
        "fullmove": b.fullmove_number,
    }


def add_descriptors(pos: pd.DataFrame) -> pd.DataFrame:
    if "queens" in pos:
        return pos
    d = pd.DataFrame([descriptors(f) for f in pos["fen"]], index=pos.index)
    return pd.concat([pos, d], axis=1)


def phase_index(pos: pd.DataFrame, scheme: str) -> np.ndarray:
    """Cell index per position. 'three' reproduces features.game_phase exactly."""
    pos = add_descriptors(pos)
    end = pos["npm"].to_numpy() <= 13
    opening = ~end & (pos["fullmove"].to_numpy() <= 10)
    if scheme == "none":
        return np.zeros(len(pos), dtype=int)
    if scheme == "three":
        return np.where(end, 2, np.where(opening, 0, 1))
    if scheme == "six":
        q = pos["queens"].to_numpy() > 0
        r = pos["rooks"].to_numpy() > 0
        mid = np.where(q, 1, 2)
        endc = np.where(q, 3, np.where(r, 4, 5))
        return np.where(end, endc, np.where(opening, 0, mid))
    raise ValueError(scheme)


def weighted_mean(x: np.ndarray, w: np.ndarray | None) -> float:
    return float(np.mean(x)) if w is None else float(np.sum(w * x) / np.sum(w))


def cluster_boot(diff: np.ndarray, groups: np.ndarray, w: np.ndarray | None = None, n: int = 1000,
                 seed: int = 0) -> tuple[float, float]:
    """90% interval of a (weighted) mean, resampling whole games (positions in a game are correlated)."""
    w = np.ones_like(diff) if w is None else w
    codes, inv = np.unique(groups, return_inverse=True)
    sx = np.bincount(inv, weights=w * diff, minlength=len(codes))
    sw = np.bincount(inv, weights=w, minlength=len(codes))
    rng = np.random.default_rng(seed)
    m = []
    for _ in range(n):
        idx = rng.integers(0, len(codes), len(codes))
        m.append(sx[idx].sum() / sw[idx].sum())
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))
