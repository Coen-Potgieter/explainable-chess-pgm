"""Move-prediction metrics on ragged (per-legal-move) utilities.

Top-k accuracy is computed *exactly under random tie-breaking*: if the chosen move ties with
others, it counts fractionally. This matters for baselines such as uniform and material-only,
which tie on most moves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_softmax_np(u: np.ndarray, seg: np.ndarray, n_pos: int) -> np.ndarray:
    mx = np.full(n_pos, -np.inf)
    np.maximum.at(mx, seg, u)
    z = np.exp(u - mx[seg])
    s = np.zeros(n_pos)
    np.add.at(s, seg, z)
    return u - (np.log(s) + mx)[seg]


def per_position_metrics(u: np.ndarray, seg: np.ndarray, chosen_row: np.ndarray, k: int = 3) -> pd.DataFrame:
    """Return per-position NLL, p(chosen), and expected top-1 / top-k hits."""
    n_pos = len(chosen_row)
    u = u.astype(np.float64)
    lp = log_softmax_np(u, seg, n_pos)
    uc = u[chosen_row][seg]
    eps = 1e-9
    greater = np.zeros(n_pos)
    equal = np.zeros(n_pos)
    np.add.at(greater, seg, (u > uc + eps).astype(float))
    np.add.at(equal, seg, (np.abs(u - uc) <= eps).astype(float))  # includes chosen

    def topk(kk: int) -> np.ndarray:
        slots = np.clip(kk - greater, 0, None)
        return np.minimum(1.0, slots / equal)

    return pd.DataFrame(
        {
            "nll": -lp[chosen_row],
            "p_chosen": np.exp(lp[chosen_row]),
            "top1": topk(1),
            f"top{k}": topk(k),
        }
    )


def summarize(per_pos: pd.DataFrame, by: pd.DataFrame | None = None, cols: list[str] | None = None) -> pd.DataFrame:
    """Mean metrics, optionally grouped by columns of `by` (aligned with per_pos)."""
    df = per_pos.copy()
    if by is None or not cols:
        out = df.mean().to_frame().T
        out["n"] = len(df)
        return out
    for c in cols:
        df[c] = by[c].to_numpy()
    g = df.groupby(cols)
    out = g.mean()
    out["n"] = g.size()
    return out.reset_index()


def expected_calibration_error(p_all: np.ndarray, is_chosen: np.ndarray, n_bins: int = 15) -> tuple[float, pd.DataFrame]:
    """ECE over *all* legal moves: does a move predicted with probability p get played
    a fraction p of the time?"""
    bins = np.minimum((p_all * n_bins).astype(int), n_bins - 1)
    df = pd.DataFrame({"bin": bins, "p": p_all, "y": is_chosen.astype(float)})
    g = df.groupby("bin").agg(p_mean=("p", "mean"), y_mean=("y", "mean"), n=("y", "size")).reset_index()
    ece = float((g["n"] * (g["p_mean"] - g["y_mean"]).abs()).sum() / g["n"].sum())
    return ece, g
