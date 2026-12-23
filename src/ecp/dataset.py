"""Load processed features into flat arrays for the conditional logit.

Layout ("ragged"): one row per legal move. `seg[i]` is the position index of move row i,
and rows of one position are contiguous. Each position has exactly one chosen move.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ecp.features import FEATURES

PHASES = ["opening", "middlegame", "endgame"]
PROCESSED = Path("data/processed")


@dataclass
class ChoiceData:
    X: np.ndarray  # (n_moves, F) float32
    seg: np.ndarray  # (n_moves,) int32: position index
    chosen_row: np.ndarray  # (n_pos,) int64: row index of the chosen move
    pos: pd.DataFrame  # one row per position, aligned with position index
    moves: pd.DataFrame  # move identifiers (pos_id, move), aligned with rows
    features: list[str]

    @property
    def n_pos(self) -> int:
        return len(self.pos)

    def subset(self, mask: np.ndarray) -> "ChoiceData":
        """Keep the positions where `mask` (n_pos,) is True."""
        keep_pos = np.flatnonzero(mask)
        row_mask = mask[self.seg]
        new_index = -np.ones(self.n_pos, dtype=np.int64)
        new_index[keep_pos] = np.arange(len(keep_pos))
        seg = new_index[self.seg[row_mask]].astype(np.int32)
        rows = np.flatnonzero(row_mask)
        old_to_new_row = -np.ones(len(self.seg), dtype=np.int64)
        old_to_new_row[rows] = np.arange(len(rows))
        return ChoiceData(
            X=self.X[row_mask],
            seg=seg,
            chosen_row=old_to_new_row[self.chosen_row[keep_pos]],
            pos=self.pos.iloc[keep_pos].reset_index(drop=True),
            moves=self.moves[row_mask].reset_index(drop=True),
            features=self.features,
        )

    def select_features(self, names: list[str]) -> "ChoiceData":
        idx = [self.features.index(n) for n in names]
        return ChoiceData(self.X[:, idx], self.seg, self.chosen_row, self.pos, self.moves, list(names))


def load(split: str | None = None, root: Path = PROCESSED, features: list[str] | None = None) -> ChoiceData:
    """`features`: move-table columns to use (default: the v2 FEATURES)."""
    features = list(FEATURES) if features is None else list(features)
    pos = pd.read_parquet(root / "positions")
    if split is not None:
        pos = pos[pos["split"] == split]
    pos = pos.sort_values("pos_id").reset_index(drop=True)
    keep = set(pos["pos_id"])
    mv = pd.read_parquet(root / "moves", columns=["pos_id", "move", "chosen"] + features,
                         filters=[("pos_id", "in", list(keep))] if split else None)
    mv = mv.sort_values(["pos_id", "move"], kind="stable").reset_index(drop=True)

    pos_index = pd.Series(np.arange(len(pos)), index=pos["pos_id"])
    seg = pos_index.loc[mv["pos_id"]].to_numpy().astype(np.int32)
    chosen = mv["chosen"].to_numpy()
    chosen_row = np.flatnonzero(chosen)
    assert len(chosen_row) == len(pos) and (seg[chosen_row] == np.arange(len(pos))).all(), \
        "each position needs exactly one chosen move"
    pos["phase_idx"] = pos["phase"].map({p: i for i, p in enumerate(PHASES)}).astype(int)
    return ChoiceData(
        X=mv[features].to_numpy(dtype=np.float32),
        seg=seg,
        chosen_row=chosen_row,
        pos=pos,
        moves=mv[["pos_id", "move"]],
        features=features,
    )


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Standardizer":
        std = X.std(axis=0)
        std[std == 0] = 1.0
        return cls(X.mean(axis=0), std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std).astype(np.float32)
