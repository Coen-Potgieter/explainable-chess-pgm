"""Stress test for M5's "credible top driver" share under wider posteriors.

The SVI vs NUTS check found mean-field posterior SDs to be ~0.82x the NUTS SDs (median), and
~0.46x in the worst decile. Here each posterior draw's deviation from the mean is inflated
by a factor k (W' = mean + k (W - mean)), and the share of rating contrasts whose top
driver stays credible (90% interval excludes 0) is recomputed. k = 1/0.82 and k = 1/0.46
bracket the plausible correction.

Appends a section to results/m5/summary.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.explain import PositionView, rating_contrast  # noqa: E402

WEAK, STRONG = 1, 5


def main() -> None:
    W = np.load("results/m3/posterior.npz")["W_draws"]
    mean = W.mean(0, keepdims=True)
    sc = json.load(open("results/m2/standardizer.json"))
    val = load("val")
    val.X = Standardizer(np.array(sc["mean"], dtype=np.float32), np.array(sc["std"], dtype=np.float32)).transform(val.X)
    starts = np.flatnonzero(np.r_[True, val.seg[1:] != val.seg[:-1]])
    ends = np.r_[starts[1:], len(val.seg)]
    phase = val.pos["phase_idx"].to_numpy()
    out = {}
    for k in (1.0, 1 / 0.82, 1 / 0.46):
        Wk = mean + k * (W - mean)
        n = cred = 0
        for i in range(val.n_pos):
            s, e = starts[i], ends[i]
            moves = [chess.Move.from_uci(m) for m in val.moves["move"].iloc[s:e]]
            view = PositionView(chess.Board(val.pos["fen"].iat[i]), moves, val.X[s:e], int(phase[i]))
            con = rating_contrast(view, Wk, WEAK, STRONG, top=1)
            if con is None:
                continue
            n += 1
            cred += con.terms[0].credible
        out[f"{k:.2f}"] = cred / n
        print(k, n, cred / n, flush=True)
    with open("results/m5/summary.md", "a") as fh:
        fh.write("\n## Stress test: credible top drivers under wider posteriors\n\n"
                 "Posterior deviations inflated by k to correct for mean-field SVI's narrow intervals "
                 "(SVI/NUTS SD ratio: median 0.82, worst decile 0.46).\n\n| k | Credible top-driver share |\n| --- | --- |\n")
        for k, v in out.items():
            fh.write(f"| {k} | {v:.3f} |\n")


if __name__ == "__main__":
    main()
