"""Where does the bot's excess blunder rate come from? (diagnostic for results/v3/blunders_final.md)

Candidate final model (B + careless, refit as fit_latent.py) on the 7,000 Stockfish-scored
validation positions, per band:

1. Blunder rate of the played move (human) vs bots that sample from the model, play its top move,
   or sample only among its top 3 (renormalised).
2. The sampling bot's blunder mass split by the blunder move's model probability (< 1%, 1-5%,
   5-20%, >= 20%): a diffuse tail of small probabilities, or a few moves the model rates highly?
3. Calibration by move quality: over all blunder moves, the model's mean probability vs the share
   of them humans played; over non-blunder moves likewise.
4. Expected loss of winning chances (win-% points), human vs sampling bot vs top-move bot.

Blunder: Lichess's rule as in blunders_final.py.

Usage: python scripts/diag_blunders.py
Writes results/v3/blunders_diag.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_b  # noqa: E402
import fit_latent as fl  # noqa: E402
from blunders_final import wc  # noqa: E402
from fit_b import BData  # noqa: E402
from compare_search import ROOT  # noqa: E402
from run_m10 import L2, scored  # noqa: E402
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402
from ecp.v3features import V3F_FEATURES  # noqa: E402

OUT = Path("results/v3")
BINS = [0, 0.01, 0.05, 0.2, 1.01]


def seg_sum(x, seg, n):
    out = np.zeros(n)
    np.add.at(out, seg, x)
    return out


def main() -> None:
    fit_b.SUFFIX = "_rs"
    ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
    data = {}
    for s in ("train", "val"):
        d = load(s, root=ROOT, features=list(V3F_FEATURES))
        data[s] = scored(d.subset(d.pos.pos_id.isin(ids).to_numpy()))
    tr, va = data["train"], data["val"]
    sc = Standardizer.fit(tr.X)
    Xtr, Xva = sc.transform(tr.X), sc.transform(va.X)
    base = fit_clogit(Xtr, tr.seg, tr.chosen_row, tr.pos.band.to_numpy(), N_BANDS, list(V3F_FEATURES), l2=L2)
    spec = fl.Spec("B+temp", 2, len(V3F_FEATURES))
    p, _ = fl.fit(BData(tr, Xtr, fl.B_MODES), spec, base.W, 0)
    P = np.exp(np.asarray(fl.row_logp(BData(va, Xva, fl.B_MODES), spec, p), np.float64))

    ev = pd.read_parquet("data/processed/engine/evals.parquet").set_index(["pos_id", "move"])
    cp = ev["cp"].reindex(pd.MultiIndex.from_frame(va.moves)).to_numpy(float)
    seg, n = va.seg, va.n_pos
    w = wc(cp)
    best = np.full(n, -np.inf)
    np.maximum.at(best, seg, w)
    drop = best[seg] - w  # winning-chance drop, 0..2
    blunder = drop >= 0.3
    chosen = np.zeros(len(seg), bool)
    chosen[va.chosen_row] = True

    # rank of each row within its position by model probability (0 = top; ties by row order)
    order = np.lexsort((-P, seg))
    rank = np.empty(len(seg), int)
    starts = np.r_[0, np.cumsum(np.bincount(seg, minlength=n))[:-1]]
    rank[order] = np.arange(len(seg)) - starts[seg[order]]
    top1 = rank == 0
    top3 = rank < 3
    P3 = np.where(top3, P, 0.0)
    P3 = P3 / seg_sum(P3, seg, n)[seg]

    band = va.pos.band.to_numpy()
    n_legal = np.bincount(seg, minlength=n)
    n_blund = seg_sum(blunder.astype(float), seg, n)
    rows, tail, cal = [], [], []
    for b in list(range(N_BANDS)) + [None]:
        m = np.ones(n, bool) if b is None else band == b
        mr = m[seg]
        lab = "all" if b is None else BAND_EDGES[b]
        rows.append({"band": lab,
                     "human": blunder[chosen & mr].mean(),
                     "bot: sample": seg_sum(P * blunder, seg, n)[m].mean(),
                     "bot: top 3": seg_sum(P3 * blunder, seg, n)[m].mean(),
                     "bot: top move": seg_sum(top1 * blunder, seg, n)[m].mean(),
                     "human win% lost": 50 * drop[chosen & mr].mean(),
                     "sample win% lost": 50 * seg_sum(P * drop, seg, n)[m].mean(),
                     "top-move win% lost": 50 * seg_sum(top1 * drop, seg, n)[m].mean(),
                     "legal moves": n_legal[m].mean(), "blunder moves": n_blund[m].mean()})
        t = {"band": lab}
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            sel = blunder & (P >= lo) & (P < hi) & mr
            t[f"p in [{lo:.0%}, {min(hi, 1):.0%})"] = P[sel].sum() / m.sum()
            t[f"n [{lo:.0%}, {min(hi, 1):.0%})"] = sel.sum() / m.sum()
        tail.append(t)
        for name, sel in (("blunder moves", blunder & mr), ("other moves", ~blunder & mr)):
            cal.append({"band": lab, "moves": name, "mean model p": P[sel].mean(),
                        "share played by humans": chosen[sel].mean()})
    pct = lambda df, cols: df.assign(**{c: (100 * df[c]).round(1) for c in cols})  # noqa: E731
    r = pd.DataFrame(rows)
    r = pct(r, ["human", "bot: sample", "bot: top 3", "bot: top move"])
    for c in ("human win% lost", "sample win% lost", "top-move win% lost", "legal moves", "blunder moves"):
        r[c] = r[c].round(1)
    t = pd.DataFrame(tail)
    tcols = [c for c in t.columns if c.startswith("p in")]
    t = pct(t, tcols)
    for c in t.columns:
        if c.startswith("n ["):
            t[c] = t[c].round(1)
    c = pd.DataFrame(cal)
    c = pct(c, ["mean model p", "share played by humans"])
    md = ["# Where the bot's excess blunders come from (diagnostic)\n",
          "`scripts/diag_blunders.py`, candidate final model (B + careless), 7,000 Stockfish-scored validation "
          "positions. Blunder: Lichess's rule (winning-chance drop ≥ 0.3 from the best move, depth 10).\n",
          "## Blunder rate by how the bot chooses (percent) and win-% lost per move\n", r.to_markdown(index=False), "",
          "## The sampling bot's blunder mass by the blunder move's model probability\n",
          "`p in [a, b)`: blunder rate (percent) contributed by blunder moves whose model probability is in [a, b); "
          "`n [a, b)`: how many such moves per position.\n", t.to_markdown(index=False), "",
          "## Calibration by move quality (percent)\n",
          "Mean model probability of a move vs the share of such moves humans played. Calibrated: equal.\n",
          c.to_markdown(index=False), ""]
    (OUT / "blunders_diag.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
