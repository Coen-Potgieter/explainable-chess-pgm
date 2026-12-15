"""M9: do the models blunder as often as the humans they imitate, and does lookahead help?

On the 7,000 validation positions that have Stockfish scores for every legal move
(depth 10, data/processed/engine), compare per band:

* human blunder rate: share of positions where the played move loses >= T centipawns
  relative to Stockfish's best move;
* model blunder mass: Σ_a P(a | s) · 1[cp_loss(a) >= T], the rate at which a bot sampling
  from the model would blunder;
* expected centipawn loss, human vs model (losses clipped at 1500);
* NLL on this second validation sample (a replication of run_m9's comparison).

Models: v1 (per-band, 34 features), d0, d1, mix from results/m9/fits. Requires
scripts/build_lookahead.py --engine-val and scripts/run_m9.py.

Writes results/m9/blunders.md, blunders.csv and blunders.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import chess
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.depth import Standardiser, _Graph, load_npz, row_probs  # noqa: E402
from ecp.metrics import log_softmax_np  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402
from run_m9 import L2, load_fit  # noqa: E402

OUT = Path("results/m9")
THRESHOLDS = (150, 300)
GAME_LEN = 40  # moves per side, for the "at least one blunder per game" illustration


def main() -> None:
    z = np.load(OUT / "fits" / "standardiser.npz")
    st = Standardiser(z["psi_mean"], z["psi_std"], z["phi_mean"], z["phi_std"])
    d, _ = load_npz(Path("data/processed/m9/val_engine.npz"), st)
    g = _Graph(d, N_BANDS)
    seg = d.seg

    # Move identities in the same order as the feature rows (board.legal_moves order).
    pos = pd.read_parquet("data/processed/positions", columns=["pos_id", "fen"]).set_index("pos_id")
    ucis = [m.uci() for p in d.pos_id for m in chess.Board(pos.at[p, "fen"]).legal_moves]
    assert len(ucis) == len(seg)
    keys = pd.MultiIndex.from_arrays([d.pos_id[seg], ucis])
    ev = pd.read_parquet("data/processed/engine/evals.parquet").set_index(["pos_id", "move"])
    cp_loss = ev["cp_loss"].reindex(keys).to_numpy(float)
    ok_pos = np.ones(len(d.n_moves), bool)
    ok_pos[np.unique(seg[np.isnan(cp_loss)])] = False  # positions with an unscored move are dropped
    cp_loss = np.clip(np.nan_to_num(cp_loss), 0, 1500)

    probs = {k: row_probs(load_fit(OUT / "fits" / f"{k}.npz"), d, N_BANDS, g) for k in ["d0", "d1", "mix"]}

    # v1: per-band conditional logit refitted on the same M9 train subsample.
    tr_ids = set(np.load("data/processed/m9/train.npz")["pos_id"])
    tr, va = load("train"), load("val")
    tr = tr.subset(tr.pos["pos_id"].isin(tr_ids).to_numpy())
    va = va.subset(va.pos["pos_id"].isin(set(d.pos_id)).to_numpy())
    sc = Standardizer.fit(tr.X)
    tr.X, va.X = sc.transform(tr.X), sc.transform(va.X)
    m = fit_clogit(tr.X, tr.seg, tr.chosen_row, tr.pos["band"].to_numpy(), N_BANDS, tr.features, l2=L2)
    lp = log_softmax_np(m.utilities(va.X, va.pos["band"].to_numpy()[va.seg]), va.seg, va.n_pos)
    v1 = pd.Series(np.exp(lp), index=pd.MultiIndex.from_arrays([va.pos["pos_id"].to_numpy()[va.seg],
                                                                va.moves["move"].to_numpy()]))
    probs["v1"] = v1.reindex(keys).to_numpy()

    chosen = np.zeros(len(seg), bool)
    chosen[d.chosen_row] = True
    rows = []
    models = ["v1", "d0", "d1", "mix"]
    for b in range(N_BANDS):
        pm = ok_pos & (d.band == b)
        rm = pm[seg]
        n = pm.sum()
        r = {"band": BAND_EDGES[b], "positions": int(n),
             "human_cpl": cp_loss[chosen & rm].mean()}
        for T in THRESHOLDS:
            r[f"human_{T}"] = (cp_loss[chosen & rm] >= T).mean()
        for k in models:
            p = probs[k]
            r[f"{k}_cpl"] = np.bincount(seg[rm], p[rm] * cp_loss[rm], minlength=len(pm))[pm].mean()
            for T in THRESHOLDS:
                r[f"{k}_{T}"] = np.bincount(seg[rm], p[rm] * (cp_loss[rm] >= T), minlength=len(pm))[pm].mean()
            r[f"{k}_nll"] = -np.log(np.clip(p[d.chosen_row][pm], 1e-12, None)).mean()
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "blunders.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    x = np.arange(N_BANDS)
    ax.plot(x, 100 * df["human_300"], "k-o", label="humans (played move)")
    for k, c in zip(models, ["C7", "C0", "C1", "C2"]):
        ax.plot(x, 100 * df[f"{k}_300"], "--o", color=c, label=f"model {k}")
    ax.set_xticks(x, df["band"])
    ax.set_xlabel("rating band")
    ax.set_ylabel("% of moves losing ≥ 3 pawns")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Blunder rate: humans vs a bot sampling from each model")
    fig.tight_layout()
    fig.savefig(OUT / "blunders.png", dpi=150)

    def md(cols, fmt):
        out = ["| " + " | ".join(cols) + " |", "|" + " --- |" * len(cols)]
        for _, r in df.iterrows():
            out.append("| " + " | ".join(str(int(r[c])) if c in ("band", "positions") else fmt(r[c])
                                         for c in cols) + " |")
        return "\n".join(out)

    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    lines = [
        "# M9: blunders, humans vs models (validation positions with Stockfish scores)\n",
        f"{int(df.positions.sum()):,} positions. Stockfish depth 10. A blunder loses ≥ 300 cp against the best "
        "move. Model rates are the expected rate for a bot that samples from the model.\n",
        "## Blunder rate (≥ 300 cp)\n",
        md(["band", "positions", "human_300"] + [f"{k}_300" for k in models], pct), "",
        "## Mistake rate (≥ 150 cp)\n",
        md(["band", "human_150"] + [f"{k}_150" for k in models], pct), "",
        "## Expected centipawn loss per move (clipped at 1500)\n",
        md(["band", "human_cpl"] + [f"{k}_cpl" for k in models], lambda v: f"{v:.0f}"), "",
        "## NLL on this sample (replication)\n",
        md(["band"] + [f"{k}_nll" for k in models], lambda v: f"{v:.4f}"), "",
        f"Chance of at least one blunder in a {GAME_LEN}-move game, 2200 band: humans "
        f"{100 * (1 - (1 - df.human_300.iloc[-1]) ** GAME_LEN):.0f}%, "
        + ", ".join(f"{k} {100 * (1 - (1 - df[f'{k}_300'].iloc[-1]) ** GAME_LEN):.0f}%" for k in models)
        + " (treating moves as independent, an illustration only).\n",
        "Figure: blunders.png.",
    ]
    (OUT / "blunders.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
