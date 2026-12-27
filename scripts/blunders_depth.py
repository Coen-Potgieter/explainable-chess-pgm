"""Does deeper principled search fix the bots' blunders? Blunder rate by full-width depth (design §3.12).

Same data, rule and recipe as scripts/blunders_final.py (7,000 validation positions of the development
subsample, Stockfish depth-10 scores for every legal move, Lichess's rule: a drop in winning chances
of >= 0.3 from the best move). Models: v3f, and B as a mixture of depth 0 with one full-width depth
(fit_b.py's mixture, the same fits as results/v3/search_fullwidth.md), plus the mixture over all
depths. For each: the rate at which a bot sampling from the model blunders, and the rate for a bot
playing its most likely move.

Usage: python scripts/blunders_depth.py [--modes d1full d2full d3ab d4ab d5ab]
Writes results/v3/blunders_depth.md/.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_b  # noqa: E402
from blunders_final import wc  # noqa: E402
from compare_search import ROOT  # noqa: E402
from fit_b import BData, fit  # noqa: E402
from ecp.clogit import segment_log_softmax  # noqa: E402
from run_m10 import L2, scored  # noqa: E402
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.metrics import log_softmax_np  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402
from ecp.v3features import V3F_FEATURES  # noqa: E402

OUT = Path("results/v3")


def row_logp(bd: BData, K: int, params) -> np.ndarray:
    """Log-probability of every legal move under fit_b's mixture (fit_b.make_logp, all rows)."""
    w, log_tau, beta, logit_pi = (jnp.asarray(x) for x in params)
    base = jnp.sum(w[bd.row_band] * bd.X, axis=1)
    comps = [segment_log_softmax(base, bd.seg, bd.N)]
    comps += [segment_log_softmax(base + beta[bd.row_band, 0] * bd.delta(k, log_tau), bd.seg, bd.N) for k in range(K)]
    lpi = jax.nn.log_softmax(jnp.concatenate([jnp.zeros((N_BANDS, 1)), logit_pi], axis=1), axis=1)[bd.row_band]
    return np.asarray(jax.scipy.special.logsumexp(lpi + jnp.stack(comps, 1), axis=1), np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["d1full", "d2full", "d3ab", "d4ab", "d5ab"])
    a = ap.parse_args()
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
    probs = {"v3f": np.exp(log_softmax_np(base.utilities(Xva, va.pos.band.to_numpy()[va.seg]).astype(np.float64),
                                          va.seg, va.n_pos))}
    specs = [(f"depth {m[1]}", [m]) for m in a.modes] + [("all depths", list(a.modes))]
    for name, modes in specs:
        btr, bva = BData(tr, Xtr, modes), BData(va, Xva, modes)
        p, _, nit = fit(btr, "mixture", len(modes), base.W)
        lp = row_logp(bva, len(modes), p)
        probs[name] = np.exp(lp)
        print(f"{name}: NLL {-lp[va.chosen_row].mean():.4f} ({nit} it)", flush=True)

    ev = pd.read_parquet("data/processed/engine/evals.parquet").set_index(["pos_id", "move"])
    cp = ev["cp"].reindex(pd.MultiIndex.from_frame(va.moves)).to_numpy(float)
    assert not np.isnan(cp).any(), "missing engine scores"
    seg = va.seg
    best = np.full(va.n_pos, -np.inf)
    np.maximum.at(best, seg, wc(cp))
    blunder = (best[seg] - wc(cp)) >= 0.3
    band = va.pos.band.to_numpy()
    rows = []
    for name, pr in probs.items():
        mass = np.zeros(va.n_pos)
        np.add.at(mass, seg, pr * blunder)
        top = np.full(va.n_pos, -1.0)
        np.maximum.at(top, seg, pr)
        is_top = pr >= top[seg] - 1e-12
        first = np.zeros(len(pr), bool)  # first row reaching the maximum, one per position
        idx = np.flatnonzero(is_top)
        _, keep = np.unique(seg[idx], return_index=True)
        first[idx[keep]] = True
        topb = np.zeros(va.n_pos)
        np.add.at(topb, seg, (first & blunder).astype(float))
        for b in range(N_BANDS):
            m = band == b
            rows.append({"model": name, "band": BAND_EDGES[b], "sampling": 100 * mass[m].mean(), "top move": 100 * topb[m].mean()})
        rows.append({"model": name, "band": "all", "sampling": 100 * mass.mean(), "top move": 100 * topb.mean()})
    human = blunder[va.chosen_row]
    for b in range(N_BANDS):
        rows.append({"model": "humans", "band": BAND_EDGES[b], "sampling": 100 * human[band == b].mean(), "top move": np.nan})
    rows.append({"model": "humans", "band": "all", "sampling": 100 * human.mean(), "top move": np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "blunders_depth.csv", index=False)
    order = ["humans", "v3f"] + [s[0] for s in specs]
    samp = df.pivot(index="model", columns="band", values="sampling").reindex(order)
    topm = df.pivot(index="model", columns="band", values="top move").reindex(order[1:])
    md = ["# Blunder rate by full-width depth (validation, 7,000 positions)\n",
          "`scripts/blunders_depth.py`. Lichess's rule on Stockfish depth-10 scores (a drop in winning chances of "
          "≥ 0.3 from the best move). Models refitted as `fit_b.py --suffix _rs --mixture-only` (each depth mixed with "
          "depth 0; the all-depths mixture). Percent of moves.\n",
          "## A bot sampling from the model (humans: rate in the games)\n", samp.round(1).to_markdown(), "",
          "## A bot playing the model's most likely move\n", topm.round(1).to_markdown(), ""]
    (OUT / "blunders_depth.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
