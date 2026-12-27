"""Top-1 / top-3 accuracy of variant B mixtures (fit_b.py only reports NLL, and does not save w).

Refits v3f and the given mixtures exactly as `fit_b.py` does (same data, starting point, L2,
iterations), then scores every legal move with the full mixture probability
P(a) = Σ_k π_b,k softmax_k(a) and reports NLL, top-1 and top-3 on validation (ties share credit,
as in ecp.metrics).

Usage: python scripts/topk_b.py --suffix _rs --mixture d1_rd6c_fv12 d2_rd6c_fv12 d3_rd6c_fv12 [--mixture ...]
Writes results/v3/search_B_topk.md/.csv.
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
from fit_b import BData, fit  # noqa: E402
from compare_search import ROOT  # noqa: E402
from run_m10 import L2, scored  # noqa: E402
from ecp.clogit import fit_clogit, segment_log_softmax  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.pgn_stream import N_BANDS  # noqa: E402
from ecp.v3features import V3F_FEATURES  # noqa: E402

OUT = Path("results/v3")


def row_logp(bd: BData, params, K: int) -> np.ndarray:
    """(R,) log P(row) under the mixture, for every legal move."""
    w, log_tau, beta, logit_pi = (jnp.asarray(x) for x in params)
    base = jnp.sum(w[bd.row_band] * bd.X, axis=1)
    comps = [segment_log_softmax(base, bd.seg, bd.N)]
    comps += [segment_log_softmax(base + beta[bd.row_band, 0] * bd.delta(k, log_tau), bd.seg, bd.N) for k in range(K)]
    lpi = jax.nn.log_softmax(jnp.concatenate([jnp.zeros((N_BANDS, 1)), logit_pi], axis=1), axis=1)[bd.row_band]
    return np.asarray(jax.scipy.special.logsumexp(lpi + jnp.stack(comps, 1), axis=1), np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_rs")
    ap.add_argument("--mixture", nargs="+", action="append", required=True)
    ap.add_argument("--out", default="", help="name tag for the output files")
    a = ap.parse_args()
    fit_b.SUFFIX = a.suffix
    ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
    data = {}
    for s in ("train", "val"):
        d = load(s, root=ROOT, features=list(V3F_FEATURES))
        data[s] = scored(d.subset(d.pos.pos_id.isin(ids).to_numpy()))
    tr, va = data["train"], data["val"]
    sc = Standardizer.fit(tr.X)
    Xtr, Xva = sc.transform(tr.X), sc.transform(va.X)
    bt, bv = tr.pos.band.to_numpy(), va.pos.band.to_numpy()
    base = fit_clogit(Xtr, tr.seg, tr.chosen_row, bt, N_BANDS, list(V3F_FEATURES), l2=L2)
    rows = []
    m = per_position_metrics(base.utilities(Xva, bv[va.seg]), va.seg, va.chosen_row)
    rows.append({"model": "v3f", "nll": m.nll.mean(), "top1": m.top1.mean(), "top3": m.top3.mean()})
    print(rows[-1], flush=True)
    for modes in a.mixture:
        p, _, nit = fit(BData(tr, Xtr, modes), "mixture", len(modes), base.W)
        m = per_position_metrics(row_logp(BData(va, Xva, modes), p, len(modes)), va.seg, va.chosen_row)
        rows.append({"model": f"B_{'+'.join(modes)} mixture", "nll": m.nll.mean(), "top1": m.top1.mean(),
                     "top3": m.top3.mean(), "iterations": nit})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"search_B_topk{a.out}.csv", index=False)
    md = ["# Variant B mixtures: NLL, top-1 and top-3 (M10 subsample, validation 7,000 positions)\n",
          "`scripts/topk_b.py`: refit as fit_b.py; every legal move scored with the full mixture probability. "
          "Ties share credit.\n", df.round(4).to_markdown(index=False), ""]
    (OUT / f"search_B_topk{a.out}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
