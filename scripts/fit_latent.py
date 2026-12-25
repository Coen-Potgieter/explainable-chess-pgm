"""A free latent as a yardstick for variant B (docs/design.md §3.13). Report only.

Per band b, classes j = 1..K, depth components k (k = 0: no lookahead):

    free      P = Σ_j π_b,j softmax((w_b + d_j)·x)                         d_1 = 0
    temp      P = Σ_j π_b,j softmax(κ_j w_b·x)                             κ_1 = 1
    B+free    P = Σ_j Σ_k π_b,j ρ_b,k softmax((w_b + d_j)·x + β_b Δ_k)
    B+temp    P = Σ_j Σ_k π_b,j ρ_b,k softmax(κ_j w_b·x + β_b Δ_k)

Same data, split, L2 and starting weights as fit_b.py (w from the per-band v3f fit); Δ_k from the
best B model's searches (depths 1-3 with candidates). d_j shared by bands, π and ρ per band.
Validation NLL, top-1 / top-3 (every move scored with the full mixture), paired gains.

Usage: python scripts/fit_latent.py [--K 2 4 8] [--seeds 0 1] [--kinds free temp B B+free B+temp]
Writes results/v3/latent.md/.csv and data/v3/search/nll_latent.npz.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_b  # noqa: E402
from fit_b import BData  # noqa: E402
from compare_search import ROOT  # noqa: E402
from run_m10 import L2, boot_gain, scored  # noqa: E402
from ecp.clogit import fit_clogit, segment_log_softmax  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.pgn_stream import N_BANDS  # noqa: E402
from ecp.v3features import V3F_FEATURES  # noqa: E402

B_MODES = ["d1_rd6c_fv12", "d2_rd6c_fv12", "d3_rd6c_fv12"]
MAXITER = 500
OUT = Path("results/v3")
SEARCH = Path("data/v3/search")


class Spec:
    def __init__(self, kind: str, K: int, F: int):
        self.kind, self.K, self.F = kind, K, F
        self.lookahead = kind.startswith("B")
        self.latent = None if kind == "B" else kind.split("+")[-1]  # "free", "temp" or None
        self.D = len(B_MODES) if self.lookahead else 0
        if self.latent is None:
            self.K = 1
        self.shapes = {"w": (N_BANDS, F), "log_tau": (N_BANDS,), "beta": (N_BANDS,),
                       "logit_rho": (N_BANDS, self.D), "logit_pi": (N_BANDS, self.K - 1),
                       "d": (self.K - 1, F) if self.latent == "free" else (0, F),
                       "log_kappa": (self.K - 1,) if self.latent == "temp" else (0,)}
        self.sizes = {k: int(np.prod(s)) for k, s in self.shapes.items()}

    def unpack(self, theta):
        out, i = {}, 0
        for k, s in self.shapes.items():
            out[k] = theta[i:i + self.sizes[k]].reshape(s)
            i += self.sizes[k]
        return out

    def init(self, w0: np.ndarray, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        parts = {"w": w0, "log_tau": np.zeros(N_BANDS), "beta": np.full(N_BANDS, 0.5),
                 "logit_rho": np.zeros((N_BANDS, self.D)), "logit_pi": np.zeros((N_BANDS, self.K - 1)),
                 "d": rng.normal(0, 0.5, self.shapes["d"]), "log_kappa": rng.normal(0, 0.5, self.shapes["log_kappa"])}
        return np.concatenate([np.asarray(parts[k], np.float64).ravel() for k in self.shapes])

    def bounds(self):
        b = {"w": (None, None), "log_tau": (-4.0, 3.0), "beta": (None, None), "logit_rho": (-8.0, 8.0),
             "logit_pi": (-8.0, 8.0), "d": (None, None), "log_kappa": (-4.0, 2.0)}
        return [b[k] for k in self.shapes for _ in range(self.sizes[k])]


def row_logp(bd: BData, spec: Spec, p) -> jnp.ndarray:
    """(R,) log P(move) under the model, for every legal move."""
    u0 = getattr(bd, "u0", None)  # fixed base utilities (final_eval: the official v3f weights)
    base = jnp.sum(p["w"][bd.row_band] * bd.X, axis=1) if u0 is None else u0
    if spec.latent == "free":
        shifts = [jnp.zeros_like(base)] + [bd.X @ p["d"][j] for j in range(spec.K - 1)]
        cls = [base + s for s in shifts]
    elif spec.latent == "temp":
        cls = [base] + [jnp.exp(p["log_kappa"][j]) * base for j in range(spec.K - 1)]
    else:
        cls = [base]
    deltas = [jnp.zeros_like(base)]
    if spec.lookahead:
        deltas += [p["beta"][bd.row_band] * bd.delta(k, p["log_tau"]) for k in range(spec.D)]
    lpi = jax.nn.log_softmax(jnp.concatenate([jnp.zeros((N_BANDS, 1)), p["logit_pi"]], axis=1), axis=1)[bd.row_band]
    lrho = jax.nn.log_softmax(jnp.concatenate([jnp.zeros((N_BANDS, 1)), p["logit_rho"]], axis=1), axis=1)[bd.row_band]
    comps = [lpi[:, j] + lrho[:, k] + segment_log_softmax(u + dk, bd.seg, bd.N)
             for j, u in enumerate(cls) for k, dk in enumerate(deltas)]
    return jax.scipy.special.logsumexp(jnp.stack(comps, 1), axis=1)


def fit(bd: BData, spec: Spec, w0: np.ndarray, seed: int):
    def objective(theta):
        p = spec.unpack(theta)
        nll = -jnp.mean(row_logp(bd, spec, p)[bd.chosen])
        return nll + 0.5 * L2 * (jnp.sum(p["w"] ** 2) + jnp.sum(p["d"] ** 2))

    vg = jax.jit(jax.value_and_grad(objective))
    res = minimize(lambda t: tuple(np.asarray(x, np.float64) for x in vg(jnp.asarray(t, jnp.float32))),
                   spec.init(w0, seed), jac=True, method="L-BFGS-B", bounds=spec.bounds(),
                   options={"maxiter": MAXITER})
    return spec.unpack(jnp.asarray(res.x, jnp.float32)), int(res.nit)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", nargs="+", type=int, default=[2, 4, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--kinds", nargs="+", default=["B", "free", "temp", "B+free", "B+temp"])
    ap.add_argument("--out", default="latent")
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
    bt, bv = tr.pos.band.to_numpy(), va.pos.band.to_numpy()
    base = fit_clogit(Xtr, tr.seg, tr.chosen_row, bt, N_BANDS, list(V3F_FEATURES), l2=L2)
    btr, bva = BData(tr, Xtr, B_MODES), BData(va, Xva, B_MODES)
    res = {"v3f": per_position_metrics(base.utilities(Xva, bv[va.seg]), va.seg, va.chosen_row)}
    rows = [{"model": "v3f", "kind": "v3f", "K": 1, "seed": None, "nll": res["v3f"].nll.mean(),
             "top1": res["v3f"].top1.mean(), "top3": res["v3f"].top3.mean()}]
    print(rows[-1], flush=True)
    for kind in a.kinds:
        for K in ([1] if kind == "B" else a.K):
            for seed in ([0] if kind == "B" else a.seeds):
                spec = Spec(kind, K, len(V3F_FEATURES))
                t0 = time.time()
                p, nit = fit(btr, spec, base.W, seed)
                lp = np.asarray(row_logp(bva, spec, p), np.float64)
                m = per_position_metrics(lp, va.seg, va.chosen_row)
                name = kind if kind == "B" else f"{kind} K={K} seed={seed}"
                res[name] = m
                row = {"model": name, "kind": kind, "K": K, "seed": seed, "nll": m.nll.mean(), "top1": m.top1.mean(),
                       "top3": m.top3.mean(), "iterations": nit, "seconds": round(time.time() - t0)}
                if spec.latent == "temp":
                    row["kappa"] = " ".join(f"{x:.2f}" for x in np.r_[1.0, np.exp(np.asarray(p["log_kappa"]))])
                rows.append(row)
                print(row, flush=True)
    g = va.pos.game_id.to_numpy()
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rows)
    for i, r in df.iterrows():
        if r.model == "v3f":
            continue
        df.loc[i, ["gain_v3f", "lo", "hi"]] = boot_gain(res["v3f"].nll.to_numpy(), res[r.model].nll.to_numpy(), g, rng)
        if "B" in res and r.kind.startswith("B+"):
            df.loc[i, ["gain_B", "B_lo", "B_hi"]] = boot_gain(res["B"].nll.to_numpy(), res[r.model].nll.to_numpy(), g, rng)
    np.savez(SEARCH / f"nll_{a.out}.npz", game_id=g.astype(str), **{k: v.nll.to_numpy() for k, v in res.items()})
    df.to_csv(OUT / f"{a.out}.csv", index=False)
    md = ["# A free latent as a yardstick for variant B (docs/design.md §3.13)\n",
          "M10 subsample, validation 7,000 positions; `scripts/fit_latent.py`. free: K classes of weights "
          "(w_b + d_j); temp: K scales of the utilities (control); B: no lookahead + depths 1-3 with candidates; "
          "B+free / B+temp: both, class and depth independent. gain_v3f / gain_B: paired NLL gains (positive = "
          "better), 90% intervals resampling games. Ties share top-k credit.\n",
          df.round(4).to_markdown(index=False), ""]
    (OUT / f"{a.out}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
