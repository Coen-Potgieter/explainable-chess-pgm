"""Controls for variant B's mixture (docs/plan-next.md, decisions of 2026-12-25, step 1).

Same data and recipe as scripts/fit_b.py (M10 subsample, per-band weights, L2 1e-4, w from v3f).
Per band b, with u = w_b·x the v3f utility:

    mixscale K   P = π_0 softmax(u) + Σ_k π_k softmax(κ_b,k u)      shape only, no lookahead
    SF/A mix     P = π_0 softmax(u) + π_1 softmax(u + λ_b·f)          f = (pawns lost, blunder flag)
    B mixtures   as fit_b.py (refitted here so every comparison is paired on the same positions)

mixscale 2 is the yardstick for the 2-component B mixtures, mixscale 3 for B d1+d2 (3 components).
Writes results/v3/search_controls.md/.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_search import ROOT, a_features  # noqa: E402
from fit_b import BData, MAXITER, fit as fit_b_model, make_logp  # noqa: E402
from run_m10 import L2, boot_gain, calc_features, scored  # noqa: E402
from ecp.clogit import fit_clogit, segment_log_softmax  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402
from ecp.v3features import V3F_FEATURES  # noqa: E402

OUT = Path("results/v3")


class D:
    def __init__(self, d, X, F=None):
        self.N = d.n_pos
        self.X = jnp.asarray(X)
        self.seg = jnp.asarray(d.seg)
        self.row_band = jnp.asarray(d.pos.band.to_numpy()[d.seg])
        self.pos_band = jnp.asarray(d.pos.band.to_numpy())
        self.chosen = jnp.asarray(d.chosen_row)
        self.F = None if F is None else jnp.asarray(F)


def make_logp_ctrl(dd: D, kind: str, K: int):
    def logp(params):
        w, extra, logit_pi = params
        u = jnp.sum(w[dd.row_band] * dd.X, axis=1)
        comps = [segment_log_softmax(u, dd.seg, dd.N)[dd.chosen]]
        if kind == "mixscale":
            kappa = jnp.exp(extra)[dd.row_band]  # (R, K)
            comps += [segment_log_softmax(kappa[:, k] * u, dd.seg, dd.N)[dd.chosen] for k in range(K)]
        else:  # feature mixture
            comps += [segment_log_softmax(u + jnp.sum(extra[dd.row_band] * dd.F, axis=1), dd.seg, dd.N)[dd.chosen]]
        lpi = jax.nn.log_softmax(jnp.concatenate([jnp.zeros((N_BANDS, 1)), logit_pi], axis=1), axis=1)[dd.pos_band]
        return jax.scipy.special.logsumexp(lpi + jnp.stack(comps, 1), axis=1)
    return logp


def fit_ctrl(dd: D, kind: str, K: int, w0: np.ndarray):
    F = w0.shape[1]
    E = K if kind == "mixscale" else dd.F.shape[1]
    nk = K if kind == "mixscale" else 1
    shapes = [(N_BANDS, F), (N_BANDS, E), (N_BANDS, nk)]
    sizes = [int(np.prod(s)) for s in shapes]
    logp = make_logp_ctrl(dd, kind, K)

    def unpack(theta):
        out, i = [], 0
        for s, n in zip(shapes, sizes):
            out.append(theta[i:i + n].reshape(s))
            i += n
        return out

    def objective(theta):
        p = unpack(theta)
        return -jnp.mean(logp(p)) + 0.5 * L2 * jnp.sum(p[0] ** 2)

    vg = jax.jit(jax.value_and_grad(objective))
    if kind == "mixscale":  # flattened copies, κ ≈ 0.3, 0.1, ...
        e0 = np.tile(np.log(0.3) - np.log(3.0) * np.arange(K), (N_BANDS, 1)).ravel()
        eb = [(-5.0, 1.0)] * sizes[1]
    else:  # penalise loss and blunders a little to start
        e0 = np.full(sizes[1], -0.5)
        eb = [(None, None)] * sizes[1]
    theta0 = np.concatenate([w0.ravel(), e0, np.zeros(sizes[2])])
    bounds = [(None, None)] * sizes[0] + eb + [(-8.0, 8.0)] * sizes[2]
    res = minimize(lambda t: tuple(np.asarray(x, np.float64) for x in vg(jnp.asarray(t, jnp.float32))),
                   theta0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": MAXITER})
    return [np.asarray(p) for p in unpack(res.x)], logp, int(res.nit)


def main() -> None:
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
    res = {"v3f": per_position_metrics(base.utilities(Xva, bv[va.seg]), va.seg, va.chosen_row).nll.to_numpy()}
    print(f"v3f: {res['v3f'].mean():.4f}", flush=True)
    params = []

    def record(name, p, kind, nll, nit):
        res[name] = nll
        for b in range(N_BANDS):
            pi = np.exp(np.r_[0.0, p[2][b]]) / np.exp(np.r_[0.0, p[2][b]]).sum()
            row = {"model": name, "band": BAND_EDGES[b], "iterations": nit, "pi_0": pi[0]}
            for k in range(1, len(pi)):
                row[f"pi_{k}"] = pi[k]
            if kind == "mixscale":
                for k, v in enumerate(np.exp(p[1][b])):
                    row[f"kappa_{k + 1}"] = v
            else:
                row["lambda_loss"], row["lambda_blunder"] = p[1][b]
            params.append(row)
        print(f"{name}: {nll.mean():.4f} ({nit} it)", flush=True)

    for K in (1, 2):
        p, _, nit = fit_ctrl(D(tr, Xtr), "mixscale", K, base.W)
        nll = -np.asarray(make_logp_ctrl(D(va, Xva), "mixscale", K)([jnp.asarray(x) for x in p]))
        record(f"mixscale {K + 1} components", p, "mixscale", nll, nit)

    feats = {f"SF_d{k} mixture": (lambda d, k=k: calc_features(d, k)) for k in (1, 2, 4, 6, 10)}
    feats |= {f"A_d{k} mixture": (lambda d, k=k: a_features(d, k)) for k in (1, 2, 3)}
    for name, fn in feats.items():
        Ftr, Fva = fn(tr), fn(va)
        fs = Standardizer.fit(Ftr)
        p, _, nit = fit_ctrl(D(tr, Xtr, fs.transform(Ftr)), "features", 1, base.W)
        nll = -np.asarray(make_logp_ctrl(D(va, Xva, fs.transform(Fva)), "features", 1)([jnp.asarray(x) for x in p]))
        record(name, p, "features", nll, nit)

    for name, modes in [("B_d1full mixture", ["d1full"]), ("B_d2cand mixture", ["d2cand"]),
                        ("B_d1+d2 cand mixture", ["d1cand", "d2cand"])]:
        p, _, nit = fit_b_model(BData(tr, Xtr, modes), "mixture", len(modes), base.W)
        res[name] = -np.asarray(make_logp(BData(va, Xva, modes), "mixture", len(modes))([jnp.asarray(x) for x in p]))
        print(f"{name}: {res[name].mean():.4f} ({nit} it)", flush=True)

    rng = np.random.default_rng(0)
    g = va.pos.game_id.to_numpy()
    rows = []
    for name, nll in res.items():
        row = {"model": name, "nll": nll.mean()}
        if name != "v3f":
            row["gain_vs_v3f"], row["lo"], row["hi"] = boot_gain(res["v3f"], nll, g, rng)
        rows.append(row)
    df = pd.DataFrame(rows)
    pairs = [("B_d1full mixture", "mixscale 2 components"), ("B_d2cand mixture", "mixscale 2 components"),
             ("B_d1+d2 cand mixture", "mixscale 3 components"),
             ("SF_d1 mixture", "mixscale 2 components"), ("SF_d2 mixture", "mixscale 2 components"),
             ("SF_d10 mixture", "mixscale 2 components"), ("A_d3 mixture", "mixscale 2 components"),
             ("B_d1full mixture", "A_d1 mixture"), ("B_d2cand mixture", "A_d2 mixture"),
             ("B_d1full mixture", "A_d3 mixture"), ("B_d1+d2 cand mixture", "A_d3 mixture"),
             ("SF_d10 mixture", "SF_d2 mixture"),
             ("SF_d2 mixture", "B_d2cand mixture"), ("SF_d2 mixture", "B_d1+d2 cand mixture")]
    prow = []
    for a, b in pairs:
        gain, lo, hi = boot_gain(res[b], res[a], g, rng)
        prow.append({"model": a, "vs": b, "gain": gain, "lo": lo, "hi": hi})
    pdf, pf = pd.DataFrame(prow), pd.DataFrame(params)
    df.to_csv(OUT / "search_controls.csv", index=False)
    lines = ["# Controls for the B mixture: shape-only mixture and Stockfish as a mixture\n",
             f"M10 subsample: train {tr.n_pos:,}, validation {va.n_pos:,}. Recipe as search_B.md (per-band weights, "
             "L2 1e-4, w from v3f). mixscale = v3f mixed with flattened copies of itself (no lookahead). "
             "SF/A mixture = v3f mixed with v3f + λ·(pawns lost, blunder flag). Gains are NLL improvements, "
             "90% intervals resampling games.\n",
             df.round(4).to_markdown(index=False), "",
             "## Paired comparisons (gain of the first model over the second)\n",
             pdf.round(4).to_markdown(index=False), "",
             "## Fitted parameters by band\n", pf.round(3).to_markdown(index=False), ""]
    (OUT / "search_controls.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    import os
    os._exit(0)
