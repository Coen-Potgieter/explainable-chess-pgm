"""Fit variant B (principles looked ahead, docs/design.md §3.7) on the M10 subsample, in the
same recipe as A and C (scripts/compare_search.py): per-band weights, L2 1e-4, base = v3f.

For each root move a, Δ_k(a) = softmin_τ_b(leaves_k(a)) − v0(a): how much the position looks
better or worse once replies (and, at depth 2, our follow-ups) are played out, by the frozen
depth-0 evaluator (scripts/b_search.py). Models, per band b:

    additive  U = w_b·x + Σ_k β_b,k Δ_k                     one softmax
    mixture   P = π_b,0 softmax(w_b·x) + Σ_k π_b,k softmax(w_b·x + β_b Δ_k)

w_b starts from the v3f per-band fit; τ_b, β_b and π_b are fitted with it (L-BFGS, jax).
Also: the additive check on A (v3f + A's loss features at depths 1, 2 and 3 together).

Usage: python scripts/fit_b.py --modes d1full d1cand d2cand [--combine d1full d2cand ...]
Writes results/v3/search_B.md/.csv/.json, and validation NLL per position to data/v3/search/nll{tag}.npz.
"""

from __future__ import annotations

import argparse
import json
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
from run_m10 import L2, boot_gain, scored  # noqa: E402
from ecp.clogit import fit_clogit, segment_log_softmax  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402
from ecp.v3features import V3F_FEATURES  # noqa: E402

jax.config.update("jax_enable_x64", False)
SEARCH = Path("data/v3/search")
OUT = Path("results/v3")
MAXITER = 300
SUFFIX = ""  # --suffix _rs: fit the Rust port's search output (B_{mode}_rs.npz), write search_B_rs.*


def load_b(d, mode: str):
    """Align a B search file to the rows of `d`: v0 (R,), leaf values (L,), leaf -> row (L,)."""
    z = np.load(SEARCH / f"B_{mode}{SUFFIX}.npz", allow_pickle=False)
    key = pd.MultiIndex.from_arrays([z["pos_id"], z["move"]])
    idx = pd.Series(np.arange(len(key)), index=key).reindex(pd.MultiIndex.from_frame(d.moves)).to_numpy()
    assert not np.isnan(idx).any(), f"B_{mode} is missing moves"
    idx = idx.astype(np.int64)
    start = np.r_[0, np.cumsum(z["n"])[:-1]]
    n = z["n"][idx]
    # leaf indices of each aligned row, in row order (vectorised: one arange per row is too slow at 13M rows)
    leaf_src = np.repeat(start[idx] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
    return z["v0"][idx].astype(np.float32), z["vals"][leaf_src].astype(np.float32), np.repeat(np.arange(len(idx)), n), n


class BData:
    def __init__(self, d, Xs, modes):
        self.N, self.R = d.n_pos, len(d.seg)
        self.X = jnp.asarray(Xs)
        self.seg = jnp.asarray(d.seg)
        self.row_band = jnp.asarray(d.pos.band.to_numpy()[d.seg])
        self.pos_band = jnp.asarray(d.pos.band.to_numpy())
        self.chosen = jnp.asarray(d.chosen_row)
        self.k = []
        for mode in modes:
            v0, vals, leaf_row, n = load_b(d, mode)
            self.k.append(dict(v0=jnp.asarray(v0), vals=jnp.asarray(vals), leaf_row=jnp.asarray(leaf_row),
                               has=jnp.asarray(n > 0), log_n=jnp.asarray(np.log(np.maximum(n, 1)).astype(np.float32))))

    def delta(self, k, log_tau):
        """(R,) softmin_τ over each row's leaves minus v0 (0 when the game ended)."""
        g = self.k[k]
        tau = jnp.exp(log_tau)[self.row_band]
        y = -g["vals"] / tau[g["leaf_row"]]
        mx = jax.lax.stop_gradient(jax.ops.segment_max(y, g["leaf_row"], num_segments=self.R))
        mx = jnp.where(g["has"], mx, 0.0)
        s = jax.ops.segment_sum(jnp.exp(y - mx[g["leaf_row"]]), g["leaf_row"], num_segments=self.R)
        soft = -tau * (jnp.log(jnp.where(g["has"], s, 1.0)) + mx - g["log_n"])
        return jnp.where(g["has"], soft - g["v0"], 0.0)


def make_logp(bd: BData, kind: str, K: int):
    def logp(params):
        w, log_tau, beta, logit_pi = params
        base = jnp.sum(w[bd.row_band] * bd.X, axis=1)
        deltas = [bd.delta(k, log_tau) for k in range(K)]
        if kind == "additive":
            u = base + sum(beta[bd.row_band, k] * deltas[k] for k in range(K))
            return segment_log_softmax(u, bd.seg, bd.N)[bd.chosen]
        comps = [segment_log_softmax(base, bd.seg, bd.N)[bd.chosen]]
        comps += [segment_log_softmax(base + beta[bd.row_band, 0] * dk, bd.seg, bd.N)[bd.chosen] for dk in deltas]
        lpi = jax.nn.log_softmax(jnp.concatenate([jnp.zeros((N_BANDS, 1)), logit_pi], axis=1), axis=1)[bd.pos_band]
        return jax.scipy.special.logsumexp(lpi + jnp.stack(comps, 1), axis=1)
    return logp


def fit(bd: BData, kind: str, K: int, w0: np.ndarray):
    F = w0.shape[1]
    shapes = [(N_BANDS, F), (N_BANDS,), (N_BANDS, K), (N_BANDS, K)]
    sizes = [int(np.prod(s)) for s in shapes]
    logp = make_logp(bd, kind, K)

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
    theta0 = np.concatenate([w0.ravel(), np.zeros(N_BANDS), np.ones(N_BANDS * K) * 0.5, np.zeros(N_BANDS * K)])
    bounds = ([(None, None)] * sizes[0] + [(-4.0, 3.0)] * sizes[1] + [(None, None)] * sizes[2]
              + [(-8.0, 8.0)] * sizes[3])
    res = minimize(lambda t: tuple(np.asarray(x, np.float64) for x in vg(jnp.asarray(t, jnp.float32))),
                   theta0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": MAXITER})
    return [np.asarray(p) for p in unpack(res.x)], logp, int(res.nit)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["d1full", "d1cand", "d2cand"])
    ap.add_argument("--suffix", default="")
    ap.add_argument("--mixture-only", action="store_true", help="skip the additive fits (dropped 2026-12-25)")
    ap.add_argument("--out", default="", help="name tag for the output files (default: the suffix)")
    ap.add_argument("--combine", nargs="+", action="append", default=[],
                    help="also fit one mixture over these modes (repeatable), e.g. the depth ladder")
    a = ap.parse_args()
    global SUFFIX
    SUFFIX = a.suffix
    tag = a.out or SUFFIX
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
    res = {"v3f": per_position_metrics(base.utilities(Xva, bv[va.seg]), va.seg, va.chosen_row)}
    print(f"v3f: {res['v3f'].nll.mean():.4f}", flush=True)

    # Additive check on A: loss features at depths 1-3 in one logit.
    A = [np.hstack([a_features(dd, k) for k in (1, 2, 3)]) for dd in (tr, va)]
    sa = Standardizer.fit(np.hstack([tr.X, A[0]]))
    ma = fit_clogit(sa.transform(np.hstack([tr.X, A[0]])), tr.seg, tr.chosen_row, bt, N_BANDS,
                    list(range(len(V3F_FEATURES) + 6)), l2=L2)
    res["A_d1+d2+d3 additive"] = per_position_metrics(ma.utilities(sa.transform(np.hstack([va.X, A[1]])), bv[va.seg]),
                                                      va.seg, va.chosen_row)
    a_w = [{"band": BAND_EDGES[b], **{f"per_pawn_d{k}": ma.W[b, len(V3F_FEATURES) + 2 * i] / sa.std[len(V3F_FEATURES) + 2 * i]
                                     for i, k in enumerate((1, 2, 3))}} for b in range(N_BANDS)]
    print(f"A additive: {res['A_d1+d2+d3 additive'].nll.mean():.4f}", flush=True)

    specs = []
    for mode in a.modes:
        specs += [(f"B_{mode} additive", [mode], "additive"), (f"B_{mode} mixture", [mode], "mixture")]
    for w in ("cand", "full"):
        if f"d1{w}" in a.modes and f"d2{w}" in a.modes:
            specs += [(f"B_d1+d2 {w} additive", [f"d1{w}", f"d2{w}"], "additive"),
                      (f"B_d1+d2 {w} mixture", [f"d1{w}", f"d2{w}"], "mixture")]
    for modes in a.combine:
        specs.append((f"B_{'+'.join(modes)} mixture", modes, "mixture"))
    if a.mixture_only:
        specs = [s for s in specs if s[2] == "mixture"]
    params = []
    for name, modes, kind in specs:
        btr, bva = BData(tr, Xtr, modes), BData(va, Xva, modes)
        p, logp_tr, nit = fit(btr, kind, len(modes), base.W)
        logp_va = make_logp(bva, kind, len(modes))
        lp_rows = np.asarray(logp_va([jnp.asarray(x) for x in p]))
        # top-1 needs move probabilities; for the comparison table NLL is the target, top-1 from the
        # additive utility or the dominant mixture component.
        m = pd.DataFrame({"nll": -lp_rows})
        res[name] = m
        for b in range(N_BANDS):
            row = {"model": name, "band": BAND_EDGES[b], "tau": float(np.exp(p[1][b])), "iterations": nit}
            for k in range(len(modes) if kind == "additive" else 1):  # the mixture shares beta_1
                row[f"beta_{k + 1}"] = float(p[2][b, k])
            if kind == "mixture":
                pi = np.exp(np.r_[0.0, p[3][b]]) / np.exp(np.r_[0.0, p[3][b]]).sum()
                for k, v in enumerate(pi):
                    row[f"pi_{k}"] = float(v)
            params.append(row)
        print(f"{name}: {m.nll.mean():.4f} ({nit} it)", flush=True)

    sa_csv = OUT / "search_A.csv"
    ref = pd.read_csv(sa_csv) if sa_csv.exists() else pd.DataFrame()
    rng = np.random.default_rng(0)
    g = va.pos.game_id.to_numpy()
    phase = va.pos.phase.to_numpy()
    rows = []
    for name, r in res.items():
        row = {"model": name, "nll": r.nll.mean()}
        for ph in ("opening", "middlegame", "endgame"):
            row[f"nll_{ph}"] = r.nll[phase == ph].mean()
        if name != "v3f":
            row["gain_vs_v3f"], row["lo"], row["hi"] = boot_gain(res["v3f"].nll.to_numpy(), r.nll.to_numpy(), g, rng)
        rows.append(row)
    df, pf = pd.DataFrame(rows), pd.DataFrame(params)
    np.savez(SEARCH / f"nll{tag}.npz", game_id=g.astype(str), **{k: v.nll.to_numpy() for k, v in res.items()})  # paired checks
    df.to_csv(OUT / f"search_B{tag}.csv", index=False)
    pf.to_csv(OUT / f"search_B_params{tag}.csv", index=False)
    (OUT / f"search_B{tag}.json").write_text(json.dumps({"modes": a.modes, "l2": L2, "maxiter": MAXITER,
                                                   "evaluator": "data/v3/fits/r2f_v3f_six.npz"}, indent=1))
    lines = ["# Variant B (principles looked ahead) vs A and Stockfish, on top of v3f\n",
             f"M10 subsample: train {tr.n_pos:,}, validation {va.n_pos:,}. Per-band weights, L2 1e-4. B uses the frozen "
             "v3f depth-0 evaluator (new-data HIER fit) without swing/threat/mate_threat at the leaves; τ_b, β_b and π_b "
             "fitted per band. gain = NLL improvement over v3f (positive = better), 90% interval resampling games.\n",
             df.round(4).to_markdown(index=False), ""]
    if len(ref):
        lines += ["## A and Stockfish on the same positions (results/v3/search_A.md)\n",
                  ref[["model", "nll", "gain_vs_v3f", "lo", "hi"]].round(4).to_markdown(index=False), ""]
    lines += ["## Fitted parameters by band\n", pf.round(3).to_markdown(index=False), "",
              "## A additive check: aversion per pawn lost at each depth (raw weights)\n",
              pd.DataFrame(a_w).round(3).to_markdown(index=False), ""]
    (OUT / f"search_B{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    import os
    os._exit(0)
