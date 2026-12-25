"""Joint fit of variant B with tied weights (docs/design.md §3.9).

One set of per-band weights: habits r (21 move features), proxies p (swing, threat, mate_threat)
and position weights v (20 φ̃ features), standardised with the subsample's training stats.
Mixture component k uses

    u_k(a) = r·ψ(a) + p·proxies(a) + V_k(a),   V_0 = v·z(φ̃(after a)),   V_k = softmin_τ(v·z(leaf φ̃))

so u_0 is the v3f utility. Leaves come from the Rust search as φ̃ (ecp_core.b_leaf_phi_batch):
depth-1 leaves do not depend on v; depth-2 leaves (our best follow-up) do, so depth 2 alternates
fit and search until the training NLL (with leaves re-searched under the fitted v) settles.

Models (each mixture): current B (two-stage, frozen full-data evaluator, refitted here for pairing),
tied two-stage (v frozen at the subsample's v3f fit), joint, joint with free β.

Usage: python scripts/fit_joint.py --sets d1full d1d2cand [--rounds 5] [--threads 8]
Writes results/v3/search_joint.md/.csv/.json and search_joint_weights.csv.
"""

from __future__ import annotations

import argparse
import json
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
import chess  # noqa: E402
import ecp_core  # noqa: E402
from b_search import FIT, MODES, rust_evaluators  # noqa: E402
from compare_search import ROOT  # noqa: E402
import fit_b  # noqa: E402
from fit_b import BData, fit as fit_b_model, make_logp as make_logp_b  # noqa: E402
from run_m10 import L2, boot_gain, scored  # noqa: E402
from ecp.clogit import fit_clogit, segment_log_softmax  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402
from ecp.search_b import PROXIES  # noqa: E402
from ecp.v3features import V3F_FEATURES  # noqa: E402
from ecp.v3data import add_descriptors, phase_index  # noqa: E402

OUT = Path("results/v3")
MAXITER = 300
FEATS = list(V3F_FEATURES)
PHI_IDX = [i for i, f in enumerate(FEATS) if f.startswith("s_") and f not in PROXIES]
PHI_NAMES = [FEATS[i] for i in PHI_IDX]
RS_ORDER = [PHI_NAMES.index(n) for n in ecp_core.PHI]      # ecp_core order -> our position
TO_OURS = [list(ecp_core.PHI).index(n) for n in PHI_NAMES]  # our order -> ecp_core column
SETS = {"d1full": (["d1full"], "B_d1full mixture"), "d1d2cand": (["d1cand", "d2cand"], "B_d1+d2 cand mixture"),
        "d1d2full": (["d1full", "d2full"], "B_d1+d2 full mixture")}


class Part:
    """One split: rows, design matrix, positions (fen, evaluator index) for the Rust search."""

    def __init__(self, d, X, pos):
        self.d, self.N, self.R = d, d.n_pos, len(d.seg)
        self.X = jnp.asarray(X)
        self.seg = jnp.asarray(d.seg)
        self.row_band = jnp.asarray(d.pos.band.to_numpy()[d.seg])
        self.pos_band = jnp.asarray(d.pos.band.to_numpy())
        self.chosen = jnp.asarray(d.chosen_row)
        p = pos.set_index("pos_id").loc[d.pos.pos_id.to_numpy()]
        self.fens = p.fen.tolist()
        self.ev_idx = (d.pos.band.to_numpy().astype(int) * 6 + p.cell.to_numpy().astype(int)).tolist()
        self.key = pd.MultiIndex.from_frame(d.moves)


def evaluators(v: np.ndarray, sc: Standardizer, frozen: list) -> list:
    """Rust evaluators per (band, cell): φ̃ from the current v (per band, subsample standardiser),
    habits (candidate ranking) from the frozen evaluator, so the searched tree stays fixed."""
    mean, std = sc.mean[PHI_IDX], sc.std[PHI_IDX]
    out = []
    for b in range(N_BANDS):
        scale = v[b] / std
        for c in range(6):
            e = frozen[b * 6 + c]
            out.append(([float(mean[i]) for i in RS_ORDER], [float(scale[i]) for i in RS_ORDER], e[2], e[3]))
    return out


def leaves(part: Part, mode: str, evs: list, sc: Standardizer, threads: int):
    depth, k = MODES[mode]
    n_moves, moves, n, phi = ecp_core.b_leaf_phi_batch(part.fens, part.ev_idx, evs, depth, k, threads)
    n = np.frombuffer(n, np.uint32).astype(np.int64)
    phi = np.frombuffer(phi, np.float32).reshape(-1, 20)[:, TO_OURS]
    pids = np.repeat(np.array([str(x) for x in part.d.pos.pos_id.to_numpy()]), n_moves)
    key = pd.MultiIndex.from_arrays([pids, np.array(moves)])
    idx = pd.Series(np.arange(len(key)), index=key).reindex(
        pd.MultiIndex.from_arrays([part.key.get_level_values(0).astype(str), part.key.get_level_values(1)])).to_numpy()
    assert not np.isnan(idx).any(), f"{mode}: rows missing"
    idx = idx.astype(np.int64)
    start = np.r_[0, np.cumsum(n)[:-1]]
    nr = n[idx]
    src = np.concatenate([np.arange(start[i], start[i] + c) for i, c in zip(idx, nr)])
    Z = ((phi[src] - sc.mean[PHI_IDX]) / sc.std[PHI_IDX]).astype(np.float32)
    row = np.repeat(np.arange(len(idx)), nr)
    return dict(Z=jnp.asarray(Z), row=jnp.asarray(row), has=jnp.asarray(nr > 0),
                log_n=jnp.asarray(np.log(np.maximum(nr, 1)).astype(np.float32)))


def make_logp(part: Part, L: list, kind: str):
    """kind: 'joint', 'joint_beta' or 'tied2' (v frozen at w0's φ̃ part)."""
    phi = jnp.asarray(PHI_IDX)

    def logp(params, w0):
        w, log_tau, logit_pi, beta = params
        if kind == "tied2":
            w = w.at[:, phi].set(w0[:, phi])
        base = jnp.sum(w[part.row_band] * part.X, axis=1)
        v0 = jnp.sum(w[part.row_band][:, phi] * part.X[:, phi], axis=1)
        tau = jnp.exp(log_tau)[part.row_band]
        comps = [segment_log_softmax(base, part.seg, part.N)[part.chosen]]
        for g in L:
            vals_all = g["Z"] @ w[:, phi].T                       # (leaves, bands)
            lb = part.row_band[g["row"]]
            vals = jnp.take_along_axis(vals_all, lb[:, None], axis=1)[:, 0]
            y = -vals / tau[g["row"]]
            mx = jax.lax.stop_gradient(jax.ops.segment_max(y, g["row"], num_segments=part.R))
            mx = jnp.where(g["has"], mx, 0.0)
            s = jax.ops.segment_sum(jnp.exp(y - mx[g["row"]]), g["row"], num_segments=part.R)
            soft = -tau * (jnp.log(jnp.where(g["has"], s, 1.0)) + mx - g["log_n"])
            delta = jnp.where(g["has"], soft - v0, 0.0)
            b = beta[part.row_band] if kind == "joint_beta" else 1.0
            comps.append(segment_log_softmax(base + b * delta, part.seg, part.N)[part.chosen])
        lpi = jax.nn.log_softmax(jnp.concatenate([jnp.zeros((N_BANDS, 1)), logit_pi], axis=1), axis=1)[part.pos_band]
        return jax.scipy.special.logsumexp(lpi + jnp.stack(comps, 1), axis=1)
    return logp


def fit(part: Part, L: list, kind: str, w0: np.ndarray, start=None):
    K = len(L)
    shapes = [(N_BANDS, len(FEATS)), (N_BANDS,), (N_BANDS, K), (N_BANDS,)]
    sizes = [int(np.prod(s)) for s in shapes]
    logp = make_logp(part, L, kind)
    w0j = jnp.asarray(w0, jnp.float32)

    def unpack(theta):
        out, i = [], 0
        for s, n in zip(shapes, sizes):
            out.append(theta[i:i + n].reshape(s))
            i += n
        return out

    def objective(theta):
        p = unpack(theta)
        w = p[0].at[:, jnp.asarray(PHI_IDX)].set(w0j[:, jnp.asarray(PHI_IDX)]) if kind == "tied2" else p[0]
        return -jnp.mean(logp(p, w0j)) + 0.5 * L2 * jnp.sum(w ** 2)

    vg = jax.jit(jax.value_and_grad(objective))
    theta0 = (np.concatenate([w0.ravel(), np.zeros(N_BANDS), np.zeros(N_BANDS * K), np.ones(N_BANDS)])
              if start is None else np.concatenate([x.ravel() for x in start]))
    bounds = ([(None, None)] * sizes[0] + [(-4.0, 3.0)] * sizes[1] + [(-8.0, 8.0)] * sizes[2]
              + [(None, None)] * sizes[3])
    res = minimize(lambda t: tuple(np.asarray(x, np.float64) for x in vg(jnp.asarray(t, jnp.float32))),
                   theta0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": MAXITER})
    p = [np.asarray(x) for x in unpack(res.x)]
    if kind == "tied2":
        p[0][:, PHI_IDX] = w0[:, PHI_IDX]
    return p, int(res.nit), float(res.fun)


def nll_rows(part: Part, L: list, kind: str, p, w0) -> np.ndarray:
    return -np.asarray(make_logp(part, L, kind)([jnp.asarray(x) for x in p], jnp.asarray(w0, jnp.float32)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["d1full", "d1d2cand"])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    fit_b.SUFFIX = "_rs"  # current B reads the Rust search output (d2full exists only there)
    ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
    data = {}
    for s in ("train", "val"):
        d = load(s, root=ROOT, features=FEATS)
        data[s] = scored(d.subset(d.pos.pos_id.isin(ids).to_numpy()))
    tr, va = data["train"], data["val"]
    sc = Standardizer.fit(tr.X)
    Xtr, Xva = sc.transform(tr.X), sc.transform(va.X)
    bt, bv = tr.pos.band.to_numpy(), va.pos.band.to_numpy()
    base = fit_clogit(Xtr, tr.seg, tr.chosen_row, bt, N_BANDS, FEATS, l2=L2)
    w0 = np.asarray(base.W, np.float32)
    res = {"v3f": per_position_metrics(base.utilities(Xva, bv[va.seg]), va.seg, va.chosen_row).nll.to_numpy()}
    print(f"v3f: {res['v3f'].mean():.4f}", flush=True)

    pos = pd.read_parquet("data/v3/old/processed/positions")
    pos = pos[pos.pos_id.isin(ids) & pos.split.isin(["train", "val"])].reset_index(drop=True)
    pos = add_descriptors(pos)
    pos["cell"] = phase_index(pos, "six")
    z = np.load(FIT)
    frozen = rust_evaluators(list(z["features"]), z["W_draws"].mean(axis=0), z["mean"], z["std"])
    ptr, pva = Part(tr, Xtr, pos), Part(va, Xva, pos)

    # Consistency: the dataset's root φ̃ columns equal the Rust φ̃ of the position after the move.
    chk = []
    rng = np.random.default_rng(0)
    for r in rng.choice(len(tr.seg), 300, replace=False):
        pi = int(tr.seg[r])
        fen, mv = ptr.fens[pi], tr.moves.move.iloc[r]

        b = chess.Board(fen)
        rb = ecp_core.root_balance(fen)
        us = b.turn
        b.push_uci(mv)
        f = np.array(ecp_core.phi(b.fen(), us, rb))[TO_OURS]
        chk.append(np.max(np.abs(f - tr.X[r, PHI_IDX])))
    print(f"root φ̃ consistency (300 rows): max |dataset − rust| = {max(chk):.2e}", flush=True)

    rows_par, weights, conv = [], [], []
    for set_name in a.sets:
        modes, b_name = SETS[set_name]
        # 1. current B (two-stage, frozen full-data evaluator), refitted for paired comparisons
        p, nit = fit_b_model(BData(tr, Xtr, [m for m in modes]), "mixture", len(modes), base.W)[0::2]
        res[f"{set_name}: 1 current B"] = -np.asarray(make_logp_b(BData(va, Xva, modes), "mixture", len(modes))(
            [jnp.asarray(x) for x in p]))
        print(f"{set_name} current B: {res[f'{set_name}: 1 current B'].mean():.4f}", flush=True)
        depends = any(MODES[m][0] == 2 for m in modes)
        for kind, label in [("tied2", "2 tied two-stage"), ("joint", "3 joint"), ("joint_beta", "4 joint, free β")]:
            t0 = time.time()
            v = w0[:, PHI_IDX]
            fixed = {m: (leaves(ptr, m, evaluators(v, sc, frozen), sc, a.threads),
                         leaves(pva, m, evaluators(v, sc, frozen), sc, a.threads))
                     for m in modes if MODES[m][0] == 1}
            start, prev = None, np.inf
            Ltr = [fixed[m][0] if m in fixed else leaves(ptr, m, evaluators(v, sc, frozen), sc, a.threads) for m in modes]
            for rnd in range(a.rounds if (depends and kind != "tied2") else 1):
                p, nit, _ = fit(ptr, Ltr, kind, w0, start)
                start = p
                v = p[0][:, PHI_IDX]
                if not depends or kind == "tied2":
                    break
                # training NLL with leaves re-searched under the new v (a consistent tree)
                Ltr = [fixed[m][0] if m in fixed else leaves(ptr, m, evaluators(v, sc, frozen), sc, a.threads) for m in modes]
                cur = float(nll_rows(ptr, Ltr, kind, p, w0).mean())
                conv.append({"set": set_name, "model": label, "round": rnd + 1, "train_nll": cur, "iterations": nit})
                print(f"  {set_name} {label} round {rnd + 1}: train {cur:.5f} ({nit} it)", flush=True)
                if abs(prev - cur) < 1e-4:
                    break
                prev = cur
            Lva = [fixed[m][1] if m in fixed else leaves(pva, m, evaluators(v, sc, frozen), sc, a.threads) for m in modes]
            name = f"{set_name}: {label}"
            res[name] = nll_rows(pva, Lva, kind, p, w0)
            print(f"{name}: {res[name].mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
            for b in range(N_BANDS):
                pi = np.exp(np.r_[0.0, p[2][b]]) / np.exp(np.r_[0.0, p[2][b]]).sum()
                row = {"model": name, "band": BAND_EDGES[b], "tau": float(np.exp(p[1][b]))}
                row |= {f"pi_{k}": float(x) for k, x in enumerate(pi)}
                if kind == "joint_beta":
                    row["beta"] = float(p[3][b])
                rows_par.append(row)
                if kind == "joint":
                    weights.append({"set": set_name, "band": BAND_EDGES[b],
                                    **{f: float(p[0][b, i]) - float(w0[b, i]) for f, i in zip(PHI_NAMES, PHI_IDX)}})

    rng = np.random.default_rng(0)
    g = va.pos.game_id.to_numpy()
    summ = []
    for name, nll in res.items():
        row = {"model": name, "nll": nll.mean()}
        if name != "v3f":
            row["gain_vs_v3f"], row["lo"], row["hi"] = boot_gain(res["v3f"], nll, g, rng)
        summ.append(row)
    pairs = []
    for set_name in a.sets:
        for x, y in [("3 joint", "2 tied two-stage"), ("3 joint", "1 current B"), ("4 joint, free β", "3 joint"),
                     ("2 tied two-stage", "1 current B")]:
            gain, lo, hi = boot_gain(res[f"{set_name}: {y}"], res[f"{set_name}: {x}"], g, rng)
            pairs.append({"set": set_name, "model": x, "vs": y, "gain": gain, "lo": lo, "hi": hi})
    df, pdf, pf = pd.DataFrame(summ), pd.DataFrame(pairs), pd.DataFrame(rows_par)
    wf = pd.DataFrame(weights)
    df.to_csv(OUT / "search_joint.csv", index=False)
    wf.to_csv(OUT / "search_joint_weights.csv", index=False)
    (OUT / "search_joint.json").write_text(json.dumps({"sets": a.sets, "rounds": a.rounds, "l2": L2,
                                                       "maxiter": MAXITER, "root_phi_consistency": max(chk)}, indent=1))
    wmean = wf.drop(columns=["band"]).groupby("set").mean().T.round(3) if len(wf) else pd.DataFrame()
    lines = ["# Joint fit of variant B with tied weights (docs/design.md §3.9)\n",
             f"M10 subsample: train {tr.n_pos:,}, validation {va.n_pos:,}. Per-band weights, L2 1e-4, mixtures. "
             "1 = current B (two-stage, frozen full-data evaluator with phase cells); 2 = tied two-stage (v frozen at "
             "the subsample's v3f fit, β = 1); 3 = joint (r, p, v, τ, π together, β = 1); 4 = joint with free β. "
             f"Root φ̃ consistency (dataset vs Rust, 300 rows): {max(chk):.1e}.\n",
             df.round(4).to_markdown(index=False), "",
             "## Paired comparisons (gain of the first over the second)\n", pdf.round(4).to_markdown(index=False), ""]
    if conv:
        lines += ["## Alternating rounds (training NLL with leaves re-searched under the fitted v)\n",
                  pd.DataFrame(conv).round(5).to_markdown(index=False), ""]
    lines += ["## Parameters by band\n", pf.round(3).to_markdown(index=False), "",
              "## Joint minus depth-0 position weights (standardised, mean over bands)\n",
              wmean.to_markdown(), ""]
    (OUT / "search_joint.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    import os
    os._exit(0)
