"""Check 1 of docs/design.md §3.7: two-stage vs joint fit of the depth mixture, on M9's data.

Joint (M9, cached): r, v, τ, π fitted together (results/m9/fits/{d1,mix}.npz).
Two-stage: v frozen at the depth-0 fit (results/m9/fits/d0.npz); r, τ, π refitted. Two leaf
variants: v as is, and v with swing/threat/mate_threat zeroed at the leaves (the B design).
Same data, recipe and validation positions as results/m9/summary.md.

Writes results/v3/m9_twostage.md/.csv.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_m9 import DATA, L2, MAXITER, boot_diff, load_fit  # noqa: E402
from ecp.depth import DepthFit, _Graph, evaluate, fit_depth, load_npz  # noqa: E402
from ecp.lookahead import STATE_FEATURES  # noqa: E402
from ecp.pgn_stream import N_BANDS  # noqa: E402

FITS = Path("results/m9/fits")
OUT = Path("results/v3")


def main() -> None:
    t0 = time.time()
    train, st = load_npz(DATA / "train.npz")
    val, _ = load_npz(DATA / "val.npz", st)
    g_tr, g_va = _Graph(train, N_BANDS), _Graph(val, N_BANDS)
    print(f"loaded ({time.time() - t0:.0f}s)", flush=True)
    d0, d1, mix = (load_fit(FITS / f"{k}.npz") for k in ("d0", "d1", "mix"))
    fits = {"d0": d0, "d1 joint": d1, "mix joint": mix}
    mask = np.array([0.0 if k in ("swing", "threat", "mate_threat") else 1.0 for k in STATE_FEATURES], np.float32)
    for leaf_name, m in (("", np.ones_like(mask)), (" proxy-free leaves", mask)):
        g_tr.leaf_mask = g_va.leaf_mask = jnp.asarray(m)
        for kind in ("d1", "mix"):
            init = DepthFit(kind, d0.r, d0.v, d1.log_tau, np.zeros(N_BANDS, np.float32), 0, 0)
            t1 = time.time()
            f = fit_depth(train, N_BANDS, kind, l2=L2, init=init, maxiter=MAXITER, graph=g_tr, fixed_v=d0.v)
            name = f"{kind} two-stage{leaf_name}"
            res = evaluate(f, val, N_BANDS, g_va)
            fits[name] = (f, res, m)
            print(f"  {name}: val NLL {res['nll'].mean():.4f} ({(time.time() - t1) / 60:.1f} min)", flush=True)
    g_va.leaf_mask = jnp.ones_like(g_va.leaf_mask)
    results = {}
    for name, f in fits.items():
        if isinstance(f, tuple):
            results[name] = (f[0], f[1])
        else:
            results[name] = (f, evaluate(f, val, N_BANDS, g_va))
    games = np.array([p.rsplit("-", 1)[0] for p in val.pos_id])
    rng = np.random.default_rng(0)
    base = results["d0"][1]["nll"]
    rows = []
    for name, (f, r) in results.items():
        row = {"model": name, "nll": r["nll"].mean(), "top1": r["top1"].mean()}
        if name != "d0":
            row["gain_vs_d0"], row["lo"], row["hi"] = boot_diff(base, r["nll"], games, rng)
            row["tau_mean"] = float(np.mean(f.tau))
            if f.kind == "mix":
                row["depth1_share_mean"] = float(np.mean(1 - f.pi0))
        rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "m9_twostage.csv", index=False)
    lines = ["# Two-stage vs joint fit of the depth mixture (M9 data)\n",
             "Joint: r, v, τ, π fitted together (M9). Two-stage: v frozen at the depth-0 fit; r, τ, π refitted. "
             "'proxy-free leaves': swing, threat and mate_threat ignored at the leaves. gain = NLL improvement over d0 "
             "(positive = better), 90% interval resampling games. Per-band weights, M9's validation subsample.\n",
             df.round(4).to_markdown(index=False), ""]
    (OUT / "m9_twostage.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    import os
    os._exit(0)
