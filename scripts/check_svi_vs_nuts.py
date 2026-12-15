"""Calibration check for M3: mean-field SVI vs NUTS on a reduced problem.

Mean-field variational inference typically underestimates posterior variance when
parameters are correlated (here: correlated features, and random-walk steps). We fit the
same hierarchical model to middlegame positions only, 1000 per band, with both SVI and NUTS,
and compare posterior means and standard deviations of W.

Writes results/m3/svi_vs_nuts.csv and appends a section to results/m3/summary.md.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpyro.infer import MCMC, NUTS, init_to_value

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.hier import assemble_W, fit_svi, init_from_mle, model  # noqa: E402
from ecp.pgn_stream import N_BANDS  # noqa: E402

OUT = Path("results/m3")


def main() -> None:
    t0 = time.time()
    train = load("train")
    train.X = Standardizer.fit(train.X).transform(train.X)
    rng = np.random.default_rng(0)
    mask = np.zeros(train.n_pos, dtype=bool)
    for b in range(N_BANDS):
        idx = np.flatnonzero((train.pos["band"].to_numpy() == b) & (train.pos["phase"].to_numpy() == "middlegame"))
        mask[rng.choice(idx, 1000, replace=False)] = True
    d = train.subset(mask)
    band = d.pos["band"].to_numpy()
    phase = np.zeros(d.n_pos, dtype=int)
    print(f"subset: {d.n_pos} positions, {len(d.seg)} rows", flush=True)

    # Initialise both methods at a per-band MLE.
    from ecp.clogit import fit_clogit

    W_mle = fit_clogit(d.X, d.seg, d.chosen_row, band, N_BANDS, d.features, l2=1e-3).W[:, None, :]
    init = init_from_mle(W_mle)

    svi = fit_svi(d.X, d.seg, d.chosen_row, band, phase, N_BANDS, 1, d.features, steps=3000, lr=0.01,
                  init=init, n_draws=1000, log_every=0)
    print(f"svi done ({time.time() - t0:.0f}s)", flush=True)

    args = (jnp.asarray(d.X), jnp.asarray(d.seg), jnp.asarray(d.chosen_row), jnp.asarray(band[d.seg]),
            jnp.asarray(phase[d.seg]), d.n_pos, N_BANDS, 1)
    mcmc = MCMC(NUTS(model, init_strategy=init_to_value(values=init), target_accept_prob=0.85),
                num_warmup=400, num_samples=400, num_chains=2, chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(0), *args)
    s = mcmc.get_samples()
    W_nuts = np.asarray(jax.vmap(assemble_W)(s["w0"], s["tau"], s["eps"]))[:, :, 0, :]  # (S, B, F)
    print(f"nuts done ({time.time() - t0:.0f}s)", flush=True)
    diverging = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())

    from numpyro.diagnostics import summary as nsummary

    diag = nsummary(mcmc.get_samples(group_by_chain=True), group_by_chain=True)
    rhat_max = max(float(np.nanmax(v["r_hat"])) for v in diag.values())
    ess_min = min(float(np.nanmin(v["n_eff"])) for v in diag.values())

    W_svi = svi.W_draws[:, :, 0, :]
    rows = []
    for b in range(N_BANDS):
        for i, f in enumerate(d.features):
            rows.append({"band": b, "feature": f,
                         "svi_mean": W_svi[:, b, i].mean(), "nuts_mean": W_nuts[:, b, i].mean(),
                         "svi_sd": W_svi[:, b, i].std(), "nuts_sd": W_nuts[:, b, i].std()})
    df = pd.DataFrame(rows)
    df["sd_ratio"] = df["svi_sd"] / df["nuts_sd"]
    df["mean_diff_in_nuts_sd"] = (df["svi_mean"] - df["nuts_mean"]) / df["nuts_sd"]
    df.to_csv(OUT / "svi_vs_nuts.csv", index=False)

    tau_cmp = pd.DataFrame({"feature": d.features, "svi_tau": svi.tau_draws.mean(0),
                            "nuts_tau": np.asarray(s["tau"]).mean(0)})
    q = df["sd_ratio"].quantile([0.1, 0.5, 0.9])
    with open(OUT / "summary.md", "a") as fh:
        fh.write("\n## Calibration check: mean-field SVI vs NUTS (middlegame, 1000 positions/band)\n\n")
        fh.write(f"- NUTS: 2 chains × 400 draws, divergences = {diverging}, max R-hat = {rhat_max:.3f}, "
                 f"min ESS = {ess_min:.0f}\n")
        fh.write(f"- Posterior SD ratio SVI/NUTS over all band × feature weights: 10% = {q[0.1]:.2f}, "
                 f"median = {q[0.5]:.2f}, 90% = {q[0.9]:.2f}\n")
        fh.write(f"- |SVI mean - NUTS mean| in NUTS SDs: median = "
                 f"{df['mean_diff_in_nuts_sd'].abs().median():.2f}, 90% = "
                 f"{df['mean_diff_in_nuts_sd'].abs().quantile(0.9):.2f}\n")
        fh.write(f"- Correlation of tau (SVI vs NUTS) across features: "
                 f"{np.corrcoef(tau_cmp['svi_tau'], tau_cmp['nuts_tau'])[0, 1]:.2f}\n")
    print(open(OUT / "summary.md").read().split("## Calibration check")[1], flush=True)


if __name__ == "__main__":
    main()
