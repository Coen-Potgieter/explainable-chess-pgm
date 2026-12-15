"""Is the posterior predictive's advantage just calibration?

At small n, the v2 posterior predictive beat plug-in scoring by ~0.1–0.2 nats. If plug-in
predictions are merely overconfident, a single temperature applied to the utilities (u / T)
should recover most of the gap. We give the plug-in models an *oracle* temperature chosen
on validation itself (an upper bound on what calibration alone can do) and compare.

Writes results/m3/predictive_vs_temperature.csv and appends to results/m3/summary.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_m3 import P, band_phase_utils, fit_mle, subsample_per_band, val_nll  # noqa: E402
from run_m3_priors import predictive_nll  # noqa: E402

from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.hier import fit_svi, init_from_mle_v2, model_v2  # noqa: E402
from ecp.metrics import log_softmax_np  # noqa: E402
from ecp.pgn_stream import N_BANDS  # noqa: E402

OUT = Path("results/m3")


def oracle_temperature_nll(W: np.ndarray, d) -> tuple[float, float]:
    u = band_phase_utils(W, d).astype(np.float64)

    def nll(log_t: float) -> float:
        return float(-log_softmax_np(u / np.exp(log_t), d.seg, d.n_pos)[d.chosen_row].mean())

    r = minimize_scalar(nll, bounds=(-2, 2), method="bounded")
    return float(np.exp(r.x)), float(r.fun)


def main() -> None:
    train, val = load("train"), load("val")
    sc = Standardizer.fit(train.X)
    train.X, val.X = sc.transform(train.X), sc.transform(val.X)
    rows = []
    for n in (250, 1000):
        for seed in range(3):
            sub = subsample_per_band(train, n, seed)
            cands = {lam: fit_mle(sub, lam) for lam in (1e-4, 1e-3, 1e-2, 1e-1)}
            Wm = min(cands.values(), key=lambda W: val_nll(W, val))
            fh = fit_svi(sub.X, sub.seg, sub.chosen_row, sub.pos["band"].to_numpy(), sub.pos["phase_idx"].to_numpy(),
                         N_BANDS, P, sub.features, steps=1500, lr=0.01, init=init_from_mle_v2(Wm), log_every=0,
                         n_draws=100, model_fn=model_v2)
            t_m, nll_m_t = oracle_temperature_nll(Wm, val)
            t_h, nll_h_t = oracle_temperature_nll(fh.W_mean, val)
            rows.append({"n_per_band": n, "seed": seed,
                         "mle_plugin": val_nll(Wm, val), "mle_oracle_T": nll_m_t, "T_mle": t_m,
                         "v2_plugin": val_nll(fh.W_mean, val), "v2_oracle_T": nll_h_t, "T_v2": t_h,
                         "v2_predictive": predictive_nll(fh.W_draws[:50], val)})
            print(rows[-1], flush=True)
    # The full-data posterior, for reference.
    post = np.load(OUT / "posterior.npz")
    W_full = post["W_draws"]
    t_f, nll_f_t = oracle_temperature_nll(W_full.mean(0), val)
    full = {"n_per_band": "all (~32k)", "seed": "-", "v2_plugin": val_nll(W_full.mean(0), val),
            "v2_oracle_T": nll_f_t, "T_v2": t_f, "v2_predictive": predictive_nll(W_full[:50], val)}
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "predictive_vs_temperature.csv", index=False)
    agg = df.groupby("n_per_band")[["mle_plugin", "mle_oracle_T", "T_mle", "v2_plugin", "v2_oracle_T", "T_v2",
                                     "v2_predictive"]].mean()
    with open(OUT / "summary.md", "a") as fh_:
        fh_.write("\n## Is the predictive advantage just calibration? (oracle temperature on validation)\n\n")
        fh_.write("Mean over 3 seeds. `*_oracle_T` rescales plug-in utilities by the temperature that is best "
                  "*on validation itself*, an upper bound for calibration alone. T > 1 = plug-in was overconfident.\n\n")
        fh_.write(agg.round(4).to_markdown() + "\n\n")
        fh_.write(f"Full-data v2 posterior: plug-in {full['v2_plugin']:.4f}, oracle-T {full['v2_oracle_T']:.4f} "
                  f"(T = {full['T_v2']:.3f}), predictive {full['v2_predictive']:.4f}.\n")
    print(agg.round(4).to_string())
    print(full)


if __name__ == "__main__":
    main()
