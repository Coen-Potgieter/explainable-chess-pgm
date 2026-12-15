"""M3 follow-up: robustness of the hierarchical model when data per band is scarce.

Diagnosis (research log): with 250 positions per band, v2 with a Normal(0, 2) prior on
standardised weights sometimes inflates a few weights (near-separation in sparse cells),
and plug-in predictions with the posterior mean become confidently wrong on a few positions.

Compared on identical subsamples, against the L2-tuned no-pooling MLE:
    v2, prior scale 2 (as before) vs prior scale 1 (weakly informative on standardised features)
    scored by the plug-in posterior mean vs the posterior predictive (average of draws' probabilities)

Writes results/m3/prior_robustness.csv and appends a section to results/m3/summary.md.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_m3 import P, band_phase_utils, fit_mle, subsample_per_band, val_nll  # noqa: E402

from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.hier import fit_svi, init_from_mle_v2, model_v2  # noqa: E402
from ecp.metrics import log_softmax_np  # noqa: E402
from ecp.pgn_stream import N_BANDS  # noqa: E402

OUT = Path("results/m3")


def predictive_nll(W_draws: np.ndarray, d) -> float:
    """Mean NLL under the posterior predictive: p(a) = mean over draws of softmax_s(a)."""
    n = d.n_pos
    logps = []
    for W in W_draws:
        lp = log_softmax_np(band_phase_utils(W, d).astype(np.float64), d.seg, n)
        logps.append(lp[d.chosen_row])
    logps = np.stack(logps)  # (S, n_pos)
    m = logps.max(0)
    return float(-(m + np.log(np.exp(logps - m).mean(0))).mean())


def main() -> None:
    train, val = load("train"), load("val")
    sc = Standardizer.fit(train.X)
    train.X, val.X = sc.transform(train.X), sc.transform(val.X)
    rows = []
    for n in (250, 1000):
        for seed in range(5):
            sub = subsample_per_band(train, n, seed)
            cands = {lam: fit_mle(sub, lam) for lam in (1e-4, 1e-3, 1e-2, 1e-1)}
            Wm = min(cands.values(), key=lambda W: val_nll(W, val))
            row = {"n_per_band": n, "seed": seed, "mle": val_nll(Wm, val)}
            for s_mu in (2.0, 1.0):
                mfn = functools.partial(model_v2, s_mu=s_mu)
                fh = fit_svi(sub.X, sub.seg, sub.chosen_row, sub.pos["band"].to_numpy(),
                             sub.pos["phase_idx"].to_numpy(), N_BANDS, P, sub.features, steps=1500, lr=0.01,
                             init=init_from_mle_v2(Wm), log_every=0, n_draws=100, model_fn=mfn)
                row[f"v2_s{s_mu:g}_plugin"] = val_nll(fh.W_mean, val)
                row[f"v2_s{s_mu:g}_predictive"] = predictive_nll(fh.W_draws[:50], val)
            rows.append(row)
            print(row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "prior_robustness.csv", index=False)
    cols = [c for c in df.columns if c.startswith("v2_")]
    agg = df.groupby("n_per_band")[["mle"] + cols].mean()
    wins = pd.DataFrame({c: df.assign(w=df["mle"] - df[c] > 0).groupby("n_per_band")["w"].sum() for c in cols})
    worst = pd.DataFrame({c: (df[c] - df["mle"]).groupby(df["n_per_band"]).max() for c in cols})
    with open(OUT / "summary.md", "a") as fh_:
        fh_.write("\n## Robustness in the scarce-data regime: prior scale and scoring rule (v2)\n\n")
        fh_.write("Mean validation NLL over 5 seeds:\n\n" + agg.round(4).to_markdown() + "\n\n")
        fh_.write("Seeds (of 5) where the hierarchical model beats the tuned MLE:\n\n" + wins.to_markdown() + "\n\n")
        fh_.write("Worst seed, NLL minus MLE NLL (positive = worse than MLE):\n\n" + worst.round(4).to_markdown() + "\n")
    print(agg.round(4).to_string())
    print(wins.to_string())


if __name__ == "__main__":
    main()
