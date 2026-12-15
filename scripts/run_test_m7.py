"""M7 final test-split evaluation. Run once, after M7 choices were frozen on validation.

Frozen choices: styles-only per-decision K = 4 (the interpreted model) and hybrid
per-decision K = 8 (the best validation NLL), each the seed with the lower validation NLL.
Reference: TPx (results/m7/fits/tpx.npy, same train fit used to initialise M7).
Writes results/test/m7.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_m7 import FITS, load_fit  # noqa: E402

from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from ecp.mixture import _class_logp, chosen_class_logp, decision_nll  # noqa: E402

RNG = np.random.default_rng(0)


def main() -> None:
    grid = pd.read_csv("results/m7/grid.csv")
    train, test = load("train"), load("test")
    sc = Standardizer.fit(train.X)
    del train
    test.X = sc.transform(test.X)
    tb, tp = test.pos["band"].to_numpy(), test.pos["phase_idx"].to_numpy()
    W = np.load(FITS / "tpx.npy")
    m_tpx = per_position_metrics(np.sum(W[tb[test.seg], tp[test.seg]] * test.X, axis=1), test.seg, test.chosen_row)
    nll_tpx = m_tpx["nll"].to_numpy()
    rows = [{"model": "TPx (no mixture)", "nll": nll_tpx.mean(), "gain_vs_tpx": 0.0, "q05": 0.0, "q95": 0.0,
             "top1": m_tpx["top1"].mean(), "top3": m_tpx["top3"].mean()}]
    for kind, K in (("styles", 4), ("hybrid", 8)):
        sub = grid[(grid["kind"] == kind) & (grid["level"] == "decision") & (grid["K"] == K)]
        seed = int(sub.loc[sub["nll_prior"].idxmin(), "seed"])
        fit = load_fit(FITS / f"{kind}_decision_K{K}_s{seed}.npz")
        nll = decision_nll(fit, chosen_class_logp(fit, test.X, test.seg, test.chosen_row, tb, tp), tb)
        lp_rows = np.asarray(_class_logp(jnp.asarray(fit.D), None if fit.base is None else jnp.asarray(fit.base),
                                         jnp.asarray(test.X), jnp.asarray(test.seg), jnp.asarray(tb[test.seg]),
                                         jnp.asarray(tp[test.seg]), test.n_pos), dtype=np.float64)
        p_rows = (np.exp(lp_rows) * fit.pi[tb[test.seg]]).sum(1)
        mk = per_position_metrics(np.log(p_rows), test.seg, test.chosen_row)  # log-probs as utilities
        d = nll_tpx - nll
        boot = [d[RNG.integers(0, len(d), len(d))].mean() for _ in range(1000)]
        rows.append({"model": f"{kind} per-decision mixture, K = {K} (seed {seed})", "nll": nll.mean(),
                     "gain_vs_tpx": d.mean(), "q05": np.percentile(boot, 5), "q95": np.percentile(boot, 95),
                     "top1": mk["top1"].mean(), "top3": mk["top3"].mean()})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    Path("results/test/m7.md").write_text(
        "# M7 on the test split (run once)\n\nGain = TPx NLL − model NLL per position; 90% bootstrap interval "
        "over positions.\n\n" + df.round(4).to_markdown(index=False) + "\n")
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
