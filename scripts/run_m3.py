"""M3: hierarchical Bayesian conditional logit (random walk over rating bands).

1. Full data: fit independent band × phase MLE weights (as in M2's TPx), then the
   hierarchical model with SVI, initialised from the MLE. Compare validation NLL; save
   posterior draws of W and tau; plot weight vs rating with 90% intervals.
2. Learning curve: with N training positions per band (N small to large), compare
   independent MLE (no pooling) with the hierarchical posterior mean (partial pooling).
   Pooling should help most when data per band is scarce.

Writes results/m3/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import PHASES, Standardizer, load  # noqa: E402
from ecp.hier import fit_svi, init_from_mle, init_from_mle_v2, model, model_v2  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402

OUT = Path("results/m3")
P = len(PHASES)
L2 = 1e-3  # overwritten from M2's choice if available


def band_phase_utils(W: np.ndarray, d) -> np.ndarray:
    """W: (B, P, F). Utilities for every move row of dataset d."""
    rb = d.pos["band"].to_numpy()[d.seg]
    rp = d.pos["phase_idx"].to_numpy()[d.seg]
    return np.sum(W[rb, rp] * d.X, axis=1)


def fit_mle(d, l2: float) -> np.ndarray:
    g = (d.pos["band"] * P + d.pos["phase_idx"]).to_numpy()
    m = fit_clogit(d.X, d.seg, d.chosen_row, g, N_BANDS * P, d.features, l2=l2)
    return m.W.reshape(N_BANDS, P, -1)


def val_nll(W, d) -> float:
    return float(per_position_metrics(band_phase_utils(W, d), d.seg, d.chosen_row)["nll"].mean())


def subsample_per_band(d, n: int, seed: int):
    rng = np.random.default_rng(seed)
    mask = np.zeros(d.n_pos, dtype=bool)
    for b in range(N_BANDS):
        idx = np.flatnonzero(d.pos["band"].to_numpy() == b)
        mask[rng.choice(idx, size=min(n, len(idx)), replace=False)] = True
    return d.subset(mask)


def identified_cells(d, min_positions: int = 30) -> np.ndarray:
    """(B, P, F) bool: the feature varies across legal moves in >= min_positions positions
    of that band × phase cell. Other cells are informed only by the prior."""
    F = d.X.shape[1]
    mx = np.full((d.n_pos, F), -np.inf, dtype=np.float32)
    mn = np.full((d.n_pos, F), np.inf, dtype=np.float32)
    np.maximum.at(mx, d.seg, d.X)
    np.minimum.at(mn, d.seg, d.X)
    varies = (mx - mn) > 1e-6
    out = np.zeros((N_BANDS, P, F), dtype=int)
    np.add.at(out, (d.pos["band"].to_numpy(), d.pos["phase_idx"].to_numpy()), varies.astype(int))
    return out >= min_positions


def plot_weights(W_draws: np.ndarray, features: list[str], path: Path, ident: np.ndarray) -> None:
    mids = [(BAND_EDGES[b] + BAND_EDGES[b + 1]) / 2 for b in range(N_BANDS)]
    n = len(features)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.4 * rows), sharex=True)
    colors = {"opening": "#1b9e77", "middlegame": "#7570b3", "endgame": "#d95f02"}
    for i, f in enumerate(features):
        ax = axes.flat[i]
        for p, ph in enumerate(PHASES):
            if not ident[:, p, i].any():
                continue  # this feature never varies in this phase: prior only, not plotted
            draws = W_draws[:, :, p, i]
            lo, mid, hi = np.percentile(draws, [5, 50, 95], axis=0)
            mask = ident[:, p, i]
            mid, lo, hi = (np.where(mask, v, np.nan) for v in (mid, lo, hi))
            ax.plot(mids, mid, color=colors[ph], label=ph, lw=1.5)
            ax.fill_between(mids, lo, hi, color=colors[ph], alpha=0.2, lw=0)
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title(f, fontsize=9)
        ax.tick_params(labelsize=7)
    for j in range(n, rows * cols):
        axes.flat[j].axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.supxlabel("Rating (band midpoint)")
    fig.supylabel("Weight (per 1 s.d. of feature)")
    fig.suptitle("Posterior median and 90% interval; cells with <30 informative positions omitted", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-full", action="store_true", help="reuse results/m3/posterior.npz")
    ap.add_argument("--sizes", type=int, nargs="+", default=[250, 1000, 4000, 16000])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--model", choices=["v1", "v2"], default="v2", help="model for the full-data fit")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    l2 = L2
    m2 = Path("results/m2/summary.md")
    if m2.exists():
        txt = m2.read_text()
        l2 = float(txt.split("L2 = ")[1].split(" ")[0])
    train, val = load("train"), load("val")
    scaler = Standardizer.fit(train.X)
    train.X, val.X = scaler.transform(train.X), scaler.transform(val.X)
    print(f"loaded ({time.time() - t0:.0f}s); l2={l2:g}", flush=True)

    if args.skip_full:
        post = np.load(OUT / "posterior.npz")
        W_mle, W_hier_mean = post["W_mle"], post["W_draws"].mean(0)
        tau = pd.read_csv(OUT / "tau.csv")
    else:
        # ---------------- 1. full data
        W_mle = fit_mle(train, l2)
        print(f"MLE val nll={val_nll(W_mle, val):.4f} ({time.time() - t0:.0f}s)", flush=True)
        fit = fit_svi(train.X, train.seg, train.chosen_row, train.pos["band"].to_numpy(),
                      train.pos["phase_idx"].to_numpy(), N_BANDS, P, train.features,
                      steps=800, lr=0.005,
                      init=init_from_mle(W_mle) if args.model == "v1" else init_from_mle_v2(W_mle),
                      model_fn=model if args.model == "v1" else model_v2)
        print(f"HIER ({args.model}) val nll={val_nll(fit.W_mean, val):.4f} ({time.time() - t0:.0f}s)", flush=True)
        np.savez_compressed(OUT / "posterior.npz", W_draws=fit.W_draws, tau_draws=fit.tau_draws,
                            W_mle=W_mle, features=np.array(train.features), elbo=np.array(fit.elbo))

        rows = []
        for b in range(N_BANDS):
            for p, ph in enumerate(PHASES):
                for i, f in enumerate(train.features):
                    d = fit.W_draws[:, b, p, i]
                    rows.append({"band": b, "phase": ph, "feature": f, "mle": W_mle[b, p, i],
                                 "mean": d.mean(), "q05": np.percentile(d, 5), "q95": np.percentile(d, 95)})
        pd.DataFrame(rows).to_csv(OUT / "weights_posterior.csv", index=False)
        tau = pd.DataFrame({"feature": train.features, "tau_mean": fit.tau_draws.mean(0),
                            "tau_q05": np.percentile(fit.tau_draws, 5, axis=0),
                            "tau_q95": np.percentile(fit.tau_draws, 95, axis=0)}).sort_values("tau_mean")
        tau.to_csv(OUT / "tau.csv", index=False)
        W_hier_mean = fit.W_mean

    W_draws_all = np.load(OUT / "posterior.npz")["W_draws"]
    ident = identified_cells(train)
    np.save(OUT / "identified_cells.npy", ident)
    plot_weights(W_draws_all, train.features, OUT / "weights_vs_rating.png", ident)

    # ---------------- 2. learning curve: pooling vs no pooling
    lc = []
    for n in args.sizes:
        for seed in range(args.seeds):
            sub = subsample_per_band(train, n, seed)
            # Tune the no-pooling baseline's L2 on validation (favours the baseline).
            cands = {lam: fit_mle(sub, lam) for lam in (1e-4, 1e-3, 1e-2, 1e-1)}
            Wm = min(cands.values(), key=lambda W: val_nll(W, val))
            row = {"n_per_band": n, "seed": seed, "mle_nll": val_nll(Wm, val)}
            for name, mfn, ini in (("v1", model, init_from_mle), ("v2", model_v2, init_from_mle_v2)):
                fh = fit_svi(sub.X, sub.seg, sub.chosen_row, sub.pos["band"].to_numpy(),
                             sub.pos["phase_idx"].to_numpy(), N_BANDS, P, sub.features,
                             steps=1500, lr=0.01, init=ini(Wm), log_every=0, n_draws=100, model_fn=mfn)
                row[f"hier_{name}_nll"] = val_nll(fh.W_mean, val)
            lc.append(row)
            print(f"  lc n={n} seed={seed}: {lc[-1]} ({time.time() - t0:.0f}s)", flush=True)
    lc = pd.DataFrame(lc)
    lc.to_csv(OUT / "learning_curve.csv", index=False)

    with open(OUT / "summary.md", "w") as fh_:
        fh_.write("# M3 results (validation split)\n\n")
        fh_.write(f"- Independent band × phase MLE (L2 = {l2:g}): val NLL = {val_nll(W_mle, val):.4f}\n")
        fh_.write(f"- Hierarchical random-walk model ({args.model}), SVI posterior mean: val NLL = "
                  f"{val_nll(W_hier_mean, val):.4f}\n\n")
        fh_.write("## Random-walk step size tau per feature (small = flat across rating)\n\n")
        fh_.write(tau.round(4).to_markdown(index=False))
        fh_.write("\n\n## Learning curve: no pooling vs partial pooling\n\n")
        for name in ("v1", "v2"):
            dcol = lc["mle_nll"] - lc[f"hier_{name}_nll"]
            lc[f"diff_{name}"] = dcol
        agg = lc.groupby("n_per_band").agg(
            mle_nll=("mle_nll", "mean"), v1_nll=("hier_v1_nll", "mean"), v2_nll=("hier_v2_nll", "mean"),
            v1_gain=("diff_v1", "mean"), v1_wins=("diff_v1", lambda d: int((d > 0).sum())),
            v2_gain=("diff_v2", "mean"), v2_gain_sd=("diff_v2", "std"),
            v2_wins=("diff_v2", lambda d: int((d > 0).sum())), seeds=("diff_v2", "size"))
        fh_.write("The baseline's L2 is tuned on validation from {1e-4, 1e-3, 1e-2, 1e-1} at each size. "
                  "gain = MLE NLL - hierarchical NLL (positive = pooling helps); wins = seeds where it helps.\n\n")
        fh_.write(agg.round(4).to_markdown())
        fh_.write("\n\n![weights vs rating](weights_vs_rating.png)\n")
    print(f"done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
