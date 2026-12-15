"""M9: does one reply of lookahead help predict human moves, and more so for stronger players?

Fits on the train subsample from scripts/build_lookahead.py and scores on the validation
subsample (design.md §3.4, hypotheses S1, H7–H9):

  v1      per-band conditional logit on the 34 v1 features (same positions)    -> S1
  d0      move habits + evaluator of the position after the move
  d1      the same, evaluated after every reply, softmin with temperature τ_b    -> H7, H8
  mix     π_b·d0 + (1-π_b)·d1 with shared weights                                 -> H8
  mixscale control for mix: π_b·d0 + (1-π_b)·(d0 rescaled by κ_b), no lookahead

Writes results/m9/{summary.md, metrics.csv, by_band.csv, weights.csv, config.json, *.png}.
Fits are cached in results/m9/fits/ (git-ignored).
"""

from __future__ import annotations

import json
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
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.depth import DepthFit, _Graph, evaluate, fit_depth, load_npz  # noqa: E402
from ecp.lookahead import MOVE_FEATURES, STATE_FEATURES  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402

DATA = Path("data/processed/m9")
OUT = Path("results/m9")
FITS = OUT / "fits"
L2 = 1e-4
MAXITER = 400
N_BOOT = 1000
SEED = 0


def band_label(b: int) -> str:
    return f"{BAND_EDGES[b]}"


def save_fit(f: DepthFit, path: Path) -> None:
    np.savez(path, r=f.r, v=f.v, log_tau=f.log_tau, logit_pi=f.logit_pi,
             meta=json.dumps({"kind": f.kind, "objective": f.objective, "n_iter": f.n_iter}))


def load_fit(path: Path) -> DepthFit:
    z = np.load(path)
    m = json.loads(str(z["meta"]))
    return DepthFit(m["kind"], z["r"], z["v"], z["log_tau"], z["logit_pi"], m["objective"], m["n_iter"])


def get_fit(kind, train, g_tr, init=None) -> DepthFit:
    path = FITS / f"{kind}.npz"
    if path.exists():
        return load_fit(path)
    t0 = time.time()
    f = fit_depth(train, N_BANDS, "d1" if kind == "d1" else kind, l2=L2, init=init, maxiter=MAXITER, graph=g_tr)
    print(f"  {kind}: objective {f.objective:.4f}, {f.n_iter} iterations, {(time.time() - t0) / 60:.1f} min",
          flush=True)
    save_fit(f, path)
    return f


def v1_baseline(train_ids, val_ids, val_order) -> dict[str, np.ndarray]:
    """Per-band conditional logit on the v1 features, same train/val positions."""
    tr, va = load("train"), load("val")
    tr = tr.subset(tr.pos["pos_id"].isin(set(train_ids)).to_numpy())
    va = va.subset(va.pos["pos_id"].isin(set(val_ids)).to_numpy())
    sc = Standardizer.fit(tr.X)
    tr.X, va.X = sc.transform(tr.X), sc.transform(va.X)
    m = fit_clogit(tr.X, tr.seg, tr.chosen_row, tr.pos["band"].to_numpy(), N_BANDS, tr.features, l2=L2)
    u = m.utilities(va.X, va.pos["band"].to_numpy()[va.seg])
    r = per_position_metrics(u, va.seg, va.chosen_row)
    idx = pd.Series(np.arange(va.n_pos), index=va.pos["pos_id"]).loc[val_order].to_numpy()
    return {"nll": r["nll"].to_numpy()[idx], "top1": r["top1"].to_numpy()[idx]}


def boot_diff(a: np.ndarray, b: np.ndarray, games: np.ndarray, rng) -> tuple[float, float, float]:
    """Mean of a - b with a 90% game-cluster bootstrap interval."""
    _, gi = np.unique(games, return_inverse=True)
    d = a - b
    sums, counts = np.bincount(gi, d), np.bincount(gi)
    G = len(sums)
    reps = []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        reps.append((w * sums).sum() / (w * counts).sum())
    lo, hi = np.percentile(reps, [5, 95])
    return float(d.mean()), float(lo), float(hi)


def main() -> None:
    global DATA, OUT, FITS
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    DATA, OUT = Path(a.data), Path(a.out)
    FITS = OUT / "fits"
    FITS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    train, st = load_npz(DATA / "train.npz")
    val, _ = load_npz(DATA / "val.npz", st)
    print(f"loaded: train {len(train.n_moves):,} positions / {len(train.phi1):,} leaves, "
          f"val {len(val.n_moves):,} / {len(val.phi1):,} ({time.time() - t0:.0f}s)", flush=True)
    np.savez(FITS / "standardiser.npz", psi_mean=st.psi_mean, psi_std=st.psi_std, phi_mean=st.phi_mean,
             phi_std=st.phi_std)
    g_tr, g_va = _Graph(train, N_BANDS), _Graph(val, N_BANDS)

    fits = {}
    fits["d0"] = get_fit("d0", train, g_tr)
    fits["d1"] = get_fit("d1", train, g_tr, init=fits["d0"])
    mix0 = fits["d1"]
    fits["mix"] = get_fit("mix", train, g_tr, init=DepthFit("mix", mix0.r, mix0.v, mix0.log_tau,
                                                            np.zeros(N_BANDS, np.float32), 0, 0))

    d0 = fits["d0"]
    fits["mixscale"] = get_fit("mixscale", train, g_tr, init=DepthFit("mixscale", d0.r, d0.v,
                                                                      np.full(N_BANDS, np.log(0.5), np.float32),
                                                                      np.zeros(N_BANDS, np.float32), 0, 0))
    res = {k: evaluate(f, val, N_BANDS, g_va) for k, f in fits.items()}
    print("fitting v1 baseline", flush=True)
    res["v1"] = v1_baseline(train.pos_id, val.pos_id, val.pos_id)

    games = np.array([p.rsplit("-", 1)[0] for p in val.pos_id])
    band = val.band
    rows, brows = [], []
    for k in ["v1", "d0", "d1", "mixscale", "mix"]:
        rows.append({"model": k, "nll": res[k]["nll"].mean(), "top1": res[k]["top1"].mean()})
        for b in range(N_BANDS):
            m = band == b
            brows.append({"model": k, "band": band_label(b), "nll": res[k]["nll"][m].mean(),
                          "top1": res[k]["top1"][m].mean()})
    metrics, by_band = pd.DataFrame(rows), pd.DataFrame(brows)

    # Gains (positive = better than the reference), overall and per band.
    comps = [("d0", "v1"), ("d1", "d0"), ("mixscale", "d0"), ("mix", "d0"), ("mix", "mixscale")]
    grow = []
    for new, ref in comps:
        mean, lo, hi = boot_diff(res[ref]["nll"], res[new]["nll"], games, rng)
        grow.append({"comparison": f"{new} vs {ref}", "band": "all", "gain": mean, "lo": lo, "hi": hi})
        for b in range(N_BANDS):
            m = band == b
            mean, lo, hi = boot_diff(res[ref]["nll"][m], res[new]["nll"][m], games[m], rng)
            grow.append({"comparison": f"{new} vs {ref}", "band": band_label(b), "gain": mean, "lo": lo, "hi": hi})
    gains = pd.DataFrame(grow)

    # Trend of the lookahead gain with rating (H8): slope of per-band gain on band index,
    # with a game bootstrap.
    def slope(gain_by_band):
        x = np.arange(N_BANDS)
        return np.polyfit(x, gain_by_band, 1)[0]

    _, gi = np.unique(games, return_inverse=True)
    G = gi.max() + 1
    d10 = res["d0"]["nll"] - res["d1"]["nll"]
    sl = []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[gi]
        sl.append(slope([np.sum(w[band == b] * d10[band == b]) / max(np.sum(w[band == b]), 1)
                         for b in range(N_BANDS)]))
    slope_est = slope([d10[band == b].mean() for b in range(N_BANDS)])
    slope_lo, slope_hi = np.percentile(sl, [5, 95])

    # Where the lookahead gain comes from: position type x rating group (exploratory).
    raw = np.load(DATA / "val.npz")
    o = np.argsort(raw["band"], kind="stable")
    tac, ph = raw["tactical"][o], raw["phase_idx"][o]
    assert (raw["pos_id"][o] == val.pos_id).all()
    srows = []
    for name, m in [("tactical", tac), ("quiet", ~tac), ("opening", ph == 0), ("middlegame", ph == 1),
                    ("endgame", ph == 2)]:
        for lo, hi, lab in [(0, 3, "1000-1599"), (3, N_BANDS, "1600-2399")]:
            mm = m & (band >= lo) & (band < hi)
            r = {"positions": name, "ratings": lab, "n": int(mm.sum())}
            for new, ref in [("d1", "d0"), ("mix", "mixscale")]:
                mean, lo_, hi_ = boot_diff(res[ref]["nll"][mm], res[new]["nll"][mm], games[mm], rng)
                r[f"{new} vs {ref}"] = f"{mean:+.4f} [{lo_:+.4f}, {hi_:+.4f}]"
            srows.append(r)
    strata = pd.DataFrame(srows)
    strata.to_csv(OUT / "strata.csv", index=False)

    # Parameters.
    params = pd.DataFrame({"band": [band_label(b) for b in range(N_BANDS)], "tau_d1": fits["d1"].tau,
                           "tau_mix": fits["mix"].tau, "depth1_share_mix": 1 - fits["mix"].pi0,
                           "scale_mixscale": fits["mixscale"].tau,
                           "scaled_share_mixscale": 1 - fits["mixscale"].pi0})
    wrows = []
    for k in ["d0", "d1", "mix"]:
        for i, name in enumerate(STATE_FEATURES):
            wrows.append({"model": k, "kind": "state", "feature": name, "mean": fits[k].v[:, i].mean(),
                          **{band_label(b): fits[k].v[b, i] for b in range(N_BANDS)}})
        for i, name in enumerate(MOVE_FEATURES):
            wrows.append({"model": k, "kind": "move", "feature": name, "mean": fits[k].r[:, i].mean(),
                          **{band_label(b): fits[k].r[b, i] for b in range(N_BANDS)}})
    weights = pd.DataFrame(wrows)

    metrics.to_csv(OUT / "metrics.csv", index=False)
    by_band.to_csv(OUT / "by_band.csv", index=False)
    gains.to_csv(OUT / "gains.csv", index=False)
    params.to_csv(OUT / "params.csv", index=False)
    weights.to_csv(OUT / "weights.csv", index=False)
    json.dump({"l2": L2, "maxiter": MAXITER, "n_boot": N_BOOT, "seed": SEED, "bands": N_BANDS,
               "weights": "per band, no phase split", "train_positions": int(len(train.n_moves)),
               "val_positions": int(len(val.n_moves)), "train_leaves": int(len(train.phi1)),
               "n_iter": {k: f.n_iter for k, f in fits.items()}}, open(OUT / "config.json", "w"), indent=1)

    # Figure: lookahead gain by band, and the depth-1 share.
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(N_BANDS)
    for k, (new, ref) in enumerate([("d1", "d0"), ("mix", "mixscale")]):
        gg = gains[(gains.comparison == f"{new} vs {ref}") & (gains.band != "all")]
        ax[0].errorbar(x + (k - 0.5) * 0.15, gg.gain, yerr=[gg.gain - gg.lo, gg.hi - gg.gain], fmt="o",
                       capsize=3, label=f"{new} − {ref}")
    ax[0].axhline(0, color="grey", lw=0.8)
    ax[0].set_xticks(x, [band_label(b) for b in x])
    ax[0].set_xlabel("rating band")
    ax[0].set_ylabel("validation NLL gain (nats)")
    ax[0].legend(frameon=False)
    ax[0].set_title("Gain from one reply of lookahead")
    ax[1].plot(x, params.depth1_share_mix, "o-", color="C1")
    ax[1].set_xticks(x, [band_label(b) for b in x])
    ax[1].set_ylim(0, 1)
    ax[1].set_xlabel("rating band")
    ax[1].set_ylabel("share of decisions")
    ax[1].set_title("Depth-1 share in the mixture")
    fig.tight_layout()
    fig.savefig(OUT / "lookahead_by_band.png", dpi=150)

    def md(df, fmt="{:.4f}"):
        cols = list(df.columns)
        out = ["| " + " | ".join(cols) + " |", "|" + " --- |" * len(cols)]
        for _, r in df.iterrows():
            out.append("| " + " | ".join(fmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
        return "\n".join(out)

    key = weights[(weights.feature.isin(["material", "swing", "threat", "mate_threat", "mated", "king_exposure",
                                         "center_control", "undeveloped", "is_check", "is_capture"]))]
    key = key.pivot(index="feature", columns="model", values="mean").reset_index()
    tab = by_band.pivot(index="band", columns="model", values="nll").reset_index()[["band", "v1", "d0", "d1", "mixscale", "mix"]]
    lines = [
        "# M9: lookahead (validation subsample)\n",
        f"Train {len(train.n_moves):,} positions ({len(train.phi1):,} reply positions), validation "
        f"{len(val.n_moves):,}. Weights per band. L2 = {L2}. Intervals: 90% game bootstrap.\n",
        "## Overall\n", md(metrics), "",
        "## Gains (nats, positive = the first model is better)\n", md(gains), "",
        f"Trend of the d1 − d0 gain with band (slope per band): {slope_est:+.4f} [{slope_lo:+.4f}, {slope_hi:+.4f}]\n",
        "## NLL by band\n", md(tab), "",
        "## Gain by position type and rating group (exploratory)\n", md(strata), "",
        "## Opponent temperature and depth-1 share\n", md(params, "{:.3f}"), "",
        "## Selected weights (standardised, mean over bands)\n", md(key, "{:+.3f}"), "",
        "Full weights: weights.csv. Figure: lookahead_by_band.png.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
