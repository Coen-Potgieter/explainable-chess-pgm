"""M7 analysis: model selection, style persistence (H5) and interpretation (H6).

Reads results/m7/grid.csv and the cached fits. Validation only. Writes
results/m7/summary.md, class_weights.csv, responsibilities.csv and figures.
"""

from __future__ import annotations

import sys
from itertools import permutations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_m7 import FITS, OUT, groups_of, load_fit, shuffled_groups  # noqa: E402

from ecp.dataset import PHASES, Standardizer, load  # noqa: E402
from ecp.explain import PHRASES  # noqa: E402
from ecp.mixture import chosen_class_logp, decision_nll, fit_alpha, loo_group_nll, mixed_membership_nll  # noqa: E402
from ecp.pgn_stream import N_BANDS, band_label  # noqa: E402

RNG = np.random.default_rng(0)


def group_boot_ci(diff: np.ndarray, groups: np.ndarray, n: int = 1000) -> tuple[float, float]:
    """90% CI of the mean of `diff`, resampling whole groups (player-games)."""
    _, g = np.unique(groups, return_inverse=True)
    sums, cnt = np.bincount(g, diff), np.bincount(g)
    G = len(sums)
    means = []
    for _ in range(n):
        s = RNG.integers(0, G, G)
        means.append(sums[s].sum() / cnt[s].sum())
    return float(np.percentile(means, 5)), float(np.percentile(means, 95))


def responsibilities(fit, lp, band) -> np.ndarray:
    a = np.log(fit.pi)[band] + lp
    r = np.exp(a - a.max(1, keepdims=True))
    return r / r.sum(1, keepdims=True)


def match_classes(A: np.ndarray, B: np.ndarray) -> tuple[tuple[int, ...], float]:
    """Best permutation of B's classes to match A's (by weight correlation). A, B: (K, ...)."""
    K = len(A)
    best, best_r = tuple(range(K)), -np.inf
    for perm in permutations(range(K)):
        r = np.mean([np.corrcoef(A[k].ravel(), B[perm[k]].ravel())[0, 1] for k in range(K)])
        if r > best_r:
            best, best_r = perm, r
    return best, float(best_r)


def main() -> None:
    grid = pd.read_csv(OUT / "grid.csv")
    train, val = load("train"), load("val")
    sc = Standardizer.fit(train.X)
    train.X = sc.transform(train.X)
    val.X = sc.transform(val.X)
    vb, vp = val.pos["band"].to_numpy(), val.pos["phase_idx"].to_numpy()
    vg, vg_ctrl = groups_of(val), shuffled_groups(val)
    tpx = float(grid.loc[grid["kind"] == "tpx", "nll_prior"].iloc[0])

    mix = grid[grid["kind"] != "tpx"].copy()
    agg = mix.groupby(["kind", "level", "K"]).agg(
        nll_prior=("nll_prior", "mean"), prior_seed_range=("nll_prior", lambda x: x.max() - x.min()),
        nll_loo=("nll_loo", "mean"), nll_ctrl=("nll_ctrl", "mean"), seeds=("seed", "count")).reset_index()
    agg["gain_vs_tpx"] = tpx - agg["nll_prior"]
    agg["persistence"] = agg["nll_ctrl"] - agg["nll_loo"]

    md = ["# M7 results: latent styles (validation split)\n",
          f"TPx reference (band × phase weights, no mixture): NLL {tpx:.4f}.\n",
          "- `nll_prior`: each move scored with the band's mixing weights (the honest per-move score).",
          "- `nll_loo`: each move scored after updating the class probabilities on the same player's *other* "
          "sampled moves in that game.",
          "- `nll_ctrl`: the same update, but on moves from a random other game of the same band.",
          "- `persistence` = nll_ctrl − nll_loo: the gain from knowing *this* player-game, net of any "
          "generic effect of conditioning.\n",
          agg.round(4).to_markdown(index=False), ""]

    # Models analysed in detail. Predictive selection would keep raising K (see table), so for
    # interpretation we fix the styles-only per-decision model at K = 4 (rating enters only
    # through the mix), and take the best group-level model by leave-one-out NLL.
    best = {}
    sub = mix[(mix["kind"] == "styles") & (mix["level"] == "decision") & (mix["K"] == 4)]
    if len(sub):
        best["decision"] = sub.loc[sub["nll_prior"].idxmin()]
    sub = mix[mix["level"] == "group"]
    if len(sub):
        best["group"] = sub.loc[sub["nll_loo"].idxmin()]
    for level, row in best.items():
        fit = load_fit(FITS / f"{row['kind']}_{level}_K{int(row['K'])}_s{int(row['seed'])}.npz")
        lp = chosen_class_logp(fit, val.X, val.seg, val.chosen_row, vb, vp)
        nll_p, nll_l, nll_c = decision_nll(fit, lp, vb), loo_group_nll(fit, lp, vb, vg), loo_group_nll(fit, lp, vb, vg_ctrl)
        md.append(f"\n## {level.capitalize()}-level model analysed: {row['kind']}, K = {int(row['K'])} (seed {int(row['seed'])})\n")
        lo, hi = group_boot_ci(nll_p - nll_l, vg)
        clo, chi = group_boot_ci(nll_c - nll_l, vg)
        md.append(f"- NLL prior {nll_p.mean():.4f}, LOO {nll_l.mean():.4f}, control {nll_c.mean():.4f}.")
        md.append(f"- Gain from the player's other moves: {(nll_p - nll_l).mean():+.4f} nats [90% CI {lo:+.4f}, {hi:+.4f}].")
        md.append(f"- Persistence (control − LOO): {(nll_c - nll_l).mean():+.4f} nats [90% CI {clo:+.4f}, {chi:+.4f}]. "
                  "Intervals resample whole player-games.")

        if level == "decision":
            # Mixed-membership persistence: α fitted on train, scored on validation.
            tb, tp = train.pos["band"].to_numpy(), train.pos["phase_idx"].to_numpy()
            lp_tr = chosen_class_logp(fit, train.X, train.seg, train.chosen_row, tb, tp)
            alpha, curve = fit_alpha(fit, lp_tr, tb, groups_of(train))
            pd.DataFrame(curve, columns=["alpha", "train_loo_nll"]).to_csv(OUT / "alpha_curve.csv", index=False)
            mm = mixed_membership_nll(fit, lp, vb, vg, alpha)
            mm_c = mixed_membership_nll(fit, lp, vb, vg_ctrl, alpha)
            lo, hi = group_boot_ci(nll_p - mm, vg)
            clo, chi = group_boot_ci(mm_c - mm, vg)
            md.append(f"- **Mixed-membership persistence** (θ_g ~ Dirichlet(α π_b) per player-game; α fitted on "
                      f"train by leave-one-out = {alpha:.3g}): validation NLL {mm.mean():.4f} vs {nll_p.mean():.4f} "
                      f"without it, gain {(nll_p - mm).mean():+.4f} [90% CI {lo:+.4f}, {hi:+.4f}]. Shuffled-group "
                      f"control {mm_c.mean():.4f}; persistence (control − real) {(mm_c - mm).mean():+.4f} "
                      f"[{clo:+.4f}, {chi:+.4f}].")
            n_other = np.bincount(np.unique(vg, return_inverse=True)[1])
            md.append(f"  Player-games in validation have {n_other.mean():.1f} sampled moves on average.")

        # Seed stability of the classes.
        others = mix[(mix["kind"] == row["kind"]) & (mix["level"] == level) & (mix["K"] == row["K"])
                     & (mix["seed"] != row["seed"])]
        W = fit.class_weights()  # (K, B, P, F)
        for _, o in others.iterrows():
            f2 = load_fit(FITS / f"{o['kind']}_{level}_K{int(o['K'])}_s{int(o['seed'])}.npz")
            perm, r = match_classes(W, f2.class_weights())
            md.append(f"- Stability vs seed {int(o['seed'])}: mean correlation of matched class weights {r:.3f}; "
                      f"mixing weights {np.round(f2.pi.mean(0)[list(perm)], 3).tolist()} vs "
                      f"{np.round(fit.pi.mean(0), 3).tolist()}.")

        # Mixing weights by band.
        pi = pd.DataFrame(fit.pi, columns=[f"class {k}" for k in range(fit.K)])
        pi.insert(0, "band", [band_label(b) for b in range(N_BANDS)])
        md.append("\nMixing weights π by band:\n\n" + pi.round(3).to_markdown(index=False))

        # Figure: mixing weights against rating.
        mids = [b * 200 + 1100 for b in range(N_BANDS)]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for k in range(fit.K):
            ax.plot(mids, fit.pi[:, k], marker="o", label=f"class {k}")
        ax.set_xlabel("rating band (midpoint)")
        ax.set_ylabel("mixing weight π")
        ax.set_ylim(0, None)
        ax.set_title(f"{level}-level {row['kind']} mixture, K = {fit.K}: style mix by rating")
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(OUT / f"mix_by_rating_{level}.png", dpi=150)
        plt.close(fig)

        # Class weights, averaged over bands (hybrid classes differ only by the shared offsets).
        cw = []
        for k in range(fit.K):
            for p, ph in enumerate(PHASES):
                for i, f in enumerate(val.features):
                    cw.append({"level": level, "class": k, "phase": ph, "feature": f, "w": float(W[k, :, p, i].mean())})
        cw = pd.DataFrame(cw)
        cw.to_csv(OUT / f"class_weights_{level}.csv", index=False)
        wide = cw.groupby(["feature", "class"])["w"].mean().unstack()
        spread = (wide.max(1) - wide.min(1)).sort_values(ascending=False)
        top = wide.loc[spread.index[:12]].round(2)
        top.insert(0, "phrase", [PHRASES[f] for f in top.index])
        md.append("\nFeatures whose weights differ most between classes (mean over bands and phases, "
                  "standardised units):\n\n" + top.to_markdown())

        # Who is in which class: responsibilities by clock, phase, tactical, band.
        r = responsibilities(fit, lp, vb) if level == "decision" else None
        if level == "group":
            _, g = np.unique(vg, return_inverse=True)
            tot = np.zeros((g.max() + 1, fit.K))
            np.add.at(tot, g, lp)
            a = np.log(fit.pi)[vb] + tot[g]
            r = np.exp(a - a.max(1, keepdims=True))
            r /= r.sum(1, keepdims=True)
        d = val.pos.assign(**{f"r{k}": r[:, k] for k in range(fit.K)})
        d["clock_quintile"] = pd.qcut(d["clock"], 5, labels=False)
        rows = []
        for col in ("clock_quintile", "phase", "tactical", "band"):
            t = d.groupby(col)[[f"r{k}" for k in range(fit.K)]].mean().reset_index().rename(columns={col: "value"})
            t.insert(0, "by", col)
            rows.append(t)
        resp = pd.concat(rows, ignore_index=True)
        resp.to_csv(OUT / f"responsibilities_{level}.csv", index=False)
        md.append("\nMean class responsibility (posterior class probability given the chosen move"
                  + (" and the player's other moves" if level == "group" else "") + "):\n\n"
                  + resp.round(3).to_markdown(index=False))
        if level == "group":
            ent = -(r * np.log(np.clip(r, 1e-12, 1))).sum(1).mean()
            md.append(f"\nMean entropy of the group-level class posterior: {ent:.3f} nats "
                      f"(max {np.log(fit.K):.3f}). Low entropy means the player-game's style is identifiable.")

        # Figure: class weights for the most different features.
        feats = list(spread.index[:12])
        fig, ax = plt.subplots(figsize=(8, 4.5))
        width = 0.8 / fit.K
        for k in range(fit.K):
            ax.barh(np.arange(len(feats)) + k * width, wide.loc[feats, k], height=width, label=f"class {k}")
        ax.set_yticks(np.arange(len(feats)) + 0.4 - width / 2, [PHRASES[f] for f in feats], fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("weight (standardised features)")
        ax.set_title(f"{level}-level {row['kind']} mixture, K = {fit.K}: class weights")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"class_weights_{level}.png", dpi=150)
        plt.close(fig)

    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
