"""Figures for the v3 part of the report (docs/report/figures/v3_*.png).

Sources: data/v3/fits/r2f_v3f_six.npz (the official v3f posterior), results/v3/final_full_test.md
(B's fitted depth shares), data/v3/final/metrics_full_test.parquet with the test positions (gain by band,
with 90% intervals resampling games) and results/v3/elo.csv (Elo of the final bots).

Usage: python scripts/report_figures_v3.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("docs/report/figures")
BANDS = [1000, 1200, 1400, 1600, 1800, 2000, 2200]
CELLS = ["opening", "middlegame (queens on)", "middlegame (queens off)", "endgame (queens on)",
         "rook endgame", "minor-piece endgame"]


def md_table(path: Path, heading: str) -> pd.DataFrame:
    """The first Markdown table after `heading` in a results file."""
    text = path.read_text().split(heading, 1)[1]
    lines = [ln for ln in text.splitlines() if ln.startswith("|")]
    rows = []
    for ln in lines:
        if set(ln.replace("|", "").strip()) <= set(":- "):
            continue
        rows.append([c.strip() for c in ln.strip("|").split("|")])
        if len(rows) > 1 and not text.split(ln, 1)[1].lstrip().startswith("|"):
            break
    return pd.DataFrame(rows[1:], columns=rows[0])


def weights() -> None:
    z = np.load("data/v3/fits/r2f_v3f_six.npz")
    feats = list(z["features"])
    W = z["W_draws"]  # (S, bands, cells, F), per standard deviation of each feature
    show = [("s_material", "material"), ("s_swing", "nothing left to capture (swing)"), ("s_threat", "own threats"),
            ("m_pop_band", "popularity at own rating (opening only)"), ("s_mobility", "own mobility"),
            ("s_center_control", "centre control"), ("s_king_shield", "king pawn cover"), ("s_passed", "passed pawns")]
    cells = [(0, "opening"), (1, "middlegame, queens on"), (4, "rook endgame")]
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6), sharex=True)
    x = np.arange(len(BANDS))
    for ax, (f, label) in zip(axes.flat, show):
        i = feats.index(f)
        for k, (c, cname) in enumerate(cells):
            if f == "m_pop_band" and c != 0:
                continue  # popularity exists only in the first 16 plies: elsewhere the weight is prior only
            w = W[:, :, c, i]
            med, lo, hi = np.median(w, 0), np.percentile(w, 5, 0), np.percentile(w, 95, 0)
            ax.plot(x + (k - 1) * 0.12, med, "o-", ms=3, lw=1.2, color=f"C{k}", label=cname)
            ax.vlines(x + (k - 1) * 0.12, lo, hi, color=f"C{k}", lw=0.8)
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title(f"{label}\n({f})", fontsize=8)
        ax.set_xticks(x, [str(b) for b in BANDS], fontsize=7, rotation=45)
        ax.tick_params(axis="y", labelsize=7)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.supylabel("weight per standard deviation", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "v3_weights.png", dpi=150)
    plt.close(fig)


def depth_mix_and_gain() -> None:
    path = Path("results/v3/final_full_test.md")
    p = md_table(path, "## Fitted parameters by band")
    p = p[p["model"] == "fixed: official v3f + B"]
    shares = p[["no lookahead", "depth 1", "depth 2", "depth 3"]].astype(float).to_numpy()
    gain, lo, hi = gain_by_band()
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    x = np.arange(len(BANDS))
    bottom = np.zeros(len(BANDS))
    colours = ["#c9d0ce", "#a9c4d6", "#6593b8", "#2f5d8a"]
    for k, lab in enumerate(["no lookahead", "1 ply ahead", "2 plies ahead", "3 plies ahead"]):
        ax[0].bar(x, shares[:, k], bottom=bottom, color=colours[k], label=lab, width=0.7)
        bottom += shares[:, k]
    ax[0].set_xticks(x, [str(b) for b in BANDS])
    ax[0].set_ylabel("weight of each depth")
    ax[0].set_title("Fitted depth weights of the final model", fontsize=10)
    ax[0].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax[1].bar(x, gain, color="#2f5d8a", width=0.6)
    ax[1].errorbar(x, gain, yerr=[gain - lo, hi - gain], fmt="none", color="black", lw=0.8, capsize=2)
    ax[1].set_xticks(x, [str(b) for b in BANDS])
    ax[1].set_ylabel("NLL gain (nats per move)")
    ax[1].set_title("Gain from lookahead on the test split", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "v3_depth_mix.png", dpi=150)
    plt.close(fig)


def gain_by_band() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Test-split NLL gain of the final model over the official v3f model per band, weighted, with 90%
    intervals resampling games."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from ecp.v3data import cluster_boot, weighted_mean
    pos = pd.read_parquet("data/v3/processed/positions", columns=["pos_id", "game_id", "split", "band", "w"])
    pos = pos[pos.split == "test"]
    m = pd.read_parquet("data/v3/final/metrics_full_test.parquet").set_index("pos_id").loc[pos.pos_id]
    diff = (m["official v3f (hierarchical, six cells, full train) | nll"] - m["fixed: official v3f + B | nll"]).to_numpy()
    band, w, g = pos.band.to_numpy(), pos.w.to_numpy(), pos.game_id.to_numpy()
    out = [(weighted_mean(diff[band == b], w[band == b]), *cluster_boot(diff[band == b], g[band == b], w[band == b]))
           for b in range(len(BANDS))]
    return tuple(np.array(c) for c in zip(*out))


def elo() -> None:
    e = pd.read_csv("results/v3/elo.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.array(BANDS)
    styles = [("v3f + B (final)", "top move", "C0", "o-", "final, most likely move"),
              ("v3f + B (final)", "top-3", "C2", "s-", "final, top 3 (demo default)"),
              ("v3f + B (final)", "sampling", "C1", "^-", "final, sampling"),
              ("v3f", "top move", "C0", "o--", "principles alone, most likely move"),
              ("v3f", "sampling", "C1", "^--", "principles alone, sampling")]
    for model, mode, c, st, lab in styles:
        d = e[(e.model == model) & (e["mode"] == mode)].sort_values("band")
        ax.errorbar(d.band, d.elo, yerr=[d.elo - d.lo, d.hi - d.elo], fmt=st, color=c, ms=4, lw=1.2,
                    capsize=2, label=lab, alpha=0.9 if model != "v3f" else 0.6)
    ax.plot(x, x + 100, ":", color="grey", lw=1, label="imitated rating (band centre)")
    for r, name in [(1533, "Maia 1100"), (1617, "Maia 1500"), (1727, "Maia 1900")]:
        ax.axhline(r, color="grey", lw=0.5, alpha=0.5)
        ax.text(2290, r, name, fontsize=6, va="center", color="grey")
    ax.set_xlabel("rating band the bot imitates")
    ax.set_ylabel("Lichess rapid Elo")
    ax.set_xticks(x)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "v3_elo.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    weights()
    depth_mix_and_gain()
    elo()
    print("wrote", sorted(p.name for p in OUT.glob("v3_*.png")))
