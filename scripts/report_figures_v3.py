"""Figures for the v3 part of the report (docs/report/figures/v3_*.png).

Sources: data/v3/fits/r2f_v3f_six.npz (the official v3f posterior), results/v3/final_full_test.md
(test-split NLL by band and B's fitted depth shares) and results/v3/elo.csv (Elo of the final bots).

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
        ax.set_title(label, fontsize=9)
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
    nll = md_table(path, "## NLL by band (weighted)").set_index("model")
    base = nll.loc["official v3f (hierarchical, six cells, full train)", [str(b) for b in BANDS]].astype(float)
    final = nll.loc["fixed: official v3f + B", [str(b) for b in BANDS]].astype(float)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    x = np.arange(len(BANDS))
    bottom = np.zeros(len(BANDS))
    colours = ["#c9d0ce", "#a9c4d6", "#6593b8", "#2f5d8a"]
    for k, lab in enumerate(["no lookahead", "1 move ahead", "2 moves ahead", "3 moves ahead"]):
        ax[0].bar(x, shares[:, k], bottom=bottom, color=colours[k], label=lab, width=0.7)
        bottom += shares[:, k]
    ax[0].set_xticks(x, [str(b) for b in BANDS])
    ax[0].set_ylabel("share of decisions")
    ax[0].set_title("Fitted depth mix of the final model", fontsize=10)
    ax[0].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax[1].bar(x, np.asarray(base) - np.asarray(final), color="#2f5d8a", width=0.6)
    ax[1].set_xticks(x, [str(b) for b in BANDS])
    ax[1].set_ylabel("NLL gain (nats per move)")
    ax[1].set_title("Gain from lookahead on the test split", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "v3_depth_mix.png", dpi=150)
    plt.close(fig)


def elo() -> None:
    e = pd.read_csv("results/v3/elo.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.array(BANDS)
    styles = [("v3f + B (final)", "top move", "C0", "o-", "final, most likely move"),
              ("v3f + B (final)", "top-3", "C2", "s-", "final, top 3 (demo default)"),
              ("v3f + B (final)", "sampling", "C1", "^-", "final, sampling"),
              ("v3f", "top move", "C0", "o--", "v3f alone, most likely move"),
              ("v3f", "sampling", "C1", "^--", "v3f alone, sampling")]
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
