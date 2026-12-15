"""M10 (part 1): principles + depth-k calculation features (design.md §3.5, H10–H12).

On the Stockfish-scored subsample (train 1,500 and validation 1,000 positions per band),
fit per band

    v1:      U = w_b · x                                   (34 principle/tactical features)
    calc_k:  U = w_b · x + c_b · loss_k + d_b · blunder_k   (Stockfish at depth k)

and report validation NLL, top-1, and the expected blunder rate of a bot sampling from each
model (blunder = loses ≥ 300 cp by depth 10), against the human rate.

Requires data/processed/engine/evals.parquet (depth 10) and evals_d{1,2,4,6}.parquet
(scripts/engine_evals.py --reuse train val --depth k --out-name evals_dk.parquet).
Writes results/m10/{summary.md, metrics.csv, blunders.csv, calc_weights.csv, *.png};
fitted weights for the game bots go to results/m10/fits/ (git-ignored).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import ChoiceData, Standardizer, load  # noqa: E402
from ecp.metrics import log_softmax_np, per_position_metrics  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402

ENGINE = Path("data/processed/engine")
OUT = Path("results/m10")
DEPTHS = [1, 2, 4, 6, 10]
L2 = 1e-4
LOSS_CLIP = 15.0
BLUNDER = 3.0
N_BOOT = 1000
SEED = 0


def evals_path(k: int) -> Path:
    return ENGINE / ("evals.parquet" if k == 10 else f"evals_d{k}.parquet")


def calc_features(d: ChoiceData, k: int) -> np.ndarray:
    """(n_rows, 2): pawns lost vs the best move at depth k (clipped), and loss >= 3."""
    ev = pd.read_parquet(evals_path(k)).set_index(["pos_id", "move"])["cp_loss"]
    loss = ev.reindex(pd.MultiIndex.from_frame(d.moves)).to_numpy(float) / 100.0
    loss = np.clip(loss, 0, LOSS_CLIP)
    return np.stack([loss, (loss >= BLUNDER).astype(float)], 1)


def scored(d: ChoiceData) -> ChoiceData:
    """Keep positions with a Stockfish score for every legal move at every depth."""
    ok = np.ones(d.n_pos, bool)
    for k in DEPTHS:
        ev = pd.read_parquet(evals_path(k), columns=["pos_id", "move"])
        have = pd.Series(True, index=pd.MultiIndex.from_frame(ev)).reindex(pd.MultiIndex.from_frame(d.moves))
        missing = np.flatnonzero(have.isna().to_numpy())
        ok[np.unique(d.seg[missing])] = False
    return d.subset(ok)


def boot_gain(a, b, games, rng):
    _, gi = np.unique(games, return_inverse=True)
    dd = a - b
    sums, cnt = np.bincount(gi, dd), np.bincount(gi)
    G = len(sums)
    reps = [(w * sums).sum() / (w * cnt).sum() for w in
            (np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(N_BOOT))]
    lo, hi = np.percentile(reps, [5, 95])
    return dd.mean(), lo, hi


def main() -> None:
    (OUT / "fits").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    ids = set(pd.read_parquet(ENGINE / "evals.parquet", columns=["pos_id"])["pos_id"])
    data = {}
    for split in ("train", "val"):
        d = load(split)
        d = d.subset(d.pos["pos_id"].isin(ids).to_numpy())
        data[split] = scored(d)
    tr, va = data["train"], data["val"]
    print(f"train {tr.n_pos:,} positions, val {va.n_pos:,}", flush=True)

    blunder10 = {s: calc_features(data[s], 10)[:, 1].astype(bool) for s in data}
    loss10_va = calc_features(va, 10)[:, 0]
    band_tr, band_va = tr.pos["band"].to_numpy(), va.pos["band"].to_numpy()
    games = va.pos["game_id"].to_numpy()

    models = {"v1": None} | {f"calc_{k}": k for k in DEPTHS}
    res, weights = {}, []
    for name, k in models.items():
        Xtr, Xva, feats = tr.X, va.X, list(tr.features)
        if k is not None:
            Xtr = np.hstack([Xtr, calc_features(tr, k)])
            Xva = np.hstack([Xva, calc_features(va, k)])
            feats = feats + [f"loss_d{k}", f"blunder_d{k}"]
        sc = Standardizer.fit(Xtr)
        m = fit_clogit(sc.transform(Xtr), tr.seg, tr.chosen_row, band_tr, N_BANDS, feats, l2=L2)
        u = m.utilities(sc.transform(Xva), band_va[va.seg])
        r = per_position_metrics(u, va.seg, va.chosen_row)
        p = np.exp(log_softmax_np(u, va.seg, va.n_pos))
        mass = np.bincount(va.seg, p * blunder10["val"], minlength=va.n_pos)
        res[name] = {"nll": r["nll"].to_numpy(), "top1": r["top1"].to_numpy(), "mass": mass,
                     "mistake": np.bincount(va.seg, p * (loss10_va >= 1.0), minlength=va.n_pos),
                     "cpl": 100 * np.bincount(va.seg, p * loss10_va, minlength=va.n_pos)}
        np.savez(OUT / "fits" / f"{name}.npz", W=m.W, mean=sc.mean, std=sc.std, features=np.array(feats))
        if k is not None:
            for b in range(N_BANDS):
                weights.append({"depth": k, "band": BAND_EDGES[b],
                                "per_pawn_lost": m.W[b, -2] / sc.std[-2],
                                "blunder_indicator": m.W[b, -1] / sc.std[-1]})
        print(f"  {name}: val NLL {r['nll'].mean():.4f}, top-1 {r['top1'].mean():.3f}", flush=True)

    human = blunder10["val"][va.chosen_row]
    mrows, brows = [], []
    for name in models:
        g = boot_gain(res["v1"]["nll"], res[name]["nll"], games, rng) if name != "v1" else (0, 0, 0)
        mrows.append({"model": name, "nll": res[name]["nll"].mean(), "top1": res[name]["top1"].mean(),
                      "gain_vs_v1": g[0], "lo": g[1], "hi": g[2]})
    for b in range(N_BANDS):
        m = band_va == b
        row = {"band": BAND_EDGES[b], "human": human[m].mean()}
        for name in models:
            row[name] = res[name]["mass"][m].mean()
        brows.append(row)
    deep = []
    for b in range(N_BANDS):
        m = band_va == b
        g = boot_gain(res["calc_2"]["nll"][m], res["calc_10"]["nll"][m], games[m], rng)
        deep.append({"band": BAND_EDGES[b], "gain_d10_vs_d2": g[0], "lo": g[1], "hi": g[2]})
    deep = pd.DataFrame(deep)
    deep.to_csv(OUT / "deep_gain.csv", index=False)
    qrows = []
    for b in range(N_BANDS):
        m = band_va == b
        r = {"band": BAND_EDGES[b], "human ≥1 pawn": (loss10_va[va.chosen_row][m] >= 1).mean(),
             "v1 ≥1 pawn": res["v1"]["mistake"][m].mean(), "calc_10 ≥1 pawn": res["calc_10"]["mistake"][m].mean(),
             "human cp loss": 100 * loss10_va[va.chosen_row][m].mean(), "v1 cp loss": res["v1"]["cpl"][m].mean(),
             "calc_10 cp loss": res["calc_10"]["cpl"][m].mean()}
        qrows.append(r)
    quality = pd.DataFrame(qrows)
    quality.to_csv(OUT / "move_quality.csv", index=False)
    nll_band = pd.DataFrame([{"band": BAND_EDGES[b], **{n: res[n]["nll"][band_va == b].mean() for n in models}}
                             for b in range(N_BANDS)])
    metrics, blunders, cw = pd.DataFrame(mrows), pd.DataFrame(brows), pd.DataFrame(weights)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    blunders.to_csv(OUT / "blunders.csv", index=False)
    nll_band.to_csv(OUT / "nll_by_band.csv", index=False)
    cw.to_csv(OUT / "calc_weights.csv", index=False)
    json.dump({"depths": DEPTHS, "l2": L2, "loss_clip": LOSS_CLIP, "blunder_pawns": BLUNDER, "seed": SEED,
               "train_positions": tr.n_pos, "val_positions": va.n_pos, "weights": "per band"},
              open(OUT / "config.json", "w"), indent=1)

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    x = np.arange(N_BANDS)
    ax[0].plot(x, 100 * blunders["human"], "k-o", label="humans")
    for name, c in zip(models, ["C7", "C0", "C1", "C2", "C3", "C4"]):
        ax[0].plot(x, 100 * blunders[name], "--o", color=c, ms=4, label=name)
    ax[0].set_xticks(x, blunders["band"])
    ax[0].set_ylabel("% of moves losing ≥ 3 pawns (depth 10)")
    ax[0].set_xlabel("rating band")
    ax[0].set_ylim(0, None)
    ax[0].legend(frameon=False, fontsize=7, ncol=2)
    ax[0].set_title("Blunder rate: humans vs model bots")
    for k, c in zip(DEPTHS, ["C0", "C1", "C2", "C3", "C4"]):
        w = cw[cw.depth == k]
        ax[1].plot(x, -w["per_pawn_lost"], "-o", color=c, ms=4, label=f"depth {k}")
    ax[1].set_xticks(x, blunders["band"])
    ax[1].set_xlabel("rating band")
    ax[1].set_ylabel("aversion per pawn lost (−weight)")
    ax[1].legend(frameon=False, fontsize=7)
    ax[1].set_title("Aversion to material lost, by search depth")
    fig.tight_layout()
    fig.savefig(OUT / "calculation.png", dpi=150)

    def md(df, fmt):
        cols = list(df.columns)
        out = ["| " + " | ".join(map(str, cols)) + " |", "|" + " --- |" * len(cols)]
        for _, r in df.iterrows():
            out.append("| " + " | ".join(fmt(c, v) for c, v in r.items()) + " |")
        return "\n".join(out)

    num = lambda c, v: v if isinstance(v, str) else str(int(v)) if c in ("band", "depth") else f"{v:.4f}"  # noqa: E731
    pct = lambda c, v: str(int(v)) if c == "band" else f"{100 * v:.1f}%"  # noqa: E731
    lines = ["# M10: principles + calculation at depth k (validation)\n",
             f"Train {tr.n_pos:,} and validation {va.n_pos:,} Stockfish-scored positions. Weights per band. "
             "Gains: 90% game bootstrap.\n",
             "## Overall\n", md(metrics, num), "",
             "## NLL by band\n", md(nll_band, num), "",
             "## Does deeper calculation (depth 10 vs 2) describe a band better?\n", md(deep, num), "",
             "## Blunder rate (≥ 300 cp at depth 10): humans vs a bot sampling from each model\n",
             md(blunders, pct), "",
             "## Smaller mistakes: share of moves losing ≥ 1 pawn, and mean loss in centipawns (depth 10)\n",
             md(quality, lambda c, v: str(int(v)) if c == "band" else f"{100 * v:.1f}%" if "pawn" in c
                else f"{v:.0f}"), "",
             "## Calculation weights (per pawn lost, and for a ≥ 3 pawn loss), unstandardised\n",
             md(cw.pivot(index="band", columns="depth", values="per_pawn_lost").reset_index(), num), "",
             "Figure: calculation.png."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
