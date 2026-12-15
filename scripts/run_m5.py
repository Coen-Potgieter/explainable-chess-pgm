"""M5: explanation analysis on the validation split.

Uses the hierarchical posterior from M3 (results/m3/posterior.npz).

1. Rating contrasts (weak band vs strong band): how often the most likely move differs,
   which features drive the difference, and how often the top driver is credible
   (90% interval excludes 0).
2. Stability of "why the predicted move beats the runner-up":
   (a) across posterior draws, and (b) across MLE refits on random 63% subsamples of training games.
3. Deletion test: removing the top-contributing feature's term should flip the predicted
   move far more often than removing a random non-zero term.
4. Worked examples, rendered as text.

Writes results/m5/.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import chess
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import PHASES, Standardizer, load  # noqa: E402
from ecp.explain import PHRASES, PositionView, rating_contrast, render_contrast  # noqa: E402
from ecp.pgn_stream import N_BANDS, band_label  # noqa: E402

OUT = Path("results/m5")
WEAK, STRONG = 1, 5  # 1200-1399 vs 2000-2199
P = len(PHASES)
RNG = np.random.default_rng(0)


def segments(d):
    starts = np.flatnonzero(np.r_[True, d.seg[1:] != d.seg[:-1]])
    ends = np.r_[starts[1:], len(d.seg)]
    return starts, ends


def top_two(u):
    order = np.argsort(-u)
    return order[0], order[1]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    post = np.load("results/m3/posterior.npz")
    W_draws = post["W_draws"]  # (S, B, P, F)
    W_mean = W_draws.mean(0)
    sc = json.load(open("results/m2/standardizer.json"))
    scaler = Standardizer(np.array(sc["mean"], dtype=np.float32), np.array(sc["std"], dtype=np.float32))

    val = load("val")
    val_raw = val.X.copy()
    val.X = scaler.transform(val.X)
    starts, ends = segments(val)
    phase = val.pos["phase_idx"].to_numpy()
    band = val.pos["band"].to_numpy()

    # ---------------- 1. rating contrasts
    n_diff, n_cred = 0, 0
    driver_counts: Counter = Counter()
    contrast_rows = []
    examples = []
    for i in range(val.n_pos):
        s, e = starts[i], ends[i]
        board = chess.Board(val.pos["fen"].iat[i])
        moves = [chess.Move.from_uci(m) for m in val.moves["move"].iloc[s:e]]
        view = PositionView(board, moves, val.X[s:e], int(phase[i]), raw=val_raw[s:e])
        con = rating_contrast(view, W_draws, WEAK, STRONG)
        if con is None:
            continue
        n_diff += 1
        t = con.terms[0]
        cred = t.credible
        n_cred += cred
        driver_counts[(t.feature, "more drawn to" if t.dw > 0 else "more put off by")] += 1
        contrast_rows.append({"pos_id": val.pos["pos_id"].iat[i], "phase": PHASES[phase[i]], "top_feature": t.feature,
                              "contribution": t.mean, "dw": t.dw, "dx": t.dx, "credible": cred})
        if cred and len(examples) < 400:
            examples.append((i, view, con))
    contrast = pd.DataFrame(contrast_rows)
    contrast.to_csv(OUT / "contrasts.csv", index=False)

    # ---------------- 2a. stability across posterior draws
    S = W_draws.shape[0]
    draw_idx = RNG.choice(S, size=min(100, S), replace=False)
    agree_post = []
    sample_pos = RNG.choice(val.n_pos, size=min(5000, val.n_pos), replace=False)
    for i in sample_pos:
        s, e = starts[i], ends[i]
        if e - s < 2:
            continue
        X = val.X[s:e]
        w = W_mean[band[i], phase[i]]
        a, c = top_two(X @ w)
        top_mean = np.argmax(np.abs(w * (X[a] - X[c])))
        Wd = W_draws[draw_idx, band[i], phase[i]]  # (D, F)
        tops = np.argmax(np.abs(Wd * (X[a] - X[c])), axis=1)
        agree_post.append((tops == top_mean).mean())

    # ---------------- 2b. stability across refits on game-level subsamples
    train = load("train")
    train.X = scaler.transform(train.X)
    games = train.pos["game_id"].unique()
    boot_W = []
    for bseed in range(5):
        rng = np.random.default_rng(100 + bseed)
        pick = pd.Series(rng.choice(games, size=len(games), replace=True)).value_counts()
        # Keep games drawn at least once by a bootstrap draw: a ~63% subsample of games.
        mask = train.pos["game_id"].isin(pick.index).to_numpy()
        sub = train.subset(mask)
        gs = (sub.pos["band"] * P + sub.pos["phase_idx"]).to_numpy()
        m = fit_clogit(sub.X, sub.seg, sub.chosen_row, gs, N_BANDS * P, sub.features, l2=1e-4)
        boot_W.append(m.W.reshape(N_BANDS, P, -1))
        print(f"  subsample refit {bseed} done", flush=True)
    boot_W = np.stack(boot_W)  # (R, B, P, F)
    agree_boot, spearman = [], []
    for i in sample_pos:
        s, e = starts[i], ends[i]
        if e - s < 2:
            continue
        X = val.X[s:e]
        w = W_mean[band[i], phase[i]]
        a, c = top_two(X @ w)
        dx = X[a] - X[c]
        base = w * dx
        tops = []
        for r in range(len(boot_W)):
            cr = boot_W[r, band[i], phase[i]] * dx
            tops.append(np.argmax(np.abs(cr)))
            rb = pd.Series(np.abs(cr)).rank().to_numpy()
            ra = pd.Series(np.abs(base)).rank().to_numpy()
            spearman.append(np.corrcoef(ra, rb)[0, 1])
        agree_boot.append(np.mean(np.array(tops) == np.argmax(np.abs(base))))

    # ---------------- 3. deletion test
    flip_top, flip_rand = [], []
    for i in sample_pos:
        s, e = starts[i], ends[i]
        if e - s < 2:
            continue
        X = val.X[s:e]
        w = W_mean[band[i], phase[i]]
        u = X @ w
        a, c = top_two(u)
        contrib = w * (X[a] - X[c])
        k_top = int(np.argmax(np.abs(contrib)))
        nz = np.flatnonzero(np.abs(contrib) > 1e-6)
        k_rand = int(RNG.choice(nz)) if len(nz) else k_top
        for k, store in ((k_top, flip_top), (k_rand, flip_rand)):
            w2 = w.copy()
            w2[k] = 0.0
            store.append(int(np.argmax(X @ w2) != a))

    # ---------------- 4. worked examples
    pick_examples = [examples[j] for j in RNG.choice(len(examples), size=min(8, len(examples)), replace=False)]
    with open(OUT / "examples.md", "w") as fh:
        fh.write(f"# Worked rating-contrast examples ({band_label(WEAK)} vs {band_label(STRONG)})\n\n")
        fh.write("Randomly drawn from validation positions where the two bands' most likely moves differ "
                 "and the top driver is credible. The move actually played is shown for reference. "
                 "Numbers are contributions to the strong band's extra preference, in utility units, "
                 "with 90% posterior intervals.\n\n")
        for i, view, con in pick_examples:
            played = chess.Move.from_uci(val.pos["played"].iat[i])
            fh.write(f"## {val.pos['pos_id'].iat[i]} ({PHASES[phase[i]]}, played by a "
                     f"{val.pos['mover_elo'].iat[i]}: {view.board.san(played)})\n\n")
            fh.write(f"FEN: `{view.board.fen()}`\n\n```\n{view.board.unicode(borders=False)}\n```\n\n")
            fh.write("```\n" + render_contrast(view, con, band_label(WEAK), band_label(STRONG)) + "\n```\n\n")

    drivers = pd.DataFrame(
        [{"feature": f, "strong_band_is": sg, "phrase": PHRASES[f], "count": n}
         for (f, sg), n in driver_counts.most_common()]
    )
    drivers["share"] = drivers["count"] / max(1, n_diff)
    drivers.to_csv(OUT / "contrast_drivers.csv", index=False)
    summary = {
        "positions": int(val.n_pos),
        "contrast_top_move_differs": n_diff,
        "contrast_share": n_diff / val.n_pos,
        "contrast_top_driver_credible_share": n_cred / max(1, n_diff),
        "stability_posterior_top_feature_agreement": float(np.mean(agree_post)),
        "stability_subsample_top_feature_agreement": float(np.mean(agree_boot)),
        "stability_subsample_spearman_mean": float(np.nanmean(spearman)),
        "deletion_flip_rate_top": float(np.mean(flip_top)),
        "deletion_flip_rate_random": float(np.mean(flip_rand)),
    }
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
    with open(OUT / "summary.md", "w") as fh:
        fh.write(f"# M5 results (validation split)\n\nContrast: {band_label(WEAK)} vs {band_label(STRONG)}.\n\n")
        fh.write("| Metric | Value |\n| --- | --- |\n")
        for k, v in summary.items():
            fh.write(f"| {k} | {v:.4f} |\n" if isinstance(v, float) else f"| {k} | {v} |\n")
        fh.write("\n## Most frequent top drivers of rating contrasts\n\n"
                 "The single largest term behind each contrast: the feature, and whether the stronger band is "
                 "more drawn to or more put off by it than the weaker band.\n\n")
        fh.write(drivers.head(15).round(4).to_markdown(index=False))
        fh.write("\n\nSee `examples.md` for worked examples.\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
