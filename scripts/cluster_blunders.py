"""Do a player's blunders cluster within a game? (descriptive, non-test engine subsample)

For the 17,500 train + validation positions with Stockfish depth-10 scores for every move: is
the played move a blunder (Lichess's rule, as blunders_final.py)? Among players with >= 2
sampled positions in the same game, compare the blunder rate when another of their sampled
positions in that game was a blunder vs when none was, per band; pooled ratio with a 90%
interval resampling games. Not temporal (the other position may come before or after), and
positions in one game share difficulty, so this is an upper bound on "tilt".

Usage: python scripts/cluster_blunders.py
"""

import numpy as np
import pandas as pd

ev = pd.read_parquet("data/processed/engine/evals.parquet")
ev["w"] = 2 / (1 + np.exp(-0.00368208 * np.clip(ev.cp.astype(float), -1000, 1000))) - 1
best = ev.groupby("pos_id").w.max()
pos = pd.read_parquet("data/v3/old/processed/positions", columns=["pos_id", "game_id", "band", "mover", "played", "split"])
pos = pos[pos.pos_id.isin(best.index) & pos.split.isin(["train", "val"])]
pw = ev.set_index(["pos_id", "move"]).w
pos["drop"] = best.reindex(pos.pos_id).to_numpy() - pw.reindex(pd.MultiIndex.from_arrays([pos.pos_id, pos.played])).to_numpy()
pos = pos.dropna(subset=["drop"])
pos["bl"] = pos["drop"] >= 0.3
g = pos.groupby(["game_id", "mover"])
pos["n_grp"], pos["bl_grp"] = g.bl.transform("size"), g.bl.transform("sum")
o = pos[pos.n_grp >= 2].copy()
o["other_bl"] = (o.bl_grp - o.bl) > 0
rows = []
for b, d in o.groupby("band"):
    a, c = d[d.other_bl].bl.mean(), d[~d.other_bl].bl.mean()
    rows.append({"band": 1000 + 200 * b, "positions": len(d), "blunder %": 100 * d.bl.mean(),
                 "% if another blunder": 100 * a, "n": int(d.other_bl.sum()), "% if none": 100 * c, "ratio": a / c})
print(pd.DataFrame(rows).round(2).to_markdown(index=False))
rng = np.random.default_rng(0)
games = o.game_id.unique()
gi = o.game_id.map({x: i for i, x in enumerate(games)}).to_numpy()
r = []
for _ in range(500):
    w = np.bincount(rng.integers(len(games), size=len(games)), minlength=len(games))[gi]
    r.append(np.average(o.bl, weights=w * o.other_bl) / np.average(o.bl, weights=w * ~o.other_bl))
print(f"pooled ratio {o[o.other_bl].bl.mean() / o[~o.other_bl].bl.mean():.2f}, 90% {np.percentile(r, [5, 95]).round(2)}")
