"""Lichess-scale Elo for the M10 bots, anchored on Maia's Lichess bots.

M10 rated the bots against Stockfish's UCI_Elo levels, which are calibrated against engine
rating lists at a different time control, so those Elos are nominal. Maia's Lichess bots
(maia1 = Maia-1 1100, maia5 = 1500, maia9 = 1900) have Lichess ratings from hundreds of
thousands of games against humans. They play their top policy move with one node, and
neither they nor our bots search, so time control doesn't matter when we replay them.

`play` has every M10 bot play each Maia net (and each Stockfish level play each Maia net),
appending to results/maia/games.csv. `rate` fits one Bradley-Terry model over these games
plus results/m10/games.csv with the Maia nets fixed at their Lichess ratings and everything
else, Stockfish levels included, free. Primary scale: Lichess rapid (our data are mostly
10+0 rapid); blitz and classical anchors are reported as a sensitivity check.

Usage:
    python scripts/play_maia.py play [--workers 6]
    python scripts/play_maia.py rate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.pgn_stream import BAND_EDGES  # noqa: E402
from play_m10 import GAMES as M10_GAMES  # noqa: E402
from play_m10 import fit_ratings, play_game  # noqa: E402

OUT = Path("results/maia")
GAMES = OUT / "games.csv"
# Lichess ratings of Maia's bots, fetched from https://lichess.org/api/user/{maia1,maia5,maia9}
# on 2026-12-22 (games in brackets; all with RD 45).
LICHESS = {
    "date": "2026-12-22",
    "maia1100": {"bot": "maia1", "rapid": 1533, "blitz": 1396, "classical": 1608, "rapid_games": 693220},
    "maia1500": {"bot": "maia5", "rapid": 1617, "blitz": 1436, "classical": 1709, "rapid_games": 249905},
    "maia1900": {"bot": "maia9", "rapid": 1727, "blitz": 1571, "classical": 1826, "rapid_games": 233567},
}
MAIA = ["maia1100", "maia1500", "maia1900"]


def play(args) -> None:
    m10 = pd.read_csv(M10_GAMES)
    players = sorted(set(m10.white) | set(m10.black))
    bots = [p for p in players if "@" in p]
    sfs = [p for p in players if p.startswith("sf")]
    tasks = []
    for b in bots + sfs:
        n = args.games if b in bots else args.sf_games
        for a in MAIA:
            tasks += [(b, a, i) if i % 2 == 0 else (a, b, i) for i in range(n)]
    done = set()
    if GAMES.exists():
        g = pd.read_csv(GAMES)
        done = set(zip(g.white, g.black, g.game))
    tasks = [t for t in tasks if t not in done]
    tasks.sort(key=lambda t: -sum("calc_10" in p or "calc_6" in p for p in t[:2]))  # slow games first
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(tasks)} games to play", file=sys.stderr, flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(play_game, tasks), 1):
            pd.DataFrame([r]).to_csv(GAMES, mode="a", header=not GAMES.exists(), index=False)
            if k % 50 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} games, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)


def _score(g: pd.DataFrame, p: str, opp_prefix: str | None = None) -> tuple[float, int]:
    mine = g[(g.white == p) | (g.black == p)]
    if opp_prefix:
        opp = np.where(mine.white == p, mine.black, mine.white)
        mine = mine[pd.Series(opp, index=mine.index).str.startswith(opp_prefix)]
    pts = np.where(mine.white == p, mine.score_white, 1 - mine.score_white)
    return (float(pts.mean()) if len(pts) else float("nan")), len(pts)


def rate(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = pd.concat([pd.read_csv(M10_GAMES), pd.read_csv(GAMES)], ignore_index=True)
    fits = {}
    for pool in ["rapid", "blitz", "classical"]:
        anchors = {m: float(LICHESS[m][pool]) for m in MAIA}
        fits[pool] = fit_ratings(g, anchors)
    anchors = {m: float(LICHESS[m]["rapid"]) for m in MAIA}
    rng = np.random.default_rng(0)
    boots = [fit_ratings(g.iloc[rng.integers(0, len(g), len(g))], anchors) for _ in range(args.boot)]
    m10 = pd.read_csv("results/m10/elo.csv")

    rows = []
    for p, r in fits["rapid"].items():
        bs = [b[p] for b in boots if p in b]
        lo, hi = np.percentile(bs, [5, 95])
        sc, n = _score(g, p)
        sm, nm = _score(g, p, "maia")
        row = {"player": p, "lichess_rapid": r, "lo": lo, "hi": hi, "blitz_anchored": fits["blitz"][p],
               "classical_anchored": fits["classical"][p], "games": n, "score": sc, "score_vs_maia": sm,
               "games_vs_maia": nm}
        if "@" in p:
            model, band = p.split("@")
            row.update(model=model, band=BAND_EDGES[int(band)])
            row["m10_elo"] = float(m10[(m10.model == model) & (m10.band == BAND_EDGES[int(band)])].elo.iloc[0])
        else:
            row.update(model="stockfish", band=np.nan, m10_elo=float(p[2:]))
        rows.append(row)
    df = pd.DataFrame(rows)
    bots = df[df.model != "stockfish"].copy()
    order = ["v1"] + sorted([m for m in bots.model.unique() if m.startswith("calc_")], key=lambda x: int(x[5:]))
    bots["model"] = pd.Categorical(bots.model, order)
    bots = bots.sort_values(["model", "band"])
    sf = df[df.model == "stockfish"].sort_values("m10_elo")
    pd.concat([bots, sf]).to_csv(OUT / "elo.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, m in enumerate(order):
        d = bots[bots.model == m]
        ax.errorbar(d.band + (i - len(order) / 2) * 12, d.lichess_rapid,
                    yerr=[d.lichess_rapid - d.lo, d.hi - d.lichess_rapid], fmt="-o", ms=4, capsize=2, label=m)
    ax.plot([900, 2400], [900, 2400], color="grey", lw=0.8, ls=":", label="Elo = band")
    ax.set_xlim(900, 2300)
    ax.set_xlabel("rating band the bot imitates")
    ax.set_ylabel("Elo (Lichess rapid, anchored on Maia bots)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Playing strength of the model bots on the Lichess scale")
    fig.tight_layout()
    fig.savefig(OUT / "elo.png", dpi=150)

    def fmt(r):
        return (f"| {r.model} | {'' if pd.isna(r.band) else int(r.band)} | {r.lichess_rapid:.0f} | "
                f"[{r.lo:.0f}, {r.hi:.0f}] | {r.blitz_anchored:.0f} | {r.classical_anchored:.0f} | "
                f"{r.m10_elo:.0f} | {r.games_vs_maia} | {r.score_vs_maia:.2f} |")

    head = ["| model | band | Lichess rapid | 90% interval | blitz-anchored | classical-anchored | "
            "M10 (Stockfish scale) | games vs Maia | score vs Maia |", "| --- " * 9 + "|"]
    lines = ["# Bot strength on the Lichess scale (anchored on Maia)\n",
             f"{len(g):,} games: the 1,080 M10 games plus {len(pd.read_csv(GAMES)):,} against Maia-1 nets "
             "(lc0 0.32.1, one node, top policy move). Joint Bradley-Terry MLE on the Elo scale with the Maia "
             "nets fixed at the Lichess ratings of Maia's bots (fetched " + LICHESS["date"] + "): "
             + ", ".join(f"{m} = {LICHESS[m]['bot']} {LICHESS[m]['rapid']} rapid" for m in MAIA)
             + ". Everything else is free, including the Stockfish levels. Weak N(1500, 1000²) prior; 90% "
             f"bootstrap over games ({args.boot} resamples). Blitz- and classical-anchored columns refit with "
             "those ratings as anchors.\n",
             "## Bots\n", *head, *[fmt(r) for r in bots.itertuples()], "",
             "## Stockfish levels (nominal UCI_Elo at 0.1 s per move) on the Lichess scale\n", *head,
             *[fmt(r) for r in sf.itertuples()], "",
             "Caveats: Maia's bots' ratings come from games against humans who chose to play a bot; we assume "
             "the bots play the one-node top policy move as replayed here. The anchors span only "
             f"{LICHESS['maia1100']['rapid']}–{LICHESS['maia1900']['rapid']}, so ratings far outside that "
             "range are extrapolated through the Elo model.", "", "Figure: elo.png."]
    (OUT / "elo.md").write_text("\n".join(lines) + "\n")
    (OUT / "config.json").write_text(json.dumps({"lichess": LICHESS, "maia_games": len(pd.read_csv(GAMES)),
                                                 "boot": args.boot}, indent=1))
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--games", type=int, default=10, help="games per bot-Maia pairing")
    p.add_argument("--sf-games", type=int, default=10, help="games per Stockfish-Maia pairing")
    p.add_argument("--workers", type=int, default=6)
    r = sub.add_parser("rate")
    r.add_argument("--boot", type=int, default=200)
    args = ap.parse_args()
    play(args) if args.cmd == "play" else rate(args)


if __name__ == "__main__":
    main()
