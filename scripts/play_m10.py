"""M10 (part 2): how strong are the model bots? Rated games against Stockfish anchors (H13).

A bot = one fitted model from run_m10.py (v1, or v1 + calculation at depth k) at one rating
band. On each move it computes the features of every legal move (and, for calc_k, the
Stockfish depth-k loss of every move), then *samples* a move from the softmax, as a human
of that band would according to the model. Anchors are Stockfish with UCI_LimitStrength at
a nominal Elo (Stockfish calibrates UCI_Elo to CCRL-style ratings at 60+0.6 s; we use 0.1 s
per move, so anchor ratings are nominal).

Stockfish's UCI_Elo cannot go below 1320, and the weakest bots lose every game to it, so
bots also play each other (round robin). Ratings are a joint Bradley-Terry fit over all
games with the Stockfish anchors fixed, so weak bots are placed through the strong ones.

Usage:
    python scripts/play_m10.py play --bands 0 3 6 --models v1 calc_1 calc_2 calc_4 calc_10 \\
        --anchors 1320 1600 2000 --anchor-games 10 --bot-games 6
    python scripts/play_m10.py rate

`play` appends to results/m10/games.csv (one row per game; resumable).
`rate` writes results/m10/elo.md, elo.csv and elo.png.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.features import FEATURES, move_features, position_context  # noqa: E402
from ecp.pgn_stream import BAND_EDGES  # noqa: E402

OUT = Path("results/m10")
GAMES = OUT / "games.csv"
MAX_PLIES = 300
ANCHOR_TIME = 0.1
LOSS_CLIP, BLUNDER = 15.0, 3.0

_engines: dict[str, chess.engine.SimpleEngine] = {}


def _engine(role: str) -> chess.engine.SimpleEngine:
    if role not in _engines:
        e = chess.engine.SimpleEngine.popen_uci("stockfish")
        e.configure({"Threads": 1, "Hash": 16})
        _engines[role] = e
    return _engines[role]


class Bot:
    def __init__(self, model: str, band: int, seed: int, top: bool = False):
        z = np.load(OUT / "fits" / f"{model}.npz")
        self.top = top  # play the most likely move instead of sampling (as Maia's bots do)
        self.W, self.mean, self.std = z["W"][band], z["mean"], z["std"]
        self.depth = int(model.split("_")[1]) if model.startswith("calc_") else None
        self.rng = np.random.default_rng(seed)

    def move(self, board: chess.Board, last_capture_sq: int | None) -> chess.Move:
        ctx = position_context(board, last_capture_sq)
        legal = list(board.legal_moves)
        X = np.array([[f[k] for k in FEATURES] for f in (move_features(board, m, ctx) for m in legal)])
        if self.depth is not None:
            infos = _engine("calc").analyse(board, chess.engine.Limit(depth=self.depth), multipv=len(legal))
            cp = {}
            for info in infos:
                if "pv" in info:
                    s = info["score"].pov(board.turn).score(mate_score=15000)
                    cp[info["pv"][0]] = max(-1500, min(1500, s))
            best = max(cp.values())
            loss = np.array([np.clip((best - cp.get(m, best - 1500)) / 100.0, 0, LOSS_CLIP) for m in legal])
            X = np.hstack([X, loss[:, None], (loss >= BLUNDER)[:, None].astype(float)])
        u = ((X - self.mean) / self.std) @ self.W
        if self.top:
            return legal[int(np.argmax(u))]
        p = np.exp(u - u.max())
        return legal[self.rng.choice(len(legal), p=p / p.sum())]


def _maia(net: int) -> chess.engine.SimpleEngine:
    """Maia-1 network in lc0 on the CPU (blas), so it doesn't compete for the GPU."""
    role = f"maia{net}"
    if role not in _engines:
        e = chess.engine.SimpleEngine.popen_uci(["lc0", f"--weights=data/maia/maia-{net}.pb.gz"],
                                                stderr=subprocess.DEVNULL)
        e.configure({"Backend": "blas", "Threads": 1})
        _engines[role] = e
    return _engines[role]


def _player(spec: str, seed: int):
    """'sf1320' -> anchor engine; 'maia1100' -> Maia-1 net, one node (its top policy move, as
    Maia's Lichess bots play); 'calc_10@6' -> model calc_10 at band 6, sampling its moves;
    'top:calc_10@6' -> the same model playing its most likely move."""
    if spec.startswith("maia"):
        eng = _maia(int(spec[4:]))
        game = object()  # a new game key makes python-chess send ucinewgame: lc0 keeps no state across games
        return lambda board, last: eng.play(board, chess.engine.Limit(nodes=1), game=game).move
    if spec.startswith("sf"):
        elo = int(spec[2:])
        sf = _engine(spec)
        sf.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
        return lambda board, last: sf.play(board, chess.engine.Limit(time=ANCHOR_TIME)).move
    top = spec.startswith("top:")
    model, band = spec.removeprefix("top:").split("@")
    bot = Bot(model, int(band), seed, top=top)
    return bot.move


def play_game(task: tuple) -> dict:
    """task = (white, black, idx) or (white, black, idx, opening), where opening is a tuple of UCI
    moves played before the players take over (needed when both players are deterministic)."""
    white, black, idx = task[:3]
    seed = zlib.crc32(f"{white}-{black}-{idx}".encode())
    players = {chess.WHITE: _player(white, seed), chess.BLACK: _player(black, seed + 1)}
    board = chess.Board()
    last_cap = None
    for u in (task[3] if len(task) > 3 else ()):
        mv = chess.Move.from_uci(u)
        last_cap = mv.to_square if board.is_capture(mv) else None
        board.push(mv)
    t0 = time.time()
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        mv = players[board.turn](board, last_cap)
        last_cap = mv.to_square if board.is_capture(mv) else None
        board.push(mv)
    out = board.outcome(claim_draw=True)
    score = 0.5 if out is None or out.winner is None else float(out.winner == chess.WHITE)
    return {"white": white, "black": black, "game": idx, "score_white": score, "plies": board.ply(),
            "end": out.termination.name if out else "MAX_PLIES", "seconds": round(time.time() - t0, 1)}


def schedule(bots: list[str], anchors: list[str], n_anchor: int, n_bot: int) -> list[tuple]:
    """Every bot plays every anchor n_anchor times and every other bot n_bot times, colours alternating."""
    tasks = []
    for b in bots:
        for a in anchors:
            tasks += [(b, a, i) if i % 2 == 0 else (a, b, i) for i in range(n_anchor)]
    for i, b1 in enumerate(bots):
        for b2 in bots[i + 1:]:
            tasks += [(b1, b2, j) if j % 2 == 0 else (b2, b1, j) for j in range(n_bot)]
    return tasks


def play(args) -> None:
    bots = [f"{m}@{b}" for m in args.models for b in args.bands]
    anchors = [f"sf{e}" for e in args.anchors]
    done = set()
    if GAMES.exists():
        g = pd.read_csv(GAMES)
        done = set(zip(g.white, g.black, g.game))
    tasks = [t for t in schedule(bots, anchors, args.anchor_games, args.bot_games) if t not in done]
    tasks.sort(key=lambda t: -sum("calc_10" in p or "calc_6" in p for p in t[:2]))  # slow games first
    print(f"{len(tasks)} games to play", file=sys.stderr, flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(play_game, tasks), 1):
            pd.DataFrame([r]).to_csv(GAMES, mode="a", header=not GAMES.exists(), index=False)
            if k % 50 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} games, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)


def fit_ratings(g: pd.DataFrame, anchors: dict[str, float]) -> dict[str, float]:
    """Bradley-Terry (Elo scale) MLE over all games; anchors fixed; draws are half points.
    A weak N(1500, 1000^2) prior keeps players with all-loss records finite."""
    from scipy.optimize import minimize

    players = sorted(set(g.white) | set(g.black))
    free = [p for p in players if p not in anchors]
    ix = {p: i for i, p in enumerate(free)}
    wi = np.array([ix.get(p, -1) for p in g.white])
    bi = np.array([ix.get(p, -1) for p in g.black])
    wa = np.array([anchors.get(p, 0.0) for p in g.white])
    ba = np.array([anchors.get(p, 0.0) for p in g.black])
    s = g.score_white.to_numpy(float)
    c = np.log(10) / 400

    def f(r):
        rw = np.where(wi >= 0, r[np.maximum(wi, 0)], wa)
        rb = np.where(bi >= 0, r[np.maximum(bi, 0)], ba)
        p = 1 / (1 + np.exp(-c * (rw - rb)))
        ll = s * np.log(p) + (1 - s) * np.log(1 - p)
        gr = c * (s - p)
        grad = np.bincount(np.maximum(wi, 0), gr * (wi >= 0), len(free)) \
            - np.bincount(np.maximum(bi, 0), gr * (bi >= 0), len(free))
        prior = (r - 1500) / 1000**2
        return -ll.sum() + 0.5 * ((r - 1500) ** 2).sum() / 1000**2, -grad + prior

    res = minimize(f, np.full(len(free), 1500.0), jac=True, method="L-BFGS-B")
    return {p: float(res.x[i]) for p, i in ix.items()}


def rate(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = pd.read_csv(GAMES)
    anchors = {p: float(p[2:]) for p in set(g.white) | set(g.black) if p.startswith("sf")}
    est = fit_ratings(g, anchors)
    rng = np.random.default_rng(0)
    boots = [fit_ratings(g.iloc[rng.integers(0, len(g), len(g))], anchors) for _ in range(200)]
    rows = []
    for p, r in est.items():
        model, band = p.split("@")
        bs = [b[p] for b in boots if p in b]
        lo, hi = np.percentile(bs, [5, 95])
        mine = g[(g.white == p) | (g.black == p)]
        pts = np.where(mine.white == p, mine.score_white, 1 - mine.score_white)
        vs_sf = mine[mine.white.str.startswith("sf") | mine.black.str.startswith("sf")]
        sf_pts = np.where(vs_sf.white == p, vs_sf.score_white, 1 - vs_sf.score_white)
        rows.append({"model": model, "band": BAND_EDGES[int(band)], "elo": r, "lo": lo, "hi": hi,
                     "games": len(mine), "score": pts.mean(), "score_vs_stockfish": sf_pts.mean()})
    df = pd.DataFrame(rows)
    order = ["v1"] + sorted([m for m in df.model.unique() if m.startswith("calc_")], key=lambda x: int(x[5:]))
    df["model"] = pd.Categorical(df.model, order)
    df = df.sort_values(["model", "band"])
    df.to_csv(OUT / "elo.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, m in enumerate(order):
        d = df[df.model == m]
        ax.errorbar(d.band + (i - len(order) / 2) * 12, d.elo, yerr=[d.elo - d.lo, d.hi - d.elo], fmt="-o", ms=4,
                    capsize=2, label=m)
    lo_, hi_ = min(df.lo.min(), 1000) - 50, max(df.hi.max(), 2400) + 50
    ax.plot([lo_, hi_], [lo_, hi_], color="grey", lw=0.8, ls=":", label="Elo = band")
    ax.set_xlim(900, 2300)
    ax.set_xlabel("rating band the bot imitates")
    ax.set_ylabel("measured Elo (Stockfish UCI_Elo scale)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Playing strength of the model bots")
    fig.tight_layout()
    fig.savefig(OUT / "elo.png", dpi=150)

    lines = ["# M10: playing strength of the model bots\n",
             f"{len(g):,} games: every bot against Stockfish 19 anchors ({', '.join(sorted(anchors))}; "
             f"UCI_LimitStrength, {ANCHOR_TIME} s per move, so anchor Elos are nominal) and against every other "
             "bot. Bots sample their moves. Ratings: joint Bradley-Terry MLE on the Elo scale with the anchors "
             "fixed and a weak N(1500, 1000²) prior; 90% bootstrap over games (200 resamples).\n",
             "| model | band | Elo | 90% interval | games | score | score vs Stockfish |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in df.iterrows():
        lines.append(f"| {r.model} | {r.band} | {r.elo:.0f} | [{r.lo:.0f}, {r.hi:.0f}] | {r.games} | "
                     f"{r.score:.2f} | {r.score_vs_stockfish:.2f} |")
    ends = g.end.value_counts()
    lines += ["", "Game endings: " + ", ".join(f"{k} {v}" for k, v in ends.items()) + ".", "",
              "Figure: elo.png."]
    (OUT / "elo.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--bands", type=int, nargs="+", default=[0, 3, 6])
    p.add_argument("--models", nargs="+", default=["v1", "calc_10"])
    p.add_argument("--anchors", type=int, nargs="+", default=[1320, 1600, 2000])
    p.add_argument("--anchor-games", type=int, default=10)
    p.add_argument("--bot-games", type=int, default=6)
    p.add_argument("--workers", type=int, default=8)
    sub.add_parser("rate")
    args = ap.parse_args()
    play(args) if args.cmd == "play" else rate(args)


if __name__ == "__main__":
    main()
