"""Elo of the final bot (docs/design.md §3.15).

Bots, at each band b = 0..6:
    v3fB@b   the final model: official v3f weights fixed + B (params_full.npz, "fixed|B")
    v3f@b    the official v3f alone
and with the prefix "top:" the same model playing its most likely move instead of sampling; for
the final model also "top3:", a move drawn from its three most likely moves in proportion to their
probabilities (the demo's default opponent).

Each bot plays the three Maia-1 nets from the 10 openings of results/maia/openings.json, both
colours (as play_maia.py play-top). Anchor sensitivity (design §3.15): the sampling and top-3 bots
also play herohde's fixed-ply Lichess bots (sargon-1ply, bernstein-2ply, turochamp-1ply; Go binaries
from github.com/herohde/morlock in $MORLOCK_BIN, default bin/), and those play the Maia nets.
Games append to results/v3/elo_games.csv (resumable).

    python scripts/play_final.py pop-index          # build data/v3/final/pop_index.npz once
    python scripts/play_final.py parity [--n 50]    # bot vs stored features / final-eval NLL
    python scripts/play_final.py play [--workers 30]
    python scripts/play_final.py rate               # results/v3/elo.md, elo.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import chess
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_search import FIT, _rs, parse_sel_mode, rust_evaluators  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402
from ecp.v3data import phase_index  # noqa: E402
from ecp.v3features import (OPENING_PLIES, REDEFINED_STATE, STRONG_ELO, V3_FEATURES, V3F_FEATURES,  # noqa: E402
                            PopularityTables, band_of, popularity, position_features, redefined_state_features)

B_MODES = ["d1_rd6c_fv12", "d2_rd6c_fv12", "d3_rd6c_fv12"]
PARAMS = Path("data/v3/final/params_full.npz")
POP_INDEX = Path("data/v3/final/pop_index.npz")
OUT = Path("results/v3")
GAMES = OUT / "elo_games.csv"
OPENINGS = Path("results/maia/openings.json")
MAIA = ["maia1100", "maia1500", "maia1900"]
MAX_PLIES = 300
# herohde's bots: binary, flags (fixed ply; default noise), Lichess rapid rating (fetched 2026-12-26)
HEROHDE = {"sargon1": ("sargon", ["--ply", "1"], 1246),
           "bernstein2": ("bernstein", ["--ply", "2"], 1184),
           "turochamp1": ("turochamp", ["--ply", "1"], 1370)}
HEROHDE_TIME = 10.0  # seconds per move, a ceiling: the fixed ply ends the search long before
_ENGINES: dict = {}


# --------------------------------------------------------------------------- popularity on demand

def build_pop_index() -> None:
    """All opening games truncated to OPENING_PLIES SAN moves, sorted, with the movers' bands."""
    lines, we, be = [], [], []
    for f in sorted(glob.glob("data/v3/interim/openings/*.parquet")):
        o = pd.read_parquet(f)
        lines.append(o.moves.str.split(" ").str[:OPENING_PLIES].str.join(" ").to_numpy())
        we.append(o.white_elo.to_numpy(np.int32))
        be.append(o.black_elo.to_numpy(np.int32))
        print(f"  {f}", flush=True)
    lines = np.concatenate(lines).astype("S")
    we, be = np.concatenate(we), np.concatenate(be)
    order = np.argsort(lines, kind="stable")
    np.savez(POP_INDEX, lines=lines[order], white_elo=we[order], black_elo=be[order])
    print(f"{len(lines):,} games -> {POP_INDEX}", flush=True)


class OnDemandTables(PopularityTables):
    """PopularityTables whose counts[pool][prefix] are computed on first use from the prefix index,
    with build_v3.py's rules: games longer than the prefix, mover band from the mover's Elo,
    'strong' = both players >= STRONG_ELO."""

    def __init__(self, path: Path = POP_INDEX):
        z = np.load(path)
        self.lines, self.we, self.be = z["lines"], z["white_elo"], z["black_elo"]
        self.cache: dict[str, dict] = {}
        super().__init__({})

    def _pools(self, prefix: str) -> dict:
        if prefix in self.cache:
            return self.cache[prefix]
        if not prefix:  # the stored tables never held the starting position (every ply-0 position was
            return {}   # out of book in training); kept so the features match (bot games start at ply 8)
        k = len(prefix.split(" ")) if prefix else 0
        if prefix:
            p = prefix.encode()
            lo, hi = np.searchsorted(self.lines, p + b" "), np.searchsorted(self.lines, p + b" \xff")
        else:
            lo, hi = 0, len(self.lines)
        pools: dict = {}
        if hi > lo:
            toks = [ln.split(b" ") for ln in self.lines[lo:hi]]
            mover = self.we[lo:hi] if k % 2 == 0 else self.be[lo:hi]
            strong = (self.we[lo:hi] >= STRONG_ELO) & (self.be[lo:hi] >= STRONG_ELO)
            for t, e, s in zip(toks, mover, strong):
                if len(t) <= k or not t[k]:
                    continue
                san = t[k].decode()
                b = band_of(int(e))
                if b is not None:
                    d = pools.setdefault(b, {})
                    d[san] = d.get(san, 0) + 1
                if s:
                    d = pools.setdefault("strong", {})
                    d[san] = d.get(san, 0) + 1
        self.cache[prefix] = pools
        return pools

    def share(self, pool, prefix, sans, exclude=None):
        table = self._pools(prefix).get(pool)
        self.counts = {pool: {prefix: table}} if table else {}
        return super().share(pool, prefix, sans, exclude)


# --------------------------------------------------------------------------- the bot

def v3f_rows(board: chess.Board, history: list[chess.Move], tables, band: int) -> tuple[list[chess.Move], np.ndarray]:
    """V3F_FEATURES of every legal move, as build_v3.py + add_v3r.py compute them."""
    b0 = board.root()  # the game's start; history = the moves played since
    sans, last_cap, last_move = [], None, None
    for m in history:
        sans.append(b0.san(m))
        last_cap = m.to_square if b0.is_capture(m) else None
        last_move = m
        b0.push(m)
    legal = list(board.legal_moves)
    pop = popularity(tables, board, legal, sans, BAND_EDGES[band] + 100)
    moves, v3 = position_features(board, last_cap, last_move, pop)
    assert moves == legal
    us = board.turn
    out = []
    for m, f in zip(moves, v3):
        row = dict(zip(V3_FEATURES, f))
        row["m_pop_gap"] = row["m_pop_strong"] - row["m_pop_band"]
        board.push(m)
        red = redefined_state_features(board, us)
        board.pop()
        row.update({f"s_{k}": v for k, v in red.items()})
        out.append([row[k] for k in V3F_FEATURES])
    return moves, np.asarray(out, np.float32)


class Model:
    """Move log-probabilities of the official v3f (lookahead=False) or the final model."""

    def __init__(self, lookahead: bool, tables=None):
        z = np.load(FIT)
        assert list(z["features"]) == list(V3F_FEATURES)
        self.W, self.mean, self.std = z["W_draws"].mean(axis=0), z["mean"], z["std"]
        self.lookahead = lookahead
        self.tables = tables
        if lookahead:
            p = np.load(PARAMS)
            self.tau = np.exp(p["fixed|B|log_tau"])
            self.beta = p["fixed|B|beta"]
            lr = np.c_[np.zeros(N_BANDS), p["fixed|B|logit_rho"]]
            self.lrho = lr - np.logaddexp.reduce(lr, axis=1, keepdims=True)
            self.evs = rust_evaluators(list(z["features"]), self.W, self.mean, self.std)
            self.sel = [parse_sel_mode(m) for m in B_MODES]

    def logp(self, board: chess.Board, history: list[chess.Move], band: int) -> tuple[list[chess.Move], np.ndarray]:
        moves, X = v3f_rows(board, history, self.tables, band)
        cell = int(phase_index(pd.DataFrame({"fen": [board.fen()]}), "six")[0])
        u = (((X - self.mean) / self.std) @ self.W[band, cell].astype(np.float64)).astype(np.float64)
        ls = lambda v: v - np.logaddexp.reduce(v)  # noqa: E731
        if not self.lookahead:
            return moves, ls(u)
        import ecp_core
        comps = [self.lrho[band, 0] + ls(u)]
        uci = [m.uci() for m in moves]
        for k, (depth, reply, follow) in enumerate(self.sel):
            r = ecp_core.b_values_sel_batch([board.fen()], [band * self.W.shape[1] + cell], self.evs, depth,
                                            _rs(reply), _rs(follow), 1)
            assert r[1] == uci, "search move order differs from python-chess"
            v0 = np.frombuffer(r[2], np.float32).astype(np.float64)
            n = np.frombuffer(r[3], np.uint32).astype(np.int64)
            vals = np.frombuffer(r[4], np.float32).astype(np.float64)
            tau, delta, i = self.tau[band], np.zeros(len(moves)), 0
            for j in range(len(moves)):
                if n[j]:
                    y = -vals[i:i + n[j]] / tau
                    delta[j] = -tau * (np.logaddexp.reduce(y) - np.log(n[j])) - v0[j]
                i += n[j]
            comps.append(self.lrho[band, k + 1] + ls(u + self.beta[band] * delta))
        return moves, np.logaddexp.reduce(np.stack(comps), axis=0)


_MODELS: dict = {}
_TABLES = None


def _model(lookahead: bool) -> Model:
    global _TABLES
    if _TABLES is None:
        _TABLES = OnDemandTables()
    if lookahead not in _MODELS:
        _MODELS[lookahead] = Model(lookahead, _TABLES)
    return _MODELS[lookahead]


def bot_player(spec: str, seed: int):
    mode, _, rest = spec.rpartition(":")  # "" (sampling), "top" or "top3"
    name, band = rest.split("@")
    model, band = _model(name == "v3fB"), int(band)
    rng = np.random.default_rng(seed)

    def move(board: chess.Board) -> chess.Move:
        moves, lp = model.logp(board, list(board.move_stack), band)
        if mode == "top":
            return moves[int(np.argmax(lp))]
        if mode == "top3":
            keep = np.argsort(-lp, kind="stable")[:3]
            lp = np.where(np.isin(np.arange(len(lp)), keep), lp, -np.inf)
        p = np.exp(lp - lp.max())
        return moves[rng.choice(len(moves), p=p / p.sum())]
    return move


def player(spec: str, seed: int):
    if spec.startswith("maia"):
        from play_m10 import _maia
        eng = _maia(int(spec[4:]))
        game = object()  # new game key: python-chess sends ucinewgame, lc0 keeps no state across games
        return lambda board: eng.play(board, chess.engine.Limit(nodes=1), game=game).move
    if spec in HEROHDE:
        import os
        import subprocess
        if spec not in _ENGINES:
            exe, flags, _ = HEROHDE[spec]
            path = str(Path(os.environ.get("MORLOCK_BIN", "bin")) / exe)
            _ENGINES[spec] = chess.engine.SimpleEngine.popen_uci([path] + flags, stderr=subprocess.DEVNULL)
        eng, game = _ENGINES[spec], object()
        return lambda board: eng.play(board, chess.engine.Limit(time=HEROHDE_TIME), game=game).move
    return bot_player(spec, seed)


def play_game(task: tuple) -> dict:
    white, black, idx, opening = task
    seed = zlib.crc32(f"{white}-{black}-{idx}".encode())
    players = {chess.WHITE: player(white, seed), chess.BLACK: player(black, seed + 1)}
    board = chess.Board()
    for u in opening:
        board.push(chess.Move.from_uci(u))
    t0 = time.time()
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        board.push(players[board.turn](board))
    out = board.outcome(claim_draw=True)
    score = 0.5 if out is None or out.winner is None else float(out.winner == chess.WHITE)
    return {"white": white, "black": black, "game": idx, "score_white": score, "plies": board.ply(),
            "end": out.termination.name if out else "MAX_PLIES", "seconds": round(time.time() - t0, 1),
            "moves": " ".join(m.uci() for m in board.move_stack)}


# --------------------------------------------------------------------------- commands

def parity(n: int) -> None:
    """Replay n random test positions from their games; compare features and NLL with the stored ones."""
    import chess.pgn
    import io
    pos = pd.read_parquet("data/v3/processed/positions", columns=["pos_id", "game_id", "split", "band", "ply", "fen", "played"])
    pos = pos[pos.split == "test"].sample(n, random_state=0)
    games = pd.read_parquet("data/v3/interim/games.parquet", columns=["game_id", "movetext"]).set_index("game_id")
    mv = pd.read_parquet("data/v3/processed/moves", columns=["pos_id", "move"] + list(V3F_FEATURES),
                         filters=[("pos_id", "in", list(pos.pos_id))])
    met = pd.read_parquet("data/v3/final/metrics_full_test.parquet").set_index("pos_id")
    cols = {True: "fixed: official v3f + B | nll", False: "official v3f (hierarchical, six cells, full train) | nll"}
    worst_x, worst = 0.0, {True: 0.0, False: 0.0}
    for r in pos.itertuples():
        g = chess.pgn.read_game(io.StringIO(games.movetext[r.game_id]))
        board = g.board()
        hist = list(g.mainline_moves())[:r.ply]
        for m in hist:
            board.push(m)
        assert board.fen() == r.fen, r.pos_id
        s = mv[mv.pos_id == r.pos_id].set_index("move")
        for la in (False, True):
            moves, lp = _model(la).logp(board, hist, int(r.band))
            if not la:
                X = v3f_rows(board, hist, _TABLES, int(r.band))[1]
                ref = s.loc[[m.uci() for m in moves], list(V3F_FEATURES)].to_numpy(np.float32)
                worst_x = max(worst_x, float(np.abs(X - ref).max()))
            nll = -lp[[m.uci() for m in moves].index(r.played)]
            worst[la] = max(worst[la], abs(nll - met.at[r.pos_id, cols[la]]))
    print(f"parity on {n} test positions: max feature diff {worst_x:.2e}; max NLL diff v3f {worst[False]:.2e}, "
          f"final {worst[True]:.2e}", flush=True)
    ok = worst_x < 1e-4 and max(worst.values()) < 1e-3
    print("PARITY OK" if ok else "PARITY FAILED", flush=True)
    if not ok:
        sys.exit(1)


def tasks() -> list[tuple]:
    ops = [tuple(o.split(" ")) for o in json.loads(OPENINGS.read_text())]
    out = []
    for b in range(N_BANDS):
        for name in ("v3fB", "v3f"):
            for v in [f"top:{name}@{b}", f"{name}@{b}"] + ([f"top3:{name}@{b}"] if name == "v3fB" else []):
                opps = MAIA + (list(HEROHDE) if not v.startswith("top:") else [])
                for a in opps:
                    for k, op in enumerate(ops):
                        out += [(v, a, 2 * k, op), (a, v, 2 * k + 1, op)]
    for h in HEROHDE:  # anchor consistency: herohde's bots against the Maia nets
        for a in MAIA:
            for k, op in enumerate(ops):
                out += [(h, a, 2 * k, op), (a, h, 2 * k + 1, op)]
    done = set()
    if GAMES.exists():
        g = pd.read_csv(GAMES)
        done = set(zip(g.white, g.black, g.game))
    out = [t for t in out if t[:3] not in done]
    out.sort(key=lambda t: -sum("v3fB" in p for p in t[:2]))  # slow games first
    return out


def safe_game(task: tuple) -> dict | None:
    try:
        return play_game(task)
    except Exception as e:  # logged and retried on the next pass
        print(f"  game {task[:3]} failed: {e!r}", flush=True)
        return None


def play(workers: int) -> None:
    import multiprocessing as mp
    _model(True)  # load the prefix index once before forking (shared copy-on-write)
    OUT.mkdir(parents=True, exist_ok=True)
    t0, k = time.time(), 0
    for attempt in range(3):  # failed or crashed games are retried, at most twice
        todo = tasks()
        if not todo:
            break
        print(f"pass {attempt + 1}: {len(todo)} games to play", flush=True)
        ex = ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"))
        try:
            for f in as_completed([ex.submit(safe_game, t) for t in todo]):
                r = f.result()
                if r is None:
                    continue
                pd.DataFrame([r]).to_csv(GAMES, mode="a", header=not GAMES.exists(), index=False)
                k += 1
                if k % 50 == 0:
                    print(f"  {k} games, {time.time() - t0:.0f}s", flush=True)
        except BrokenProcessPool:  # a worker died (e.g. a native crash): finished games are kept
            print("  worker died; restarting the pool", flush=True)
        finally:
            # workers hold engine connections whose threads block interpreter exit: kill them
            for proc in list((ex._processes or {}).values()):
                proc.kill()
            ex.shutdown(wait=False, cancel_futures=True)
    left = len(tasks())
    print(f"PLAY DONE: {k} games, {left} left, {time.time() - t0:.0f}s", flush=True)


def rate() -> None:
    from play_m10 import GAMES as M10_GAMES
    from play_m10 import fit_ratings
    from play_maia import GAMES as MAIA_GAMES
    from play_maia import GAMES_TOP, LICHESS, _score
    anchors = {m: LICHESS[m]["rapid"] for m in MAIA}
    cols = ["white", "black", "game", "score_white"]
    new = pd.read_csv(GAMES)
    g = pd.concat([pd.read_csv(f)[cols] for f in (M10_GAMES, MAIA_GAMES, GAMES_TOP)] + [new[cols]], ignore_index=True)
    rng = np.random.default_rng(0)
    est = fit_ratings(g, anchors)
    anchors_s = {**anchors, **{h: v[2] for h, v in HEROHDE.items()}}
    est_s = fit_ratings(g, anchors_s)
    names = [f"{t}{m}@{b}" for b in range(N_BANDS) for m in ("v3fB", "v3f")
             for t in (("top:", "top3:", "") if m == "v3fB" else ("top:", ""))] + list(HEROHDE)
    boots = []
    for _ in range(200):
        boots.append(fit_ratings(g.iloc[rng.integers(0, len(g), len(g))], anchors))
    B = pd.DataFrame([{n: r.get(n, np.nan) for n in names} for r in boots])
    rows = []
    for n in names:
        if n in HEROHDE:
            continue
        sc, ng = _score(new, n, "maia")
        t, _, rest = n.rpartition(":")
        m, b = rest.split("@")
        rows.append({"model": "v3f + B (final)" if m == "v3fB" else "v3f", "band": BAND_EDGES[int(b)],
                     "mode": {"top": "top move", "top3": "top-3", "": "sampling"}[t], "elo": est[n],
                     "lo": B[n].quantile(0.05), "hi": B[n].quantile(0.95), "games": ng, "score vs Maia": sc,
                     "elo, herohde also anchored": est_s[n]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "elo.csv", index=False)

    def diff(a, b):
        d = B[a] - B[b]
        return est[a] - est[b], d.quantile(0.05), d.quantile(0.95)
    h41 = diff("top:v3fB@6", "top:v3fB@0")
    gains = [diff(f"top:v3fB@{b}", f"top:v3f@{b}") for b in range(N_BANDS)]
    avg = (np.mean([x[0] for x in gains]),
           *np.quantile(np.mean([B[f"top:v3fB@{b}"] - B[f"top:v3f@{b}"] for b in range(N_BANDS)], axis=0), [0.05, 0.95]))
    spread = {t: diff(f"{t}v3fB@6", f"{t}v3fB@0") for t in ("top:", "")}
    cons = pd.DataFrame([{"bot": h, "Lichess rapid": v[2], "Maia-anchored estimate": est[h], "lo": B[h].quantile(0.05),
                          "hi": B[h].quantile(0.95), "score vs Maia": _score(new, h, "maia")[0],
                          "games vs Maia": _score(new, h, "maia")[1]} for h, v in HEROHDE.items()])
    shift = df["elo, herohde also anchored"] - df["elo"]
    md = ["# Elo of the final bot (docs/design.md §3.15)\n",
          f"`scripts/play_final.py`. {len(new):,} new games: each bot against the three Maia-1 nets (lc0, one node, top "
          "policy move) from the 10 openings of `results/maia/openings.json`, both colours. Joint Bradley-Terry fit "
          f"with all earlier games ({len(g) - len(new):,}: M10, Maia, top-move), Maia fixed at Lichess rapid "
          f"({', '.join(f'{m} {anchors[m]}' for m in MAIA)}); 90% bootstrap over games (200 resamples).\n",
          df.round(2).to_markdown(index=False), "",
          "## Hypotheses\n",
          f"- H41: top-move final bot, 2200 minus 1000: {h41[0]:+.0f} [{h41[1]:+.0f}, {h41[2]:+.0f}]",
          f"- H42: top-move final minus v3f, averaged over bands: {avg[0]:+.0f} [{avg[1]:+.0f}, {avg[2]:+.0f}]; by band: "
          + ", ".join(f"{BAND_EDGES[b]} {x[0]:+.0f}" for b, x in enumerate(gains)),
          f"- H43: final bot spread 1000 to 2200: top move {spread['top:'][0]:+.0f}, sampling {spread[''][0]:+.0f}",
          f"- Top-3 (demo default, descriptive): spread 1000 to 2200 {diff('top3:v3fB@6', 'top3:v3fB@0')[0]:+.0f}", "",
          "## Anchor sensitivity (herohde's fixed-ply bots)\n",
          "Consistency: their ratings estimated from the Maia-anchored fit vs their Lichess rapid ratings.\n",
          cons.round(2).to_markdown(index=False), "",
          f"Refit with them also fixed at their Lichess ratings: our bots move by {shift.mean():+.0f} on average "
          f"(range {shift.min():+.0f} to {shift.max():+.0f}); column 'elo, herohde also anchored' above.\n",
          "Caveats: the Maia anchors span 1533–1727, so ratings far outside are extrapolated; Maia's Lichess bots are "
          "assumed to play the one-node top policy move; herohde's bots run with assumed flags, from current source, "
          "and part of their Lichess ratings comes from bot opponents.\n"]
    (OUT / "elo.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pop-index", "parity", "play", "rate"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=30)
    a = ap.parse_args()
    if a.cmd == "pop-index":
        build_pop_index()
    elif a.cmd == "parity":
        parity(a.n)
    elif a.cmd == "play":
        play(a.workers)
    else:
        rate()


if __name__ == "__main__":
    main()
