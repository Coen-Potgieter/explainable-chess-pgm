"""v3 stage 2: sample positions from the collected games, build opening popularity tables, and
compute both the v2 features and the v3 (evaluator + new) features for every legal move.

Usage:
    python scripts/build_v3.py select     # positions (no features) + phase reweighting
    python scripts/build_v3.py tables     # popularity counts for the sampled opening lines
    python scripts/build_v3.py features   # move features, parallel

Sampling (docs/plan-next.md, "Data"): per band, TRAIN/VAL/TEST games from the player split;
up to PER_GAME positions per game among eligible plies (mover had >= 30 s, > 1 legal move, and
in val/test games the mover is a val/test player), endgame plies drawn with weight
ENDGAME_WEIGHT (Efraimidis-Spirakis). `w` reweights positions to the natural phase mix of
eligible plies in the sampled games (per band and split), for evaluation.

Popularity: counts from every qualifying training game of the month (data/v3/interim/openings),
keyed by the SAN line so far; band pool = the mover's rating band, strong pool = both players
>= 2200. A training position whose own game is in a pool is scored leave-one-out.

Writes data/v3/processed/{positions.parquet, popularity.parquet, positions/, moves/}.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.features import FEATURES, game_phase, move_features, position_context  # noqa: E402
from ecp.pgn_stream import N_BANDS  # noqa: E402
from ecp.positions import MIN_CLOCK_SECONDS, _base_seconds  # noqa: E402
from ecp.v3features import (  # noqa: E402
    OPENING_PLIES,
    STRONG_ELO,
    V3_FEATURES,
    PopularityTables,
    band_of,
    popularity,
    position_features,
)

IN = Path("data/v3/interim")
OUT = Path("data/v3/processed")
SEED = 20261223
GAMES = {"train": 15000, "val": 2000, "test": 2000}
PER_GAME = 4
ENDGAME_WEIGHT = 10.0


def _player_split(name: str) -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from collect_v3 import player_split

    return player_split(name)


def _replay(movetext: str):
    game = chess.pgn.read_game(io.StringIO(movetext))
    return game, list(game.mainline()) if game is not None else []


def select_game(row: dict) -> tuple[list[dict], dict]:
    """Sampled plies of one game (no features) + natural phase counts of its eligible plies."""
    game, nodes = _replay(row["movetext"])
    natural = {"opening": 0, "middlegame": 0, "endgame": 0}
    if not nodes:
        return [], natural
    base = _base_seconds(row["time_control"])
    clocks = [n.clock() for n in nodes]
    split = row["split"]
    mover_ok = {chess.WHITE: True, chess.BLACK: True}
    if split != "train":
        mover_ok = {chess.WHITE: _player_split(row["white"]) == split, chess.BLACK: _player_split(row["black"]) == split}
    board = game.board()
    cands = []
    for i, node in enumerate(nodes):
        cb = clocks[i - 2] if i >= 2 else base
        if cb is not None and cb >= MIN_CLOCK_SECONDS and mover_ok[board.turn] and board.legal_moves.count() > 1:
            ph = game_phase(board)
            natural[ph] += 1
            cands.append((i, ph, cb))
        board.push(node.move)
    rng = random.Random(f"{SEED}-{row['game_id']}")
    keyed = sorted(cands, key=lambda c: -rng.random() ** (1.0 / (ENDGAME_WEIGHT if c[1] == "endgame" else 1.0)))
    out = []
    for i, ph, cb in keyed[:PER_GAME]:
        white = i % 2 == 0
        out.append({"pos_id": f"{row['game_id']}-{i}", "game_id": row["game_id"], "split": split, "band": row["band"],
                    "mover": row["white"] if white else row["black"],
                    "mover_elo": row["white_elo"] if white else row["black_elo"],
                    "opp_elo": row["black_elo"] if white else row["white_elo"],
                    "ply": i, "phase": ph, "clock": cb})
    return out, natural


def cmd_select(args) -> None:
    games = pd.read_parquet(IN / "games.parquet")
    parts = []
    for (b, s), g in games.groupby(["band", "split"]):
        parts.append(g.sample(n=min(GAMES[s], len(g)), random_state=SEED))
    games = pd.concat(parts)
    print(games.groupby(["band", "split"]).size().unstack(), flush=True)
    rows, nat = [], []
    t0 = time.time()
    with Pool(args.workers) as pool:
        for k, ((r, n), g) in enumerate(zip(pool.imap(select_game, games.to_dict("records"), chunksize=50),
                                            games.itertuples()), 1):
            rows.extend(r)
            nat.append({"band": g.band, "split": g.split, **n})
            if k % 20000 == 0:
                print(f"  {k:,}/{len(games):,} games {time.time() - t0:.0f}s", flush=True)
    pos = pd.DataFrame(rows)
    nat = pd.DataFrame(nat).groupby(["band", "split"])[["opening", "middlegame", "endgame"]].sum()
    natural = nat.div(nat.sum(axis=1), axis=0).stack().rename("natural")
    sample = pos.groupby(["band", "split"]).phase.value_counts(normalize=True).rename("sample")
    w = pd.concat([natural, sample], axis=1).reset_index().rename(columns={"level_2": "phase"})
    w["w"] = w["natural"] / w["sample"]
    pos = pos.merge(w[["band", "split", "phase", "w"]], on=["band", "split", "phase"], how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    pos.to_parquet(OUT / "positions_selected.parquet", index=False)
    w.to_csv(OUT / "phase_weights.csv", index=False)
    print(pos.groupby(["split", "phase"]).size().unstack(), flush=True)
    print(w.groupby(["split", "phase"])[["natural", "sample"]].mean().round(3), flush=True)


def _prefixes(pos: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """SAN line before each sampled opening position (ply < OPENING_PLIES)."""
    from collect_v3 import san_moves

    op = pos[pos.ply < OPENING_PLIES]
    mt = games.set_index("game_id").movetext
    pre = [" ".join(san_moves(mt[g], p)) for g, p in zip(op.game_id, op.ply)]
    return pd.DataFrame({"pos_id": op.pos_id.to_numpy(), "ply": op.ply.to_numpy(), "prefix": pre})


def cmd_tables(args) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    pos = pd.read_parquet(OUT / "positions_selected.parquet")
    games = pd.read_parquet(IN / "games.parquet", columns=["game_id", "movetext"])
    pre = _prefixes(pos, games)
    needed = {k: set(pre.prefix[pre.ply == k]) for k in range(OPENING_PLIES)}
    acc = []
    t0 = time.time()
    for f in sorted(glob.glob(str(IN / "openings" / "*.parquet"))):
        o = pd.read_parquet(f)
        toks = o.moves.str.split(" ")
        for k in range(OPENING_PLIES):
            has = toks.str.len() > k
            if not has.any():
                continue
            t = toks[has]
            prefix = t.str[:k].str.join(" ")
            keep = prefix.isin(needed[k]).to_numpy()
            if not keep.any():
                continue
            sub = o[has][keep]
            mover_elo = sub.white_elo if k % 2 == 0 else sub.black_elo
            d = pd.DataFrame({"prefix": prefix[keep].to_numpy(), "san": t[keep].str[k].to_numpy(),
                              "band": mover_elo.map(lambda e: band_of(int(e))).to_numpy(),
                              "strong": ((sub.white_elo >= STRONG_ELO) & (sub.black_elo >= STRONG_ELO)).to_numpy()})
            for pool, dd in (("band", d[d.band.notna()]), ("strong", d[d.strong])):
                if len(dd):
                    key = dd.band.astype(int).astype(str) if pool == "band" else pd.Series("strong", index=dd.index)
                    acc.append(dd.assign(pool=key.to_numpy()).groupby(["pool", "prefix", "san"]).size().rename("n"))
        print(f"  {f}: {time.time() - t0:.0f}s", flush=True)
    counts = pd.concat(acc).groupby(level=[0, 1, 2]).sum().reset_index()
    counts.to_parquet(OUT / "popularity.parquet", index=False)
    pre.to_parquet(OUT / "prefixes.parquet", index=False)
    tot = counts.groupby(["pool", "prefix"]).n.sum()
    print(f"{len(counts):,} rows; lines with >= 10 games: {(tot >= 10).mean():.2f}", flush=True)


_TABLES: PopularityTables | None = None


def _init(tables_path: str) -> None:
    global _TABLES
    c = pd.read_parquet(tables_path)
    counts: dict = {}
    for (pool, prefix), g in c.groupby(["pool", "prefix"]):
        key = "strong" if pool == "strong" else int(pool)
        counts.setdefault(key, {})[prefix] = dict(zip(g.san, g.n))
    _TABLES = PopularityTables(counts)


def features_game(args: tuple) -> tuple[list[dict], list[dict]]:
    row, plies = args
    plies = {p["ply"]: p for p in plies}
    game, nodes = _replay(row["movetext"])
    board = game.board()
    last_cap, last_move, sans = None, None, []
    pos_rows, move_rows = [], []
    for i, node in enumerate(nodes):
        played = node.move
        if i in plies:
            p = plies[i]
            ctx = position_context(board, last_cap)
            legal = list(board.legal_moves)
            v2 = [move_features(board, m, ctx) for m in legal]
            played_san = board.san(played)
            train = row["split"] == "train"
            strong_game = row["white_elo"] >= STRONG_ELO and row["black_elo"] >= STRONG_ELO
            pop = popularity(_TABLES, board, legal, sans, p["mover_elo"],
                             loo_band=played_san if train else None,
                             loo_strong=played_san if train and strong_game else None)
            moves, v3 = position_features(board, last_cap, last_move, pop)
            assert moves == legal
            pos_rows.append({**p, "fen": board.fen(), "played": played.uci(), "n_legal": len(legal),
                             "in_book": any(pop[0]) or any(pop[1])})
            for m, f2, f3 in zip(legal, v2, v3):
                move_rows.append({"pos_id": p["pos_id"], "move": m.uci(), "chosen": m == played,
                                  **{k: f2[k] for k in FEATURES}, **dict(zip(V3_FEATURES, f3))})
        sans.append(board.san(played))
        last_cap = played.to_square if board.is_capture(played) else None
        last_move = played
        board.push(played)
    return pos_rows, move_rows


def cmd_features(args) -> None:
    pos = pd.read_parquet(OUT / "positions_selected.parquet")
    games = pd.read_parquet(IN / "games.parquet")
    games = games[games.game_id.isin(pos.game_id)]
    by_game = {g: d.to_dict("records") for g, d in pos.groupby("game_id")}
    tasks = [(r, by_game[r["game_id"]]) for r in games.to_dict("records")]
    for sub in ("positions", "moves"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
        for f in (OUT / sub).glob("*.parquet"):
            f.unlink()
    t0 = time.time()
    pr, mr, part, n_pos = [], [], 0, 0

    def flush():
        nonlocal pr, mr, part, n_pos
        pd.DataFrame(pr).to_parquet(OUT / "positions" / f"part-{part:04d}.parquet", index=False)
        mv = pd.DataFrame(mr)
        cols = list(FEATURES) + list(V3_FEATURES)
        mv[cols] = mv[cols].astype("float32")
        mv.to_parquet(OUT / "moves" / f"part-{part:04d}.parquet", index=False)
        n_pos += len(pr)
        part += 1
        pr, mr = [], []

    with Pool(args.workers, initializer=_init, initargs=(str(OUT / "popularity.parquet"),)) as pool:
        for k, (p, m) in enumerate(pool.imap_unordered(features_game, tasks, chunksize=10), 1):
            pr.extend(p)
            mr.extend(m)
            if len(pr) >= 20000:
                flush()
            if k % 5000 == 0:
                print(f"  {k:,}/{len(tasks):,} games, {n_pos + len(pr):,} positions, {time.time() - t0:.0f}s", flush=True)
    if pr:
        flush()
    info = {"seed": SEED, "games": GAMES, "per_game": PER_GAME, "endgame_weight": ENDGAME_WEIGHT,
            "positions": n_pos, "seconds": round(time.time() - t0)}
    (OUT / "build.json").write_text(json.dumps(info, indent=1))
    print(info, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "tables", "features"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--in-dir", default="data/v3/interim")
    ap.add_argument("--out-dir", default="data/v3/processed")
    args = ap.parse_args()
    global IN, OUT
    IN, OUT = Path(args.in_dir), Path(args.out_dir)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    {"select": cmd_select, "tables": cmd_tables, "features": cmd_features}[args.cmd](args)


if __name__ == "__main__":
    main()
