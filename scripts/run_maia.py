"""Maia-1 on our test split: a like-for-like accuracy ceiling for the interpretable models.

Maia (McIlroy-Young et al., 2020) is a set of lc0 networks, one per rating level
(1100..1900), trained to predict human moves. We query each network's raw policy (one node,
PolicyTemperature 1, i.e. no search) on every test position, with the real game history
(Maia's input includes the previous positions), and score it exactly as our models are
scored: NLL of the played move, top-1 and top-3.

No model choice depends on these numbers; this is a comparison, not tuning.

Usage:
    python scripts/run_maia.py predict [--nets 1100 1300 ...] [--limit N]
    python scripts/run_maia.py summarise
    python scripts/run_maia.py predict --data v3 [--ids data/v3/final/ids.parquet]   (design §3.14)

`predict` appends to data/maia/test_preds.parquet (resumable per net).
`summarise` writes results/maia/summary.md and summary.csv.

Setup: `brew install lc0`; weights maia-{1100..1900}.pb.gz from
https://github.com/CSSLab/maia-chess (maia_weights/) into data/maia/.
"""

from __future__ import annotations

import argparse
import glob
import io
import re
import subprocess
import sys
import time
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.pgn_stream import BAND_EDGES  # noqa: E402

MAIA = Path("data/maia")
PREDS = MAIA / "test_preds.parquet"
OUT = Path("results/maia")
NETS = [1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900]
# Band b covers [BAND_EDGES[b], BAND_EDGES[b] + 200): match the net nearest the band centre,
# capped at 1900 (the strongest Maia-1 net).
MATCHED = {b: min(1900, int(round((BAND_EDGES[b] + 100) / 100.0)) * 100) for b in range(7)}
P_FLOOR = 0.5e-4  # lc0 prints policy to 0.01%; a printed 0.00% is < 0.005%
_LINE = re.compile(r"info string (\S+)\s+\(\s*\d+\s*\) N:.*?\(P:\s*([\d.]+)%\)")


class Lc0:
    def __init__(self, net: int):
        self.p = subprocess.Popen(
            ["lc0", f"--weights={MAIA / f'maia-{net}.pb.gz'}"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        for cmd in ["uci", "setoption name VerboseMoveStats value true", "setoption name PolicyTemperature value 1.0",
                    "setoption name SmartPruningFactor value 0", "setoption name NNCacheSize value 0"]:
            self._send(cmd)
        self._send("isready")
        self._wait("readyok")

    def _send(self, cmd: str) -> None:
        self.p.stdin.write(cmd + "\n")

    def _wait(self, token: str) -> list[str]:
        lines = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("lc0 exited")
            lines.append(line)
            if line.startswith(token):
                return lines

    def policy(self, moves_uci: list[str]) -> dict[str, float]:
        """Raw policy over legal moves after `startpos moves ...` (probabilities, sum ~1)."""
        self._send("position startpos" + (" moves " + " ".join(moves_uci) if moves_uci else ""))
        self._send("go nodes 1")
        pol = {}
        for line in self._wait("bestmove"):
            m = _LINE.match(line)
            if m and m.group(1) != "node":
                pol[m.group(1)] = float(m.group(2)) / 100.0
        return pol

    def close(self) -> None:
        self._send("quit")
        self.p.wait(timeout=10)


def _norm_castle(board: chess.Board, uci: str) -> str:
    """lc0 may print castling as king-takes-rook (e1h1); map to standard UCI (e1g1)."""
    mv = chess.Move.from_uci(uci)
    if board.piece_type_at(mv.from_square) == chess.KING and board.color_at(mv.to_square) == board.turn:
        f = 6 if chess.square_file(mv.to_square) > chess.square_file(mv.from_square) else 2
        return chess.Move(mv.from_square, chess.square(f, chess.square_rank(mv.from_square))).uci()
    return uci


def load_test() -> pd.DataFrame:
    cols = ["pos_id", "game_id", "band", "ply", "phase", "tactical", "played", "fen"]
    pos = pd.concat(pd.read_parquet(f, columns=cols + ["split"]) for f in sorted(glob.glob(
        "data/processed/positions/*.parquet")))
    pos = pos[pos.split == "test"].drop(columns="split")
    games = pd.read_parquet("data/interim/games.parquet", columns=["game_id", "movetext"])
    games = games[games.game_id.isin(pos.game_id)].set_index("game_id").movetext
    hist = {}
    for gid, text in games.items():
        g = chess.pgn.read_game(io.StringIO(text))
        hist[gid] = [m.uci() for m in g.mainline_moves()]
    pos["history"] = [hist[g][:p] for g, p in zip(pos.game_id, pos.ply)]
    return pos.reset_index(drop=True)


def load_v3(ids_file: str) -> pd.DataFrame:
    """New-data positions (docs/design.md §3.14): the test role of `ids_file`, with real game history."""
    ids = pd.read_parquet(ids_file)
    want = set(ids.pos_id[ids.role == "test"])
    pos = pd.read_parquet("data/v3/processed/positions", columns=["pos_id", "game_id", "band", "ply", "phase", "played", "fen"])
    pos = pos[pos.pos_id.isin(want)]
    games = pd.read_parquet("data/v3/interim/games.parquet", columns=["game_id", "movetext"])
    games = games[games.game_id.isin(pos.game_id)].set_index("game_id").movetext
    hist = {}
    for gid, text in games.items():
        g = chess.pgn.read_game(io.StringIO(text))
        hist[gid] = [m.uci() for m in g.mainline_moves()]
    pos["history"] = [hist[g][:p] for g, p in zip(pos.game_id, pos.ply)]
    assert len(pos) == len(want)
    return pos.reset_index(drop=True)


def predict(args) -> None:
    global PREDS
    if args.data == "v3":  # matched net per band only, into data/maia/preds_v3.parquet
        PREDS = MAIA / "preds_v3.parquet"
        pos = load_v3(args.ids)
        groups = [(MATCHED[b], pos[pos.band == b]) for b in sorted(pos.band.unique())]
    else:
        pos = load_test()
        if args.limit:
            pos = pos.groupby("band", group_keys=False).head(args.limit)
        groups = [(net, pos) for net in args.nets]
    done = pd.read_parquet(PREDS) if PREDS.exists() else pd.DataFrame(columns=["net", "pos_id"])
    MAIA.mkdir(parents=True, exist_ok=True)
    for net, pos in groups:
        todo = pos[~pos.pos_id.isin(done.pos_id[done.net == net])]
        if todo.empty:
            continue
        print(f"maia-{net}: {len(todo)} positions", file=sys.stderr, flush=True)
        eng, rows, t0 = Lc0(net), [], time.time()
        for k, r in enumerate(todo.itertuples(), 1):
            board = chess.Board()
            for u in r.history:
                board.push_uci(u)
            assert board.fen() == r.fen, (r.pos_id, board.fen(), r.fen)
            raw = eng.policy(list(r.history))
            pol = {_norm_castle(board, u): p for u, p in raw.items()}
            legal = [m.uci() for m in board.legal_moves]
            p = np.array([max(pol.get(u, 0.0), P_FLOOR) for u in legal])
            p /= p.sum()
            order = np.argsort(-p)
            rank = int(np.where(np.array(legal)[order] == r.played)[0][0])
            rows.append({"net": net, "pos_id": r.pos_id, "p_played": float(p[legal.index(r.played)]),
                         "rank": rank, "n_parsed": len(pol), "n_legal": len(legal)})
            if k % 2000 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
                new = pd.DataFrame(rows)
                done = pd.concat([done, new], ignore_index=True)
                done.to_parquet(PREDS, index=False)
                rows = []
        eng.close()


def _boot(x: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def summarise(args) -> None:
    pos = load_test()[["pos_id", "band", "phase", "tactical"]]
    pr = pd.read_parquet(PREDS).merge(pos, on="pos_id")
    pr["nll"] = -np.log(pr.p_played)
    pr["top1"] = (pr["rank"] == 0).astype(float)
    pr["top3"] = (pr["rank"] < 3).astype(float)
    OUT.mkdir(parents=True, exist_ok=True)

    full = pr.groupby("net").pos_id.nunique()
    nets = [n for n in NETS if full.get(n, 0) == len(pos)]
    matched = pr[pr.net == pr.band.map(MATCHED)]
    ours = pd.read_csv("results/test/by_band.csv")
    hier = ours[ours.model == "HIER_v2_plugin"].set_index("band_label")

    rows = []
    for b in range(7):
        label = f"{BAND_EDGES[b]}-{BAND_EDGES[b] + 199}"
        m = matched[matched.band == b]
        best_net = min(nets, key=lambda n: pr[(pr.net == n) & (pr.band == b)].nll.mean()) if nets else None
        best = pr[(pr.net == best_net) & (pr.band == b)] if best_net else m
        rows.append({"band": label, "n": len(m), "maia_net": MATCHED[b], "maia_nll": m.nll.mean(),
                     "maia_top1": m.top1.mean(), "maia_top3": m.top3.mean(),
                     "best_net": best_net, "best_top1": best.top1.mean(),
                     "hier_nll": hier.loc[label, "nll"], "hier_top1": hier.loc[label, "top1"],
                     "hier_top3": hier.loc[label, "top3"]})
    by_band = pd.DataFrame(rows)
    by_band.to_csv(OUT / "by_band.csv", index=False)

    lo, hi = _boot(matched.top1.to_numpy())
    nlo, nhi = _boot(matched.nll.to_numpy())
    m7 = pd.read_csv("results/test/overall.csv") if Path("results/test/overall.csv").exists() else None
    overall = {"maia_matched_nll": matched.nll.mean(), "nll_q05": nlo, "nll_q95": nhi,
               "maia_matched_top1": matched.top1.mean(), "top1_q05": lo, "top1_q95": hi,
               "maia_matched_top3": matched.top3.mean(), "n": len(matched)}
    pd.DataFrame([overall]).to_csv(OUT / "summary.csv", index=False)

    strata = []
    for name, mask in [("opening", matched.phase == "opening"), ("middlegame", matched.phase == "middlegame"),
                       ("endgame", matched.phase == "endgame"), ("tactical", matched.tactical),
                       ("quiet", ~matched.tactical)]:
        s = matched[mask]
        strata.append({"positions": name, "n": len(s), "maia_nll": s.nll.mean(), "maia_top1": s.top1.mean()})
    strata = pd.DataFrame(strata)

    every = pr[pr.net.isin(nets)].pivot_table(index="band", columns="net", values="top1", aggfunc="mean")
    every.index = [f"{BAND_EDGES[b]}" for b in every.index]

    lines = ["# Maia-1 on our test split\n",
             f"{len(matched):,} test positions. Maia-1 networks (lc0 0.32.1, one node, PolicyTemperature 1, "
             "real game history). Each band is scored with the net nearest its centre (capped at 1900, "
             "Maia-1's strongest). Same metrics as `results/test/summary.md`; intervals are 90% bootstrap "
             "over positions. Comparison only: no model choice depends on these numbers.\n",
             "## Overall (matched nets)\n",
             f"- Maia: NLL {overall['maia_matched_nll']:.4f} [{nlo:.4f}, {nhi:.4f}], top-1 "
             f"{overall['maia_matched_top1']:.4f} [{lo:.4f}, {hi:.4f}], top-3 {overall['maia_matched_top3']:.4f}",
             "- Ours, for reference (results/test): HIER_v2 (plug-in; by-band rows below) NLL 2.1859, top-1 0.3597, top-3 0.6394; "
             "M7 hybrid mixture K = 8 NLL 2.0648, top-1 0.3877, top-3 0.6577\n",
             "## By band\n", by_band.round(4).to_markdown(index=False), "",
             "## By position type (matched nets)\n", strata.round(4).to_markdown(index=False), "",
             "## Top-1 of every net on every band\n", every.round(4).to_markdown(), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--nets", type=int, nargs="+", default=NETS)
    p.add_argument("--limit", type=int, default=0, help="positions per band (for a quick check)")
    p.add_argument("--data", choices=["v2", "v3"], default="v2", help="v3: new-data positions, matched nets")
    p.add_argument("--ids", default="data/v3/final/ids.parquet", help="with --data v3: ids file (test role)")
    sub.add_parser("summarise")
    args = ap.parse_args()
    predict(args) if args.cmd == "predict" else summarise(args)


if __name__ == "__main__":
    main()
