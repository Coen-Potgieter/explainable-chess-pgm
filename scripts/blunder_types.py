"""What kind of blunders does the model find plausible? (diagnostic, step 2 of the blunder discussion)

Candidate final model (B + careless) on the 7,000 Stockfish-scored validation positions.
"Excess" blunders: blunder moves (Lichess's rule) with model probability >= 5% in positions where
the human played a non-blunder: the mass a sampling bot puts on mistakes the human avoided. For
comparison, the blunders humans actually played. Up to --per-band of each per band (seed 0).

For each blunder, Stockfish (depth --depth) on the position after it gives the refutation line.
Classified by how the punishment arrives, material counted from the blunderer's side (P 1, N/B 3,
R 5, Q 9) along the line:
- mate: the line ends in mate (or Stockfish reports one);
- material at ply k: the blunderer is first down >= 2 points at ply k of the line (ply 1 = the
  opponent's reply) and still is at the end;
- promotion: no lasting material loss by that count, but the line contains a promotion;
- no material: none of the above (king safety, piece activity, endgame technique, ...).
The opponent's first reply is tagged capture / check / quiet, and as a fork if after it the
replying piece attacks two or more of the blunderer's pieces worth >= 3 (or the king and one).
Our search reaches 3 plies after the root move (plus captures at the leaves), so losses landing
at plies 1-3 are within its horizon.

Usage: python scripts/blunder_types.py [--per-band 40] [--depth 16]
Writes results/v3/blunder_types.md/.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess
import chess.engine
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_b  # noqa: E402
import fit_latent as fl  # noqa: E402
from blunders_final import wc  # noqa: E402
from fit_b import BData  # noqa: E402
from compare_search import ROOT  # noqa: E402
from run_m10 import L2, scored  # noqa: E402
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402
from ecp.v3features import V3F_FEATURES  # noqa: E402

OUT = Path("results/v3")
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def material(b: chess.Board, side: bool) -> int:
    return sum(VAL[p.piece_type] * (1 if p.color == side else -1) for p in b.piece_map().values())


def is_fork(b: chess.Board, reply: chess.Move, victim: bool) -> bool:
    """After `reply` (already pushed on b), does the moved piece attack >= 2 valuable victim pieces?"""
    hit = 0
    for sq in b.attacks(reply.to_square):
        p = b.piece_at(sq)
        if p and p.color == victim and (p.piece_type == chess.KING or VAL[p.piece_type] >= 3):
            hit += 1
    return hit >= 2


def classify(fen: str, uci: str, eng: chess.engine.SimpleEngine, depth: int) -> dict:
    b = chess.Board(fen)
    me = b.turn
    b.push(chess.Move.from_uci(uci))
    info = eng.analyse(b, chess.engine.Limit(depth=depth))
    pv = info.get("pv", [])
    score = info["score"].pov(me)
    row = {"reply": "", "fork": False, "type": "no material", "ply": np.nan, "line": " ".join(m.uci() for m in pv[:8])}
    if not pv:
        return row
    r = pv[0]
    row["reply"] = "capture" if b.is_capture(r) else "check" if b.gives_check(r) else "quiet"
    m0 = material(b, me)
    seq, promo = [], False
    x = b.copy()
    for mv in pv:
        promo |= mv.promotion is not None
        x.push(mv)
        seq.append(material(x, me) - m0)
        if mv is r:
            row["fork"] = is_fork(x, r, me)
    if score.is_mate() and score.mate() < 0 or x.is_checkmate():
        row["type"], row["ply"] = "mate", len(pv)
    elif seq and seq[-1] <= -2:
        k = next(i for i, v in enumerate(seq) if v <= -2 and all(w <= -2 for w in seq[i:]))
        row["type"], row["ply"] = "material", k + 1
    elif promo:
        row["type"] = "promotion"
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-band", type=int, default=40)
    ap.add_argument("--depth", type=int, default=16)
    a = ap.parse_args()
    fit_b.SUFFIX = "_rs"
    ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
    data = {}
    for s in ("train", "val"):
        d = load(s, root=ROOT, features=list(V3F_FEATURES))
        data[s] = scored(d.subset(d.pos.pos_id.isin(ids).to_numpy()))
    tr, va = data["train"], data["val"]
    sc = Standardizer.fit(tr.X)
    Xtr, Xva = sc.transform(tr.X), sc.transform(va.X)
    base = fit_clogit(Xtr, tr.seg, tr.chosen_row, tr.pos.band.to_numpy(), N_BANDS, list(V3F_FEATURES), l2=L2)
    spec = fl.Spec("B+temp", 2, len(V3F_FEATURES))
    p, _ = fl.fit(BData(tr, Xtr, fl.B_MODES), spec, base.W, 0)
    P = np.exp(np.asarray(fl.row_logp(BData(va, Xva, fl.B_MODES), spec, p), np.float64))

    ev = pd.read_parquet("data/processed/engine/evals.parquet").set_index(["pos_id", "move"])
    cp = ev["cp"].reindex(pd.MultiIndex.from_frame(va.moves)).to_numpy(float)
    seg, n = va.seg, va.n_pos
    w = wc(cp)
    best = np.full(n, -np.inf)
    np.maximum.at(best, seg, w)
    blunder = (best[seg] - w) >= 0.3
    chosen = np.zeros(len(seg), bool)
    chosen[va.chosen_row] = True
    human_ok = ~blunder[va.chosen_row]
    band = va.pos.band.to_numpy()
    fens = pd.read_parquet("data/v3/old/processed/positions", columns=["pos_id", "fen", "phase"]).set_index("pos_id")
    rng = np.random.default_rng(0)
    groups = {"excess (model p >= 5%, human avoided)": blunder & (P >= 0.05) & human_ok[seg],
              "human blunders (played)": blunder & chosen}
    tasks = []
    for gname, mask in groups.items():
        for b in range(N_BANDS):
            rows = np.flatnonzero(mask & (band[seg] == b))
            for i in rng.choice(rows, min(a.per_band, len(rows)), replace=False):
                pid, mv = va.moves.pos_id.iat[i], va.moves.move.iat[i]
                tasks.append({"group": gname, "band": BAND_EDGES[b], "pos_id": pid, "move": mv, "p": P[i],
                              "phase": fens.at[pid, "phase"], "best_wc": best[seg[i]]})
    eng = chess.engine.SimpleEngine.popen_uci("stockfish")
    eng.configure({"Threads": 8, "Hash": 256})
    out = []
    for j, t in enumerate(tasks, 1):
        out.append({**t, **classify(fens.at[t["pos_id"], "fen"], t["move"], eng, a.depth)})
        if j % 50 == 0:
            print(f"{j}/{len(tasks)}", flush=True)
    eng.quit()
    df = pd.DataFrame(out)
    df.to_csv(OUT / "blunder_types.csv", index=False)

    def kind(r):
        if r.type == "material":
            return "material, ply 1" if r.ply == 1 else "material, plies 2-3" if r.ply <= 3 else "material, plies 4+"
        return r.type
    df["kind"] = df.apply(kind, axis=1)
    df["tier"] = np.where(df.band >= 1800, "1800-2200", "1000-1600")
    order = ["material, ply 1", "material, plies 2-3", "material, plies 4+", "mate", "promotion", "no material"]
    tab = (df.groupby(["group", "tier"]).kind.value_counts(normalize=True).unstack().reindex(columns=order).fillna(0) * 100).round(0)
    tab["n"] = df.groupby(["group", "tier"]).size()
    rep = (df.groupby(["group", "tier"]).reply.value_counts(normalize=True).unstack().fillna(0) * 100).round(0)
    rep["fork"] = (df.groupby(["group", "tier"]).fork.mean() * 100).round(0)
    ph = (df.groupby(["group", "tier"]).phase.value_counts(normalize=True).unstack().fillna(0) * 100).round(0)
    ex = df[(df.group.str.startswith("excess")) & (df.band >= 1800)].sort_values("p", ascending=False).head(12)
    md = ["# What kind of blunders does the model find plausible? (diagnostic)\n",
          f"`scripts/blunder_types.py`, candidate final model (B + careless), validation. Up to {a.per_band} per band and "
          f"group; Stockfish depth {a.depth} on the position after the blunder gives the refutation line. Material is "
          "from the blunderer's side (P 1, N/B 3, R 5, Q 9); 'material, ply k': first down >= 2 points at ply k of the "
          "line (ply 1 = the opponent's reply) and still down at its end. Our search reaches 3 plies after the move.\n",
          "## How the punishment arrives (percent of blunders)\n", tab.to_markdown(), "",
          "## The opponent's first reply (percent) and forks\n", rep.to_markdown(), "",
          "## Phase (percent)\n", ph.to_markdown(), "",
          "## Examples: the model's most plausible excess blunders at 1800-2200\n",
          ex[["band", "pos_id", "move", "p", "kind", "reply", "fork", "line"]].round(3).to_markdown(index=False), ""]
    (OUT / "blunder_types.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
