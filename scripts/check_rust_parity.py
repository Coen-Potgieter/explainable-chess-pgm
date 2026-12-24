"""Check the Rust port (ecp_core, docs/design.md §3.8) against the Python reference, level by level.

Positions: M10-subsample FENs plus positions reached by random play from them (more checks,
en passant, castling and promotions than real games give), plus hand-made edge cases.

Levels (each counts positions with any mismatch):
  1 moves    legal moves (order), captures (order), moves after a null move, check / game over
  2 features φ̃ (exact up to 1e-9) and ψ for every legal move
  3 resolve  resolve_pv value and line
  4 search   searched_moves (k = 6) as a set, with random last-capture squares
  5 b_values search_b.b_values, depth 1 full width, depth 1 and 2 with candidates (fewer positions)

Usage: python scripts/check_rust_parity.py [--n 3000] [--nb 150] [--seed 0]
Writes results/v3/rust_parity.md.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import chess
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ecp_core  # noqa: E402
from ecp.lookahead import move_features, root_balance  # noqa: E402
from ecp.search import resolve_pv  # noqa: E402
from ecp.search_b import Evaluator, b_values, phi_tilde, searched_moves  # noqa: E402

FIT = Path("data/v3/fits/r2f_v3f_six.npz")
EDGE = [
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",                      # castling both sides
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    "r3k2r/8/8/8/1b6/8/8/R3K2R w KQkq - 0 1",                    # castling through attack
    "8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1",                         # en passant
    "8/8/8/8/k2Pp2Q/8/8/4K3 b - d3 0 1",                         # en passant skewered on the rank
    "8/8/8/1k6/3Pp3/8/8/4KB2 b - d3 0 1",
    "4k3/8/8/2KPp3/8/8/8/8 w - e6 0 1",
    "8/2P5/8/8/8/8/5p2/K6k w - - 0 1",                           # promotions
    "1n2k3/2P5/8/8/8/8/8/4K3 w - - 0 1",                         # capture-promotion
    "4k3/8/8/8/8/8/4q3/4K3 w - - 0 1",                           # in check
    "4k3/8/8/8/8/5n2/8/r3K3 w - - 0 1",                          # double check
    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",                            # stalemate
    "6rk/5Npp/8/8/8/8/8/6K1 b - - 0 1",                          # smothered mate
    "8/8/8/8/8/8/k7/2K1N3 w - - 0 1",                            # insufficient material
    "4k3/8/8/8/8/8/8/4K2R w K - 149 120",                        # 75-move rule edge
    "4k3/8/8/8/8/8/8/4K2R w K - 150 120",
    "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2",
]


def evaluators():
    z = np.load(FIT)
    feats, W, mean, std = list(z["features"]), z["W_draws"].mean(axis=0), z["mean"], z["std"]
    return feats, W, mean, std


def to_rust(ev: Evaluator):
    idx = {n: i for i, n in enumerate(ev.phi_names)}
    order = [idx[n] for n in ecp_core.PHI]
    return ([float(x) for x in ev.phi_mean[order]], [float(x) for x in ev.phi_scale[order]],
            [float(x) for x in ev.psi_mean], [float(x) for x in ev.psi_scale])


def positions(n: int, rng: random.Random) -> list[str]:
    ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
    pos = pd.read_parquet("data/v3/old/processed/positions", columns=["pos_id", "fen", "split"])
    fens = pos[pos.pos_id.isin(ids) & (pos.split == "val")].fen.tolist()
    rng.shuffle(fens)
    out = list(EDGE)
    for fen in fens[: n // 2]:
        out.append(fen)
        b = chess.Board(fen)
        for _ in range(rng.randint(1, 12)):  # random play: more checks, captures, promotions
            ms = list(b.legal_moves)
            if not ms:
                break
            caps = [m for m in ms if b.is_capture(m) or m.promotion or b.gives_check(m)]
            b.push(rng.choice(caps) if caps and rng.random() < 0.6 else rng.choice(ms))
        out.append(b.fen())
    return out[:n + len(EDGE)]


def py_after_null(b: chess.Board) -> list[str]:
    nb = b.copy(stack=False)
    nb.push(chess.Move.null())
    return [m.uci() for m in nb.legal_moves]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--nb", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    feats, W, mean, std = evaluators()
    fens = positions(a.n, rng)
    bad = {k: [] for k in ["moves", "features", "resolve", "search", "b_d1full", "b_d1cand", "b_d2cand"]}
    n_checked = dict.fromkeys(bad, 0)
    maxdiff = {"phi": 0.0, "psi": 0.0, "b_vals": 0.0}
    t0 = time.time()
    for i, fen in enumerate(fens):
        b = chess.Board(fen)
        band, cell = rng.randrange(W.shape[0]), rng.randrange(W.shape[1])
        ev = Evaluator.from_fit(feats, W[band, cell], mean, std)
        evr = to_rust(ev)
        # 1 moves
        n_checked["moves"] += 1
        py_moves = [m.uci() for m in b.legal_moves]
        ok = (ecp_core.legal_moves(fen) == py_moves
              and ecp_core.legal_captures(fen) == [m.uci() for m in b.generate_legal_captures()]
              and ecp_core.legal_after_null(fen) == py_after_null(b)
              and ecp_core.status(fen) == (b.is_check(), b.is_game_over(), b.is_insufficient_material()))
        if ok:
            for m in b.legal_moves:
                b.push(m)
                after = [x.uci() for x in b.legal_moves]
                b.pop()
                if ecp_core.legal_after(fen, m.uci()) != after:
                    ok = False
                    break
        if not ok:
            bad["moves"].append(fen)
            continue
        # 2 features: φ̃ of this position from both sides, ψ of every move
        n_checked["features"] += 1
        rb = root_balance(b)
        ok = True
        if abs(ecp_core.root_balance(fen) - rb) > 0:
            ok = False
        for us in (chess.WHITE, chess.BLACK):
            p = phi_tilde(b, us, rb, ev.phi_names)
            pr = dict(zip(ecp_core.PHI, ecp_core.phi(fen, us, rb)))
            d = max(abs(pr[n] - x) for n, x in zip(ev.phi_names, p))
            maxdiff["phi"] = max(maxdiff["phi"], d)
            ok &= d <= 1e-9
        last = rng.choice([None] + [m.to_square for m in b.legal_moves if b.is_capture(m)] or [None])
        for m in b.legal_moves:
            d = max(abs(x - y) for x, y in zip(move_features(b, m, last), ecp_core.move_features(fen, m.uci(), last)))
            maxdiff["psi"] = max(maxdiff["psi"], d)
            ok &= d == 0
        if not ok:
            bad["features"].append(fen)
        # 3 resolve
        n_checked["resolve"] += 1
        v, line = resolve_pv(b)
        vr, liner = ecp_core.resolve_pv(fen)
        if v != vr or [m.uci() for m in line] != liner:
            bad["resolve"].append(fen)
        # 4 searched moves (only meaningful when the game is not over)
        if py_moves:
            n_checked["search"] += 1
            sp = {m.uci() for m in searched_moves(b, ev, 6, last)}
            if sp != set(ecp_core.searched_moves(fen, evr, 6, last)):
                bad["search"].append(fen)
        # 5 b_values on the first nb positions
        if i < a.nb:
            for name, depth, k in [("b_d1full", 1, None), ("b_d1cand", 1, 6)] + ([("b_d2cand", 2, 6)] if i < a.nb // 3 else []):
                n_checked[name] += 1
                ms, v0, lv = b_values(b, ev, depth, k)
                msr, v0r, lvr = ecp_core.b_values(fen, evr, depth, k)
                ok = [m.uci() for m in ms] == msr and len(lv) == len(lvr)
                if ok:
                    d = max([abs(x - y) for x, y in zip(v0, v0r)] + [0.0])
                    for x, y in zip(lv, lvr):
                        ok &= len(x) == len(y)
                        if ok:
                            d = max([d] + [abs(p - q) for p, q in zip(sorted(x), sorted(y))])
                    maxdiff["b_vals"] = max(maxdiff["b_vals"], d)
                    ok &= d <= 1e-9
                if not ok:
                    bad[name].append(fen)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1:,}/{len(fens):,} ({time.time() - t0:.0f}s)", flush=True)

    lines = ["# Rust port vs Python reference: parity check", "",
             f"{len(fens):,} positions ({len(EDGE)} edge cases, M10 validation FENs and positions after random play from them), "
             f"seed {a.seed}. A position counts as a mismatch if anything differs.", "",
             "| level | positions checked | mismatches |", "|:--|--:|--:|"]
    for k in bad:
        lines.append(f"| {k} | {n_checked[k]:,} | {len(bad[k]):,} |")
    lines += ["", f"Largest absolute difference: φ̃ {maxdiff['phi']:.2e}, ψ {maxdiff['psi']:.2e}, "
              f"b_values leaves {maxdiff['b_vals']:.2e}.", ""]
    for k, v in bad.items():
        if v:
            lines += [f"First {k} mismatches:", ""] + [f"- `{f}`" for f in v[:5]] + [""]
    text = "\n".join(lines) + "\n"
    print(text)
    Path("results/v3/rust_parity.md").write_text(text)


if __name__ == "__main__":
    main()
