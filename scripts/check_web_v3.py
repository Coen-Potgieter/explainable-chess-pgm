"""The demo's Python API (src/ecp/web_v3.py) must reproduce the final model exactly.

On n random test positions (replayed from their games) and every band, compares web_v3's move
log-probabilities with play_final.Model (itself checked against the final evaluation). The search is
the native extension standing in for the WebAssembly module (same Rust code; scripts/check_wasm.mjs
checks that one), and popularity uses the full counts here (the demo trims them; pop_trim.py).

Usage: python scripts/check_web_v3.py [--n 20]
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chess.pgn  # noqa: E402
import play_final as pf  # noqa: E402
from b_search import _rs  # noqa: E402
from ecp import web_v3  # noqa: E402

MODEL_DIR = Path("web/public/model")


def native_search(evs):
    import ecp_core
    sel = [pf.parse_sel_mode(m) for m in pf.B_MODES]

    def search(fen: str, ev_idx: int, max_depth: int) -> str:
        depths, moves, v0 = [], None, None
        for depth, reply, follow in sel[:max_depth]:
            r = ecp_core.b_values_sel_batch([fen], [ev_idx], evs, depth, _rs(reply), _rs(follow), 1)
            moves, v0 = r[1], np.frombuffer(r[2], np.float32).tolist()
            n = np.frombuffer(r[3], np.uint32)
            vals = np.frombuffer(r[4], np.float32).tolist()
            per, i = [], 0
            for k in n:
                per.append(vals[i:i + k])
                i += k
            depths.append({"vals": per, "lines": [[] for _ in per]})
        return json.dumps({"moves": moves, "v0": v0, "depths": depths})
    return search


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    meta = (MODEL_DIR / "meta.json").read_text()
    web_v3.init(meta, (MODEL_DIR / "weights.bin").read_bytes())
    m = json.loads(meta)
    evs = [(e[:20], e[20:40], e[40:56], e[56:72]) for e in m["evaluators"]]
    web_v3.set_search(native_search(evs))
    ref = pf._model(True)
    web_v3.MODEL.tables = pf._TABLES  # full counts, as the final evaluation
    pos = pd.read_parquet("data/v3/processed/positions", columns=["pos_id", "game_id", "split", "ply", "fen"])
    pos = pos[pos.split == "test"].sample(a.n, random_state=1)
    games = pd.read_parquet("data/v3/interim/games.parquet", columns=["game_id", "movetext"]).set_index("game_id")
    worst = 0.0
    for r in pos.itertuples():
        g = chess.pgn.read_game(io.StringIO(games.movetext[r.game_id]))
        hist = list(g.mainline_moves())[:r.ply]
        board = g.board()
        for mv in hist:
            board.push(mv)
        hj = json.dumps([mv.uci() for mv in hist])
        for band in range(7):
            v = web_v3._bv(chess.STARTING_FEN, hj, band)
            moves, lp = ref.logp(board, hist, band)
            assert [mv.uci() for mv in moves] == [mv.uci() for mv in v.pos.moves]
            worst = max(worst, float(np.abs(v.logp - lp).max()))
        json.loads(web_v3.why(chess.STARTING_FEN, hj, 3, v.pos.moves[0].uci(), v.pos.moves[-1].uci()))
        json.loads(web_v3.contrast(chess.STARTING_FEN, hj, 1, 5))
    print(f"web_v3 vs play_final on {a.n} test positions x 7 bands: max |log p| diff {worst:.2e}", flush=True)
    print("WEB PARITY OK" if worst < 1e-4 else "WEB PARITY FAILED", flush=True)
    sys.exit(0 if worst < 1e-4 else 1)


if __name__ == "__main__":
    main()
