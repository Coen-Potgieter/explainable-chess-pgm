"""(Legacy demo, web/legacy/.) Build the browser demo's model bundle and example gallery (M8).

* web/model/meta.json + weights.bin: 100 posterior draws of the v2 hierarchical W (from
  results/m3/posterior.npz, fitted on train) and the train standardiser.
* web/model/examples.json: validation positions (never test) where the 1200-1399 and
  2000-2199 bands disagree on the most likely move, the top driver of the contrast is credible,
  and both bands are fairly decisive. At most two per top-driver feature, for variety.
* web/py/ecp/: copies of the research code the demo runs in Pyodide.

Run after run_m3.py:  .venv/bin/python scripts/build_web.py
"""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path

import chess.pgn
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp import web_api  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.features import FEATURES  # noqa: E402

WEB = Path("web/legacy")  # the previous demo (v2 model); the current one is built by build_web_v3.py
N_DRAWS = 100
WEAK, STRONG = 1, 5
N_EXAMPLES = 14


def previous_move(movetext: str, ply: int) -> tuple[str, list[str]]:
    """FEN before ply-1 and the move played at ply-1 (so the demo knows the last capture)."""
    game = chess.pgn.read_game(io.StringIO(movetext))
    board = game.board()
    moves = list(game.mainline_moves())
    for m in moves[: ply - 1]:
        board.push(m)
    return board.fen(), [moves[ply - 1].uci()]


def main() -> None:
    (WEB / "model").mkdir(parents=True, exist_ok=True)
    train = load("train")
    sc = Standardizer.fit(train.X)
    W = np.load("results/m3/posterior.npz")["W_draws"]
    W = W[np.linspace(0, len(W) - 1, N_DRAWS).round().astype(int)].astype("<f4")
    meta = {"features": FEATURES, "shape": list(W.shape), "mean": sc.mean.tolist(), "std": sc.std.tolist(),
            "bands": web_api.BAND_LABELS, "phases": web_api.PHASES,
            "identified": np.load("results/m3/identified_cells.npy").tolist(),
            "source": "results/m3/posterior.npz (hierarchical v2, SVI, fitted on train)"}
    (WEB / "model" / "meta.json").write_text(json.dumps(meta))
    (WEB / "model" / "weights.bin").write_bytes(W.tobytes())
    del train

    dst = WEB / "py" / "ecp"
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("__init__.py", "features.py", "explain.py", "web_api.py"):
        shutil.copy(Path("src/ecp") / f, dst / f)

    # Example gallery from validation.
    web_api.init(json.dumps(meta), W.tobytes())
    val = load("val")
    val.X = sc.transform(val.X)
    Wm = W.mean(0)
    rp = val.pos["phase_idx"].to_numpy()
    rng = np.random.default_rng(0)
    cand = rng.permutation(np.flatnonzero((val.pos["ply"] >= 4).to_numpy()))[:6000]
    games = pd.read_parquet("data/interim/games.parquet", columns=["game_id", "movetext"]).set_index("game_id")
    picked, per_feature = [], {}
    starts = np.searchsorted(val.seg, np.arange(val.n_pos))
    ends = np.searchsorted(val.seg, np.arange(val.n_pos), side="right")
    for i in cand:
        X = val.X[starts[i]:ends[i]]
        pw, ps = (np.exp(X @ Wm[b, rp[i]] - (X @ Wm[b, rp[i]]).max()) for b in (WEAK, STRONG))
        pw, ps = pw / pw.sum(), ps / ps.sum()
        if pw.argmax() == ps.argmax() or pw.max() < 0.3 or ps.max() < 0.3:
            continue
        row = val.pos.iloc[i]
        fen0, hist = previous_move(games.loc[row["game_id"], "movetext"], int(row["ply"]))
        res = json.loads(web_api.analyse(fen0, json.dumps(hist), WEAK, STRONG))
        con = res.get("contrast")
        if not con or not con["terms"][0]["credible"] or not con["terms"][0]["identified"]:
            continue
        top = con["terms"][0]["feature"]
        if per_feature.get(top, 0) >= 2:
            continue
        per_feature[top] = per_feature.get(top, 0) + 1
        picked.append({"fen": fen0, "history": hist, "phase": res["phase"], "band": int(row["band"]),
                       "played": row["played"], "weak": con["san_weak"], "strong": con["san_strong"],
                       "driver": con["terms"][0]["phrase"], "pos_id": row["pos_id"]})
        print(len(picked), row["pos_id"], con["san_weak"], "->", con["san_strong"], top, flush=True)
        if len(picked) >= N_EXAMPLES:
            break
    (WEB / "model" / "examples.json").write_text(json.dumps(picked, indent=1))
    print(f"wrote {len(picked)} examples; bundle {W.nbytes / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
