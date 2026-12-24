"""Variant A (our material-only search) vs C (Stockfish) as calculation features on top of v3f,
on the M10 subsample (docs/design.md §3.6). Same recipe as scripts/run_m10.py: per-band MLE,
L2 1e-4, 10,500 train / 7,000 validation positions.

Needs data/v3/search/A_d{k}.parquet (scripts/own_search.py), the Stockfish evals of M10, and the
v3f columns in data/v3/old/processed (scripts/add_v3r.py --root data/v3/old/processed).
Writes results/v3/search_A.md/.csv/.json.

Usage: python scripts/compare_search.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_m10 import BLUNDER, L2, LOSS_CLIP, boot_gain, calc_features, scored  # noqa: E402
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402
from ecp.v3features import V3F_FEATURES  # noqa: E402

ROOT = Path("data/v3/old/processed")
SEARCH = Path("data/v3/search")
OUT = Path("results/v3")
A_DEPTHS, SF_DEPTHS = [1, 2, 3], [1, 2, 4, 6, 10]


def a_features(d, k: int) -> np.ndarray:
    ev = pd.read_parquet(SEARCH / f"A_d{k}.parquet").set_index(["pos_id", "move"])["loss"]
    loss = ev.reindex(pd.MultiIndex.from_frame(d.moves)).to_numpy(float)
    assert not np.isnan(loss).any(), f"A_d{k} is missing moves"
    loss = np.clip(loss, 0, LOSS_CLIP)
    return np.stack([loss, (loss >= BLUNDER).astype(float)], 1)


def main() -> None:
    ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
    data = {}
    for s in ("train", "val"):
        d = load(s, root=ROOT, features=list(V3F_FEATURES))
        data[s] = scored(d.subset(d.pos.pos_id.isin(ids).to_numpy()))
    tr, va = data["train"], data["val"]
    print(f"train {tr.n_pos:,}, val {va.n_pos:,}", flush=True)
    calc = {"v3f": None}
    calc |= {f"A_d{k}": (lambda d, k=k: a_features(d, k)) for k in A_DEPTHS}
    calc |= {f"SF_d{k}": (lambda d, k=k: calc_features(d, k)) for k in SF_DEPTHS}
    bt, bv = tr.pos.band.to_numpy(), va.pos.band.to_numpy()
    res, rows, weights = {}, [], []
    for name, fn in calc.items():
        Xtr, Xva = tr.X, va.X
        if fn is not None:
            Xtr, Xva = np.hstack([Xtr, fn(tr)]), np.hstack([Xva, fn(va)])
        sc = Standardizer.fit(Xtr)
        m = fit_clogit(sc.transform(Xtr), tr.seg, tr.chosen_row, bt, N_BANDS, list(range(Xtr.shape[1])), l2=L2)
        r = per_position_metrics(m.utilities(sc.transform(Xva), bv[va.seg]), va.seg, va.chosen_row)
        r["phase"] = va.pos.phase.to_numpy()
        res[name] = r
        if fn is not None:
            for b in range(N_BANDS):
                weights.append({"model": name, "band": BAND_EDGES[b], "per_pawn_lost": m.W[b, -2] / sc.std[-2],
                                "blunder_indicator": m.W[b, -1] / sc.std[-1]})
        print(f"  {name}: nll {r.nll.mean():.4f} top1 {r.top1.mean():.3f}", flush=True)
    rng = np.random.default_rng(0)
    g = va.pos.game_id.to_numpy()
    for name, r in res.items():
        row = {"model": name, "nll": r.nll.mean(), "top1": r.top1.mean()}
        for ph in ("opening", "middlegame", "endgame"):
            row[f"nll_{ph}"] = r.nll[r.phase == ph].mean()
        if name != "v3f":
            row["gain_vs_v3f"], row["lo"], row["hi"] = boot_gain(res["v3f"].nll.to_numpy(), r.nll.to_numpy(), g, rng)
        rows.append(row)
    pairs = [("SF_d1", "A_d1"), ("SF_d2", "A_d2"), ("SF_d4", "A_d3")]
    share = [{"stockfish": s, "ours": a, "share_of_gain": float((res["v3f"].nll - res[a].nll).mean()
                                                             / (res["v3f"].nll - res[s].nll).mean())} for s, a in pairs]
    df, w = pd.DataFrame(rows), pd.DataFrame(weights)
    aversion = w.pivot(index="band", columns="model", values="per_pawn_lost")[[k for k in calc if k != "v3f"]]
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "search_A.csv", index=False)
    w.to_csv(OUT / "search_A_weights.csv", index=False)
    (OUT / "search_A.json").write_text(json.dumps({"root": str(ROOT), "l2": L2, "clip": LOSS_CLIP, "blunder": BLUNDER,
                                                   "train": tr.n_pos, "val": va.n_pos, "share": share}, indent=1))
    lines = ["# Own material-only search (A) vs Stockfish (C), on top of v3f\n",
             f"M10 subsample: train {tr.n_pos:,}, validation {va.n_pos:,} positions (old data). Per-band MLE, L2 1e-4. "
             "Each model adds two features (pawns lost vs the best move at depth k, clipped at 15; loss ≥ 3). "
             "gain = NLL improvement over v3f (positive = better), 90% interval resampling games.\n",
             df.round(4).to_markdown(index=False), "",
             "## Share of Stockfish's gain recovered by our search\n", pd.DataFrame(share).round(3).to_markdown(index=False), "",
             "## Aversion per pawn lost (raw weight, by band)\n", aversion.round(3).to_markdown(), ""]
    (OUT / "search_A.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    import os
    os._exit(0)
