"""Build the v3 demo bundle (web/public/model/) for src/ecp/web_v3.py.

    meta.json     features, standardiser, the official v3f posterior-mean weights (bands x cells x F,
                  exactly what the final evaluation used), B's parameters (fixed|B in params_full.npz),
                  one search evaluator per (band, cell) for rust/ecp_wasm, and the bots' Elo.
    weights.bin   100 posterior draws of the official weights (float32), for explanation intervals.
    pop.json.gz   opening popularity counts (gzipped JSON), trimmed to (pool, line) with >= --min-games games
                  (results/v3/pop_trim.md: 0.0006 nats at 2, 0.004 at 5 on validation).

Usage: python scripts/build_web_v3.py [--min-games 5] [--draws 100]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_search import FIT, rust_evaluators  # noqa: E402
from play_final import PARAMS, POP_INDEX  # noqa: E402
from ecp.v3features import OPENING_PLIES, STRONG_ELO, V3F_FEATURES, band_of  # noqa: E402

OUT = Path("web/public/model")


def pop_table(min_games: int) -> dict:
    """pools[pool][prefix] = [[san, count], ...] for every (pool, prefix) with >= min_games games.
    Same counting as build_v3.py (all opening games, mover band from the mover's Elo, 'strong' = both
    players >= 2200); the starting position is left out, as in the stored tables."""
    z = np.load(POP_INDEX)
    lines = pd.Series(z["lines"]).str.decode("ascii")
    we, be = z["white_elo"], z["black_elo"]
    strong = (we >= STRONG_ELO) & (be >= STRONG_ELO)
    toks = lines.str.split(" ", n=OPENING_PLIES)
    pools: dict = {}
    for k in range(1, OPENING_PLIES):  # prefix of k plies, next move = token k
        has = (toks.str.len() > k).to_numpy()
        prefix = toks[has].str[:k].str.join(" ")
        san = toks[has].str[k]
        mover = (we if k % 2 == 0 else be)[has]
        band = pd.Series(mover).map(lambda e: band_of(int(e)))
        df = pd.DataFrame({"prefix": prefix.to_numpy(), "san": san.to_numpy(), "band": band.to_numpy(),
                           "strong": strong[has]})
        for pool, sub in (("band", df[df.band.notna()]), ("strong", df[df.strong])):
            key = sub.band.astype(int).astype(str) if pool == "band" else pd.Series("strong", index=sub.index)
            cnt = sub.assign(pool=key.to_numpy()).groupby(["pool", "prefix", "san"]).size().rename("n").reset_index()
            tot = cnt.groupby(["pool", "prefix"]).n.transform("sum")
            cnt = cnt[tot >= min_games]
            for (pl, pre), g in cnt.groupby(["pool", "prefix"]):
                pools.setdefault(pl, {})[pre] = [[s, int(n)] for s, n in zip(g.san, g.n)]
        print(f"  popularity: {k} plies", flush=True)
    return {"min_games": min_games, "pools": pools}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-games", type=int, default=5)
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--skip-pop", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(FIT)
    assert list(z["features"]) == list(V3F_FEATURES)
    W = z["W_draws"].astype(np.float32)  # (S, bands, cells, F)
    Wm = z["W_draws"].mean(axis=0)
    rng = np.random.default_rng(0)
    draws = W[np.sort(rng.choice(len(W), a.draws, replace=False))]
    p = np.load(PARAMS)
    evs = [list(pm) + list(ps) + list(qm) + list(qs) for pm, ps, qm, qs in
           rust_evaluators(list(z["features"]), Wm, z["mean"], z["std"])]
    elo = pd.read_csv("results/v3/elo.csv")
    elo = elo[elo.model.str.startswith("v3f + B")]
    meta = {
        "features": list(V3F_FEATURES), "mean": z["mean"].tolist(), "std": z["std"].tolist(),
        "shape": list(draws.shape), "W_mean": Wm.tolist(), "max_depth": 3,
        "tau": np.exp(p["fixed|B|log_tau"]).tolist(), "beta": p["fixed|B|beta"].tolist(),
        "logit_rho": p["fixed|B|logit_rho"].tolist(), "evaluators": evs,
        "elo": {mode: [float(elo[(elo.band == b) & (elo["mode"] == mode)].elo.iloc[0]) for b in sorted(elo.band.unique())]
                for mode in ("top-3", "top move", "sampling")},
        "source": {"weights": str(FIT), "lookahead": f"{PARAMS} (fixed|B)", "elo": "results/v3/elo.csv"},
    }
    (OUT / "meta.json").write_text(json.dumps(meta))
    (OUT / "weights.bin").write_bytes(draws.astype("<f4").tobytes())
    print(f"meta.json, weights.bin ({draws.nbytes / 1e6:.2f} MB)", flush=True)
    if not a.skip_pop:
        pop = pop_table(a.min_games)
        f = OUT / "pop.json.gz"
        f.write_bytes(gzip.compress(json.dumps(pop, separators=(",", ":")).encode(), compresslevel=9, mtime=0))
        n = sum(len(v) for v in pop["pools"].values())
        print(f"pop.json.gz: {n:,} lines, {f.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
