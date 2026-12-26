"""What does trimming the opening popularity tables cost? (demo, docs/demo.md)

The exact popularity features need counts for every opening line in the 10M opening games (an 800 MB
index), too big for the browser. A trimmed table keeps a (pool, line) only if it has at least
`min_games` games; rarer lines count as out of book for that pool (features 0, as in training for
lines outside the tables).

1. Cost: the final model (official v3f fixed + B, params_full.npz) and the official v3f on the 7,000
   check (validation) positions, popularity recomputed with each cutoff; paired NLL change against
   the exact counts (cutoff 1), 90% intervals resampling games.
2. Size: rows (pool, line, next move) kept at each cutoff over all lines of the 10M games.

Usage: python scripts/pop_trim.py [--cutoffs 1 2 5 10 20 50 100]
Writes results/v3/pop_trim.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_b  # noqa: E402
import fit_latent as fl  # noqa: E402
from final_eval import FINAL, OFFICIAL, bdata, load_role, official_u  # noqa: E402
from play_final import POP_INDEX, OnDemandTables  # noqa: E402
from ecp.dataset import Standardizer  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.v3data import cluster_boot, weighted_mean  # noqa: E402
from ecp.v3features import OPENING_PLIES, STRONG_ELO, V3F_FEATURES, band_of  # noqa: E402

OUT = Path("results/v3")


def pop_columns(d, tables: OnDemandTables, cutoff: int) -> tuple[np.ndarray, np.ndarray]:
    """(m_pop_band, m_pop_gap) per row of d with tables trimmed at `cutoff` games per (pool, line)."""
    pre = pd.read_parquet("data/v3/processed/prefixes.parquet").set_index("pos_id").prefix
    band = np.zeros(len(d.seg))
    strong = np.zeros(len(d.seg))
    start = np.r_[0, np.cumsum(np.bincount(d.seg, minlength=d.n_pos))]
    for i, r in enumerate(d.pos.itertuples()):
        if not (0 < r.ply < OPENING_PLIES):  # ply 0 was always out of book (see play_final)
            continue
        prefix = pre[r.pos_id]
        board = chess.Board(r.fen)
        rows = range(start[i], start[i + 1])
        sans = [board.san(chess.Move.from_uci(d.moves.move.iat[j])) for j in rows]
        pools = tables._pools(prefix)
        for pool, out in ((band_of(int(r.mover_elo)), band), ("strong", strong)):
            t = pools.get(pool)
            if not t:
                continue
            n = sum(t.values())
            if n < cutoff:
                continue
            out[start[i]:start[i + 1]] = [np.log((t.get(s, 0) + 1) / (n + len(sans))) for s in sans]
    return band, strong - band


def sizes(cutoffs: list[int]) -> pd.DataFrame:
    """Rows (pool, line, next move) and lines (pool, line) kept per cutoff, over all opening lines."""
    z = np.load(POP_INDEX)
    lines = pd.Series(z["lines"]).str.decode("ascii")
    we, be = z["white_elo"], z["black_elo"]
    strong = (we >= STRONG_ELO) & (be >= STRONG_ELO)
    toks = lines.str.split(" ", n=OPENING_PLIES)
    acc = {c: [0, 0] for c in cutoffs}
    prev = None
    for k in range(1, OPENING_PLIES + 1):
        cur = toks.str[:k].str.join(" ")
        has = toks.str.len() >= k
        if prev is not None:  # tables for prefixes of k-1 plies, next move = token k-1
            mover = we if (k - 1) % 2 == 0 else be
            mb = pd.Series(mover).map(lambda e: band_of(int(e)))
            df = pd.DataFrame({"prefix": prev, "line": cur, "band": mb, "strong": strong})[has]
            for pool, sub in (("band", df[df.band.notna()].assign(pool=lambda x: x.band.astype(int).astype(str))),
                              ("strong", df[df.strong].assign(pool="strong"))):
                n_line = sub.groupby(["pool", "prefix"]).size()
                n_next = sub.groupby(["pool", "prefix"]).line.nunique()
                for c in cutoffs:
                    keep = n_line >= c
                    acc[c][0] += int(keep.sum())
                    acc[c][1] += int(n_next[keep].sum())
        prev = cur
        print(f"  sizes: ply {k}", flush=True)
    return pd.DataFrame([{"min games": c, "lines kept": v[0], "rows kept": v[1]} for c, v in acc.items()])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoffs", nargs="+", type=int, default=[1, 2, 5, 10, 20, 50, 100])
    ap.add_argument("--skip-sizes", action="store_true")
    ap.add_argument("--sizes-only", action="store_true")
    a = ap.parse_args()
    if a.sizes_only:
        sz = sizes(a.cutoffs)
        (OUT / "pop_trim_sizes.md").write_text(sz.to_markdown(index=False) + "\n")
        print(sz.to_markdown(index=False), flush=True)
        return
    import jax.numpy as jnp
    fit_b.SUFFIX = "_rs_final"
    z = np.load(FINAL / "params_full.npz")
    sc = Standardizer(z["sc_mean"], z["sc_std"])
    spec = fl.Spec("B", 1, len(V3F_FEATURES))
    p = {k: jnp.asarray(z[f"fixed|B|{k}"]) for k in spec.shapes}
    zo = np.load(OFFICIAL)
    official = (zo["W_draws"].mean(axis=0), zo["mean"], zo["std"])
    ids = pd.read_parquet(FINAL / "ids.parquet")
    d = load_role(ids, "check", False)
    pos = pd.read_parquet("data/v3/processed/positions", columns=["pos_id", "mover_elo"]).set_index("pos_id")
    d.pos["mover_elo"] = pos.mover_elo.reindex(d.pos.pos_id).to_numpy()
    tables = OnDemandTables()
    ib, ig = V3F_FEATURES.index("m_pop_band"), V3F_FEATURES.index("m_pop_gap")
    X0 = d.X.copy()
    w, g = d.pos.w.to_numpy(), d.pos.game_id.to_numpy()
    bd = bdata(d, sc, True, official)
    res, rows = {}, []
    for c in a.cutoffs:
        b, gap = pop_columns(d, tables, c)
        if c == 1:
            print(f"cutoff 1 vs stored: max diff band {np.abs(b - X0[:, ib]).max():.2e}, gap {np.abs(gap - X0[:, ig]).max():.2e}",
                  flush=True)
        d.X = X0.copy()
        d.X[:, ib], d.X[:, ig] = b, gap
        u = official_u(d, official)
        bd.u0 = jnp.asarray(u)
        fin = per_position_metrics(np.asarray(fl.row_logp(bd, spec, p), np.float64), d.seg, d.chosen_row)
        v3f = per_position_metrics(u.astype(np.float64), d.seg, d.chosen_row)
        res[c] = (fin.nll.to_numpy(), v3f.nll.to_numpy())
        row = {"min games": c, "final NLL": weighted_mean(res[c][0], w), "v3f NLL": weighted_mean(res[c][1], w),
               "final top-1": weighted_mean(fin.top1.to_numpy(), w)}
        if c != a.cutoffs[0]:
            diff = res[c][0] - res[a.cutoffs[0]][0]
            row["final: cost vs exact"] = weighted_mean(diff, w)
            row["lo"], row["hi"] = cluster_boot(diff, g, w)
        rows.append(row)
        print(row, flush=True)
    df = pd.DataFrame(rows)
    md = ["# Cost of trimming the opening popularity tables (demo)\n",
          "`scripts/pop_trim.py`. 7,000 check (validation) positions; the final model and the official v3f with "
          "popularity recomputed from tables that keep a (pool, line) only with at least `min games` games (rarer lines "
          "out of book). Cost = paired NLL increase against the exact counts (min games 1), 90% intervals resampling "
          "games. NLL weighted by `w`.\n", df.round(5).to_markdown(index=False), ""]
    if not a.skip_sizes:
        sz = sizes(a.cutoffs)
        md += ["## Table size over all lines of the 10M opening games\n", sz.to_markdown(index=False), ""]
    (OUT / "pop_trim.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
