"""Fit the final model's B arm on the whole training split (docs/design.md §3.14; run on the cloud VM).

Both variants are two-stage: the leaf evaluator inside the search stays frozen (the dropped joint fit
of design §3.9 is a different thing). Selection between them on the check positions, design §3.14.
- joint (reported as "refit weights"): root weights per band refitted together with B's parameters,
  the B development recipe (base v3f weights per band as the starting point, as fit_b.py). Ablation
  unless it wins the selection rule.
- fixed: the official v3f weights (r2f_v3f_six: hierarchical, six phase cells) held fixed; only B's
  own parameters fitted. The final model (with kind B, no careless).
Each variant is fitted as B and as B + careless (K = 2 temperature mixture), seed 0, 500 iterations.
Search inputs: data/v3/search/B_{mode}_rs_trainfull.npz from b_search.py --ids (all training positions).

Usage: python scripts/fit_final_full.py --variants joint fixed [--kinds B+temp B]
Writes data/v3/final/params_full.npz (every fitted array, keyed "<variant>|<kind>|<name>", plus the
standardiser and the base weights) and data/v3/final/fit_full.log lines on stdout.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_b  # noqa: E402
import fit_latent as fl  # noqa: E402
from final_eval import OFFICIAL, ROOT, bdata  # noqa: E402
from run_m10 import L2  # noqa: E402
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.pgn_stream import N_BANDS  # noqa: E402
from ecp.v3data import add_descriptors  # noqa: E402
from ecp.v3features import V3F_FEATURES  # noqa: E402

OUTF = Path("data/v3/final/params_full.npz")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["joint", "fixed"])
    ap.add_argument("--kinds", nargs="+", default=["B+temp", "B"])
    ap.add_argument("--tag", default="_trainfull")
    ap.add_argument("--ids", default="", help="testing only: restrict training to the 'train' role of this ids file")
    ap.add_argument("--out", default=str(OUTF))
    a = ap.parse_args()
    outf = Path(a.out)
    fit_b.SUFFIX = f"_rs{a.tag}"
    t0 = time.time()
    tr = load("train", root=ROOT, features=list(V3F_FEATURES))
    if a.ids:
        ids = pd.read_parquet(a.ids)
        tr = tr.subset(tr.pos.pos_id.isin(set(ids.pos_id[ids.role == "train"])).to_numpy())
    tr.pos = add_descriptors(tr.pos)
    print(f"train: {tr.n_pos:,} positions, {len(tr.seg):,} moves ({time.time() - t0:.0f}s)", flush=True)
    sc = Standardizer.fit(tr.X)
    base = fit_clogit(sc.transform(tr.X), tr.seg, tr.chosen_row, tr.pos.band.to_numpy(), N_BANDS,
                      list(V3F_FEATURES), l2=L2)
    print(f"base v3f per band fitted ({time.time() - t0:.0f}s)", flush=True)
    z = np.load(OFFICIAL)
    official = (z["W_draws"].mean(axis=0), z["mean"], z["std"])
    out = {"sc_mean": sc.mean, "sc_std": sc.std, "base_W": base.W}
    if outf.exists():
        out.update({k: v for k, v in np.load(outf).items() if "|" in k})
    for variant in a.variants:
        bd = bdata(tr, sc, variant == "fixed", official)
        print(f"{variant}: search data loaded ({time.time() - t0:.0f}s)", flush=True)
        for kind in a.kinds:
            spec = fl.Spec(kind, 2 if kind == "B+temp" else 1, len(V3F_FEATURES))
            t1 = time.time()
            p, nit = fl.fit(bd, spec, base.W, 0)
            for k, v in p.items():
                out[f"{variant}|{kind}|{k}"] = np.asarray(v)
            np.savez(outf, **out)
            msg = f"{variant} {kind}: {nit} iterations, {time.time() - t1:.0f}s"
            if kind == "B+temp":
                msg += f", kappa {float(np.exp(np.asarray(p['log_kappa'])[0])):.3f}"
            print(msg, flush=True)
        del bd
    print("FIT FULL DONE", flush=True)


if __name__ == "__main__":
    main()
