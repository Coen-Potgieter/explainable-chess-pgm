"""v2 vs v3 features, with and without depth-10 calculation, on the M10 subsample.

Same recipe as scripts/run_m10.py (per-band MLE, L2 1e-4, 10,500 train / 7,000 val Stockfish-scored
positions), features from data/v3/old/processed (same pos_ids). Prints NLL, top-1 and paired gains;
results recorded in results/v3/calc_m10.md.

Usage: python scripts/compare_calc_v3.py
"""
import sys; from pathlib import Path
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
from run_m10 import calc_features, scored, boot_gain, L2
from ecp.clogit import fit_clogit
from ecp.dataset import Standardizer, load
from ecp.features import FEATURES
from ecp.metrics import per_position_metrics
from ecp.pgn_stream import N_BANDS
from ecp.v3features import V3_FEATURES
root = Path("data/v3/old/processed")
ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
allf = list(FEATURES) + [f for f in V3_FEATURES if f not in FEATURES]
data = {}
for s in ("train", "val"):
    d = load(s, root=root, features=allf)
    data[s] = scored(d.subset(d.pos.pos_id.isin(ids).to_numpy()))
tr, va = data["train"], data["val"]
print("train", tr.n_pos, "val", va.n_pos)
c_tr, c_va = calc_features(tr, 10), calc_features(va, 10)
nopop = [f for f in V3_FEATURES if not f.startswith("m_pop")]
sets = {"v2": list(FEATURES), "v3 no popularity": nopop, "v3": list(V3_FEATURES)}
res = {}
for name, feats in sets.items():
    for calc in (False, True):
        a, b = tr.select_features(feats), va.select_features(feats)
        Xtr, Xva = a.X, b.X
        if calc:
            Xtr, Xva = np.hstack([Xtr, c_tr]), np.hstack([Xva, c_va])
        sc = Standardizer.fit(Xtr)
        bt, bv = tr.pos.band.to_numpy(), va.pos.band.to_numpy()
        m = fit_clogit(sc.transform(Xtr), tr.seg, tr.chosen_row, bt, N_BANDS, list(range(Xtr.shape[1])), l2=L2)
        u = m.utilities(sc.transform(Xva), bv[va.seg])
        r = per_position_metrics(u, va.seg, va.chosen_row)
        r["phase"] = va.pos.phase.to_numpy()
        key = name + (" + calc_10" if calc else "")
        res[key] = r
        print(f"{key:28s} nll {r.nll.mean():.4f} top1 {r.top1.mean():.3f} | " +
              " ".join(f"{p} {r.nll[r.phase==p].mean():.3f}" for p in ["opening","middlegame","endgame"]), flush=True)
rng = np.random.default_rng(0); g = va.pos.game_id.to_numpy()
print("\ngains (positive = second better)")
for a, b in [("v2","v3"),("v2","v3 no popularity"),("v2","v2 + calc_10"),("v3","v3 + calc_10"),("v2 + calc_10","v3 + calc_10"),("v2","v3 + calc_10")]:
    m, lo, hi = boot_gain(res[a].nll.to_numpy(), res[b].nll.to_numpy(), g, rng)
    print(f"{a:16s} -> {b:20s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
sys.stdout.flush(); import os; os._exit(0)
