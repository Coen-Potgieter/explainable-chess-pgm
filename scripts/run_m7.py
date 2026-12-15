"""M7: latent-style mixture logits (RQ5, H4–H6). Fitting and validation scoring.

For every (kind, level, K, seed) in the grid, fit on train and score on validation:
  * nll_prior: per-decision mixture NLL with the band's mixing weights π_b
  * nll_loo:   NLL of each move given the player's *other* sampled moves in that game
  * nll_ctrl:  the same, but "other moves" come from a random group of the same band
               (groups shuffled within band); this should show no gain.
A group is one player (colour) in one game.

Fits are cached in results/m7/fits/*.npz (git-ignored), so the script resumes.
Writes results/m7/grid.csv. Interpretation is in analyze_m7.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import PHASES, Standardizer, load  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.mixture import MixtureFit, chosen_class_logp, decision_nll, fit_mixture, loo_group_nll  # noqa: E402
from ecp.pgn_stream import N_BANDS  # noqa: E402

OUT = Path("results/m7")
FITS = OUT / "fits"
P = len(PHASES)
L2 = 1e-4


def groups_of(d) -> np.ndarray:
    return (d.pos["game_id"] + "_" + (d.pos["ply"] % 2).astype(str)).to_numpy()


def shuffled_groups(d, seed: int = 0) -> np.ndarray:
    """Permute group labels among positions of the same band: groups of the same sizes,
    filled with moves from random other games."""
    rng = np.random.default_rng(seed)
    g = groups_of(d).copy()
    band = d.pos["band"].to_numpy()
    for b in range(N_BANDS):
        idx = np.flatnonzero(band == b)
        g[idx] = g[rng.permutation(idx)]
    return g


def save_fit(fit: MixtureFit, path: Path) -> None:
    np.savez_compressed(path, logit_pi=fit.logit_pi, D=fit.D, base=np.zeros(0) if fit.base is None else fit.base,
                        meta=json.dumps({"kind": fit.kind, "level": fit.level, "K": fit.K,
                                         "objective": fit.objective, "n_iter": fit.n_iter}))


def load_fit(path: Path) -> MixtureFit:
    z = np.load(path)
    m = json.loads(str(z["meta"]))
    return MixtureFit(m["kind"], m["level"], m["K"], z["logit_pi"], z["D"], z["base"] if z["base"].size else None,
                      m["objective"], m["n_iter"])


def save_grid(rows: list[dict]) -> None:
    """Merge into results/m7/grid.csv so separate invocations (e.g. a larger K) accumulate."""
    new = pd.DataFrame(rows)
    path = OUT / "grid.csv"
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old, new]).drop_duplicates(["kind", "level", "K", "seed"], keep="last")
    new.to_csv(path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--kinds", nargs="+", default=["hybrid", "styles"])
    ap.add_argument("--levels", nargs="+", default=["decision", "group"])
    ap.add_argument("--maxiter", type=int, default=300)
    args = ap.parse_args()
    FITS.mkdir(parents=True, exist_ok=True)

    train, val = load("train"), load("val")
    sc = Standardizer.fit(train.X)
    train.X, val.X = sc.transform(train.X), sc.transform(val.X)
    tb, tp, tg = train.pos["band"].to_numpy(), train.pos["phase_idx"].to_numpy(), groups_of(train)
    vb, vp = val.pos["band"].to_numpy(), val.pos["phase_idx"].to_numpy()
    vg, vg_ctrl = groups_of(val), shuffled_groups(val)

    tpx_path = FITS / "tpx.npy"
    if tpx_path.exists():
        W_tpx = np.load(tpx_path)
    else:
        m = fit_clogit(train.X, train.seg, train.chosen_row, tb * P + tp, N_BANDS * P, train.features, l2=L2)
        W_tpx = m.W.reshape(N_BANDS, P, -1)
        np.save(tpx_path, W_tpx)

    # References: TPx (= hybrid K=1) and a single band-shared model (= styles K=1).
    rows = []
    u = np.sum(W_tpx[vb[val.seg], vp[val.seg]] * val.X, axis=1)
    rows.append({"kind": "tpx", "level": "-", "K": 1, "seed": 0, "nll_prior": float(
        per_position_metrics(u, val.seg, val.chosen_row)["nll"].mean())})

    grid = [(kind, level, K, seed) for kind in args.kinds for level in args.levels for K in args.K
            for seed in args.seeds]
    grid = [("styles", "decision", 1, 0)] + grid
    for kind, level, K, seed in grid:
        path = FITS / f"{kind}_{level}_K{K}_s{seed}.npz"
        t0 = time.time()
        if path.exists():
            fit = load_fit(path)
        else:
            fit = fit_mixture(train.X, train.seg, train.chosen_row, tb, tp, tg, N_BANDS, P, K, kind=kind,
                              level=level, l2=L2, seed=seed, init_W=W_tpx, maxiter=args.maxiter)
            save_fit(fit, path)
        lp = chosen_class_logp(fit, val.X, val.seg, val.chosen_row, vb, vp)
        r = {"kind": kind, "level": level, "K": K, "seed": seed, "train_obj": fit.objective, "n_iter": fit.n_iter,
             "nll_prior": float(decision_nll(fit, lp, vb).mean()),
             "nll_loo": float(loo_group_nll(fit, lp, vb, vg).mean()),
             "nll_ctrl": float(loo_group_nll(fit, lp, vb, vg_ctrl).mean()),
             "minutes": (time.time() - t0) / 60}
        rows.append(r)
        print(r, flush=True)
        save_grid(rows)
    cfg_path = OUT / "config.json"
    cfg = json.load(open(cfg_path)) if cfg_path.exists() else {"l2": L2, "maxiter": args.maxiter, "runs": []}
    cfg.setdefault("runs", []).append({"maxiter": args.maxiter, "grid": grid})
    json.dump(cfg, open(cfg_path, "w"), indent=1)


if __name__ == "__main__":
    main()
