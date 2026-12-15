"""M6: final evaluation on the untouched test split. Run once, after all model choices are fixed.

All models are fitted on train only, with hyperparameters fixed from validation:
L2 = 1e-4 for the MLEs, and the v2 hierarchical posterior from M3 (results/m3/posterior.npz).
The hierarchical model is reported both as plug-in (posterior mean) and posterior predictive.
Engine comparisons use the engine test subsample (1,000 positions per band).

Writes results/test/*.csv and results/test/summary.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import PHASES, Standardizer, load  # noqa: E402
from ecp.features import PRINCIPLE_FEATURES, TACTICAL_FEATURES  # noqa: E402
from ecp.metrics import expected_calibration_error, log_softmax_np, per_position_metrics, summarize  # noqa: E402
from ecp.pgn_stream import N_BANDS, band_label  # noqa: E402

OUT = Path("results/test")
L2 = 1e-4
P = len(PHASES)
RNG = np.random.default_rng(0)


def boot_ci(x: np.ndarray, n: int = 1000) -> tuple[float, float]:
    means = np.array([x[RNG.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(np.percentile(means, 5)), float(np.percentile(means, 95))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train, test = load("train"), load("test")
    sc = Standardizer.fit(train.X)
    train.X, test.X = sc.transform(train.X), sc.transform(test.X)

    def grp(d, kind):
        if kind == "band":
            return d.pos["band"].to_numpy(), N_BANDS
        return (d.pos["band"] * P + d.pos["phase_idx"]).to_numpy(), N_BANDS * P

    utils = {"B0_uniform": np.zeros(len(test.seg))}
    specs = {"B1_material": (["see_gain"], "band"), "T_tactical": (TACTICAL_FEATURES, "band"),
             "P_principle": (PRINCIPLE_FEATURES, "band"), "TP_full": (TACTICAL_FEATURES + PRINCIPLE_FEATURES, "band"),
             "TPx_full_phase": (TACTICAL_FEATURES + PRINCIPLE_FEATURES, "band_phase")}
    for name, (feats, kind) in specs.items():
        tr, te = train.select_features(feats), test.select_features(feats)
        g_tr, G = grp(tr, kind)
        g_te, _ = grp(te, kind)
        m = fit_clogit(tr.X, tr.seg, tr.chosen_row, g_tr, G, tr.features, l2=L2)
        utils[name] = m.utilities(te.X, g_te[te.seg])
        print(f"fitted {name}", flush=True)

    per_pos = {k: per_position_metrics(u, test.seg, test.chosen_row) for k, u in utils.items()}

    # Hierarchical v2 (fitted on train in M3).
    W_draws = np.load("results/m3/posterior.npz")["W_draws"]
    rb = test.pos["band"].to_numpy()[test.seg]
    rp = test.pos["phase_idx"].to_numpy()[test.seg]
    u_h = np.sum(W_draws.mean(0)[rb, rp] * test.X, axis=1)
    per_pos["HIER_v2_plugin"] = per_position_metrics(u_h, test.seg, test.chosen_row)
    logps = np.stack([log_softmax_np(np.sum(W[rb, rp] * test.X, axis=1).astype(np.float64), test.seg, test.n_pos)
                      [test.chosen_row] for W in W_draws[:100]])
    mx = logps.max(0)
    pred_nll = -(mx + np.log(np.exp(logps - mx).mean(0)))
    pp = per_pos["HIER_v2_plugin"].copy()
    pp["nll"] = pred_nll
    pp["p_chosen"] = np.exp(-pred_nll)
    per_pos["HIER_v2_predictive"] = pp  # top-k from the plug-in ranking (identical argmax in practice)

    vp = test.pos.assign(band_label=test.pos["band"].map(band_label),
                         quiet=np.where(test.pos["tactical"], "tactical", "quiet"))
    rows = []
    for name, d in per_pos.items():
        s = summarize(d).iloc[0].to_dict()
        lo, hi = boot_ci(d["nll"].to_numpy())
        rows.append({"model": name, **{k: s[k] for k in ("nll", "top1", "top3")}, "nll_q05": lo, "nll_q95": hi,
                     "n": int(s["n"])})
    overall = pd.DataFrame(rows)
    overall.to_csv(OUT / "overall.csv", index=False)

    tables = {}
    for key, cols in {"by_band": ["band_label"], "by_phase": ["phase"], "by_phase_quiet": ["phase", "quiet"]}.items():
        parts = []
        for name in ("B0_uniform", "T_tactical", "P_principle", "TP_full", "HIER_v2_plugin"):
            t = summarize(per_pos[name], vp, cols)
            t.insert(0, "model", name)
            parts.append(t)
        tables[key] = pd.concat(parts, ignore_index=True).drop(columns=["p_chosen"])
        tables[key].to_csv(OUT / f"{key}.csv", index=False)

    # Calibration of the hierarchical plug-in over all legal moves.
    p_all = np.exp(log_softmax_np(u_h.astype(np.float64), test.seg, test.n_pos))
    is_chosen = np.zeros(len(test.seg), dtype=bool)
    is_chosen[test.chosen_row] = True
    ece, rel = expected_calibration_error(p_all, is_chosen)
    rel.to_csv(OUT / "reliability.csv", index=False)

    # Engine comparison on the engine test subsample.
    eng_md = ""
    ev_path = Path("data/processed/engine/evals.parquet")
    if ev_path.exists():
        ev = pd.read_parquet(ev_path)
        keep = set(ev["pos_id"])
        tr_e, te_e = train.subset(train.pos["pos_id"].isin(keep).to_numpy()), test.subset(
            test.pos["pos_id"].isin(keep).to_numpy())

        def eng(d):
            m = d.moves.merge(ev[["pos_id", "move", "cp_loss"]], on=["pos_id", "move"], how="left")
            cp = m["cp_loss"].fillna(m.groupby("pos_id")["cp_loss"].transform("max")).fillna(1500)
            return (-cp.to_numpy() / 100.0).astype(np.float32)[:, None]

        etr, ete = eng(tr_e), eng(te_e)
        g_tr, g_te = tr_e.pos["band"].to_numpy(), te_e.pos["band"].to_numpy()
        erows = []
        for name, Xa, Xb, l2 in (("B2_engine_softmax", etr, ete, 0.0), ("TP_full (engine subsample)", tr_e.X, te_e.X, 1e-3),
                                 ("E+TP", np.hstack([tr_e.X, etr]), np.hstack([te_e.X, ete]), 1e-3)):
            m = fit_clogit(Xa, tr_e.seg, tr_e.chosen_row, g_tr, N_BANDS, [f"f{i}" for i in range(Xa.shape[1])], l2=l2)
            r = per_position_metrics(m.utilities(Xb, g_te[te_e.seg]), te_e.seg, te_e.chosen_row)
            lo, hi = boot_ci(r["nll"].to_numpy())
            erows.append({"model": name, "nll": r["nll"].mean(), "nll_q05": lo, "nll_q95": hi,
                          "top1": r["top1"].mean(), "top3": r["top3"].mean(), "n": len(r)})
        eng_df = pd.DataFrame(erows)
        eng_df.to_csv(OUT / "engine.csv", index=False)
        eng_md = "\n## Engine comparison (engine test subsample)\n\n" + eng_df.round(4).to_markdown(index=False) + "\n"

    with open(OUT / "summary.md", "w") as fh:
        fh.write("# Final test-split results\n\nFitted on train; hyperparameters fixed on validation; test used once. "
                 "NLL intervals are 90% bootstrap intervals over positions.\n\n")
        fh.write(overall.round(4).to_markdown(index=False))
        fh.write(f"\n\nExpected calibration error of HIER_v2_plugin over all legal moves: {ece:.4f}\n")
        for key, t in tables.items():
            fh.write(f"\n## {key}\n\n" + t.round(4).to_markdown(index=False) + "\n")
        fh.write(eng_md)
    json.dump({"ece_hier_plugin": ece}, open(OUT / "extra.json", "w"))
    print(open(OUT / "summary.md").read())


if __name__ == "__main__":
    main()
