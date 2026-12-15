"""M2: baselines and flat conditional logit models, evaluated on the validation split.

Models (weights fitted separately for each group):
    B0  uniform            no parameters
    B1  material           see_gain only, per band (a fitted temperature)
    T   tactical-only      tactical features, per band
    P   principle-only     principle features, per band
    TP  full               all features, per band
    TPx full × phase       all features, per band × phase

Writes results/m2/*.csv and results/m2/summary.md.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import PHASES, Standardizer, load  # noqa: E402
from ecp.features import PRINCIPLE_FEATURES, TACTICAL_FEATURES  # noqa: E402
from ecp.metrics import per_position_metrics, summarize  # noqa: E402
from ecp.pgn_stream import N_BANDS, band_label  # noqa: E402

OUT = Path("results/m2")


def groups(d, kind: str) -> tuple[np.ndarray, int]:
    if kind == "band":
        return d.pos["band"].to_numpy(), N_BANDS
    if kind == "band_phase":
        return (d.pos["band"] * len(PHASES) + d.pos["phase_idx"]).to_numpy(), N_BANDS * len(PHASES)
    raise ValueError(kind)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train, val = load("train"), load("val")
    print(f"loaded train={train.n_pos:,} pos / {len(train.seg):,} rows, val={val.n_pos:,} "
          f"({time.time() - t0:.0f}s)", file=sys.stderr)
    scaler = Standardizer.fit(train.X)
    train.X, val.X = scaler.transform(train.X), scaler.transform(val.X)
    json.dump({"features": train.features, "mean": scaler.mean.tolist(), "std": scaler.std.tolist()},
              open(OUT / "standardizer.json", "w"))

    specs = {
        "B1_material": (["see_gain"], "band"),
        "T_tactical": (TACTICAL_FEATURES, "band"),
        "P_principle": (PRINCIPLE_FEATURES, "band"),
        "TP_full": (TACTICAL_FEATURES + PRINCIPLE_FEATURES, "band"),
        "TPx_full_phase": (TACTICAL_FEATURES + PRINCIPLE_FEATURES, "band_phase"),
    }

    # Choose the L2 strength once, on the full per-band model.
    l2_scores = {}
    tr, va = train.select_features(specs["TP_full"][0]), val.select_features(specs["TP_full"][0])
    gtr, G = groups(tr, "band")
    gva, _ = groups(va, "band")
    for l2 in [1e-4, 1e-3, 1e-2]:
        m = fit_clogit(tr.X, tr.seg, tr.chosen_row, gtr, G, tr.features, l2=l2)
        u = m.utilities(va.X, gva[va.seg])
        l2_scores[l2] = per_position_metrics(u, va.seg, va.chosen_row)["nll"].mean()
        print(f"  l2={l2:g}: val nll={l2_scores[l2]:.4f}", file=sys.stderr)
    l2 = min(l2_scores, key=lambda k: l2_scores[k])
    print(f"chosen l2={l2:g}", file=sys.stderr)

    per_pos = {"B0_uniform": per_position_metrics(np.zeros(len(val.seg)), val.seg, val.chosen_row)}
    weights = []
    for name, (feats, gkind) in specs.items():
        tr, va = train.select_features(feats), val.select_features(feats)
        gtr, G = groups(tr, gkind)
        gva, _ = groups(va, gkind)
        m = fit_clogit(tr.X, tr.seg, tr.chosen_row, gtr, G, tr.features, l2=l2)
        u = m.utilities(va.X, gva[va.seg])
        per_pos[name] = per_position_metrics(u, va.seg, va.chosen_row)
        for g in range(G):
            band, phase = (g, "all") if gkind == "band" else (g // len(PHASES), PHASES[g % len(PHASES)])
            for f, w in zip(feats, m.W[g]):
                weights.append({"model": name, "band": band, "phase": phase, "feature": f, "weight": float(w)})
        print(f"  {name}: val nll={per_pos[name]['nll'].mean():.4f} top1={per_pos[name]['top1'].mean():.3f} "
              f"({time.time() - t0:.0f}s)", file=sys.stderr)

    pd.DataFrame(weights).to_csv(OUT / "weights.csv", index=False)

    # ---- summaries
    vp = val.pos.assign(band_label=val.pos["band"].map(band_label),
                        quiet=np.where(val.pos["tactical"], "tactical", "quiet"))
    tables = {}
    for key, cols in {"overall": None, "by_band": ["band_label"], "by_phase": ["phase"],
                      "by_quiet": ["quiet"], "by_phase_quiet": ["phase", "quiet"]}.items():
        rows = []
        for name, pp in per_pos.items():
            s = summarize(pp, vp, cols)
            s.insert(0, "model", name)
            rows.append(s)
        tables[key] = pd.concat(rows, ignore_index=True)
        tables[key].to_csv(OUT / f"{key}.csv", index=False)
    pd.to_pickle(per_pos, OUT / "per_pos_val.pkl")

    with open(OUT / "summary.md", "w") as fh:
        fh.write(f"# M2 results (validation split)\n\nL2 = {l2:g} (chosen on validation NLL from "
                 f"{sorted(l2_scores)}).\n\n")
        for key, t in tables.items():
            fh.write(f"## {key}\n\n")
            fh.write(t.drop(columns=["p_chosen"]).round(4).to_markdown(index=False))
            fh.write("\n\n")
    print(f"done ({time.time() - t0:.0f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
