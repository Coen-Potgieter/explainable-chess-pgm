"""Depth ladder with candidate search (docs/design.md §3.11): report.

Reads validation NLL per position (data/v3/search/nll<tag>.npz from `fit_b.py --out <tag>`) and the
fitted parameters (results/v3/search_B_params<tag>.csv). Reports each depth's mixture (with depth 0)
against v3f, the paired gain from each depth to the next (90% interval resampling games), full
width at depths 1 and 2 for reference, and the mixture over all depths with its depth shares
by band (H34).

Usage: python scripts/report_ladder.py --tag _ladder --sel rd6c_fv12 --depths 1 2 3 4
Writes results/v3/search_ladder.md/.csv (renamed per run, e.g. search_ladder3.md, search_ladder4.md).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_m10 import boot_gain  # noqa: E402

SEARCH = Path("data/v3/search")
OUT = Path("results/v3")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_ladder")
    ap.add_argument("--sel", default="rd6c_fv12")
    ap.add_argument("--depths", nargs="+", type=int, default=[1, 2, 3, 4])
    a = ap.parse_args()
    z = np.load(SEARCH / f"nll{a.tag}.npz")
    g, v3f = z["game_id"], z["v3f"]
    rng = np.random.default_rng(0)
    modes = [f"d{d}_{a.sel}" for d in a.depths]
    rows, prev = [], None
    for d, m in zip(a.depths, modes):
        x = z[f"B_{m} mixture"]
        row = {"model": f"depth {d} ({m})", "nll": x.mean()}
        row["gain_vs_v3f"], row["lo"], row["hi"] = boot_gain(v3f, x, g, rng)
        if prev is not None:
            row["step_gain"], row["step_lo"], row["step_hi"] = boot_gain(prev, x, g, rng)
        rows.append(row)
        prev = x
    allk = f"B_{'+'.join(modes)} mixture"
    if allk in z.files:
        x = z[allk]
        best = min(modes, key=lambda m: z[f"B_{m} mixture"].mean())
        row = {"model": f"all depths ({'+'.join(str(d) for d in a.depths)})", "nll": x.mean()}
        row["gain_vs_v3f"], row["lo"], row["hi"] = boot_gain(v3f, x, g, rng)
        row["step_gain"], row["step_lo"], row["step_hi"] = boot_gain(z[f"B_{best} mixture"], x, g, rng)
        rows.append(row)
    for ref in ("d1full", "d2full"):
        k = f"B_{ref} mixture"
        if k in z.files:
            x = z[k]
            row = {"model": f"full width: {ref}", "nll": x.mean()}
            row["gain_vs_v3f"], row["lo"], row["hi"] = boot_gain(v3f, x, g, rng)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "search_ladder.csv", index=False)
    md = ["# Depth ladder with candidate search (docs/design.md §3.11)\n",
          f"M10 subsample, validation 7,000 positions. Selection `{a.sel}`: the opponent's replies = forcing + the 6 "
          "most dangerous quiet replies (lowest depth-1 value), the rest at depth 1 with a calibrated shift; our "
          "moves = forcing + the 12 quiet moves with the highest static value. First opponent reply soft (τ_b), "
          "later ones hard. Each depth: mixture of depth 0 and that depth; gain over v3f; step_gain = gain over "
          "the previous depth (last row: over the best single depth). 90% intervals resample games.\n",
          df.round(4).to_markdown(index=False), ""]
    pf = pd.read_csv(OUT / f"search_B_params{a.tag}.csv")
    pa = pf[pf.model == allk]
    if len(pa):
        cols = ["band", "tau", "beta_1"] + [c for c in pa.columns if c.startswith("pi_")]
        md += ["## Mixture over all depths: parameters by band (pi_0 = no lookahead, pi_k = depth "
               f"{', '.join(str(d) for d in a.depths)} in order)\n", pa[cols].round(3).to_markdown(index=False), ""]
    (OUT / "search_ladder.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
