"""Full width at depths 1-6 (docs/design.md §3.12): report, with H35-H37.

Reads validation NLL per position from `fit_b.py --suffix _rs --out _fullwidth --mixture-only --modes
d1full d2full d3ab ... --combine d1full d2full d3ab ...` (data/v3/search/nll_fullwidth.npz) and the
candidate ladder (nll_ladder3.npz) for H35. Each depth: mixture of depth 0 and that depth; step gains
from each depth to the next; the mixture over all depths and its shares by band (H37).

Usage: python scripts/report_fullwidth.py [--depths 1 2 3 4 5 6]
Writes results/v3/search_fullwidth.md/.csv.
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
CAND3 = "B_d3_rd6c_fv12 mixture"


def mode(d: int) -> str:
    return f"d{d}full" if d <= 2 else f"d{d}ab"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    a = ap.parse_args()
    z = np.load(SEARCH / "nll_fullwidth.npz")
    c = np.load(SEARCH / "nll_ladder3.npz")
    g, v3f = z["game_id"], z["v3f"]
    assert (c["game_id"] == g).all() and np.allclose(c["v3f"], v3f, atol=1e-5), "position order differs"
    rng = np.random.default_rng(0)
    modes = [mode(d) for d in a.depths]
    rows, prev, steps = [], None, {}
    for d, m in zip(a.depths, modes):
        x = z[f"B_{m} mixture"]
        row = {"model": f"depth {d}, full width ({m})", "nll": x.mean()}
        row["gain_vs_v3f"], row["lo"], row["hi"] = boot_gain(v3f, x, g, rng)
        if prev is not None:
            row["step_gain"], row["step_lo"], row["step_hi"] = boot_gain(prev, x, g, rng)
            steps[d] = (row["step_gain"], row["step_lo"], row["step_hi"])
        rows.append(row)
        prev = x
    allk = f"B_{'+'.join(modes)} mixture"
    x_all = z[allk]
    best = min(modes, key=lambda m: z[f"B_{m} mixture"].mean())
    row = {"model": f"all depths ({'+'.join(str(d) for d in a.depths)})", "nll": x_all.mean()}
    row["gain_vs_v3f"], row["lo"], row["hi"] = boot_gain(v3f, x_all, g, rng)
    row["step_gain"], row["step_lo"], row["step_hi"] = boot_gain(z[f"B_{best} mixture"], x_all, g, rng)
    rows.append(row)
    for k, label in ((CAND3, "candidates, depth 3 (reference)"), ("B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12 mixture",
                                                                  "candidates, depths 1+2+3 (reference)")):
        if k in c.files:
            x = c[k]
            r = {"model": label, "nll": x.mean()}
            r["gain_vs_v3f"], r["lo"], r["hi"] = boot_gain(v3f, x, g, rng)
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "search_fullwidth.csv", index=False)

    h35 = boot_gain(c[CAND3], z["B_d3ab mixture"], g, rng)
    hyp = [f"- H35 (full width beats candidates at depth 3 by > 0.005): {h35[0]:+.4f} [{h35[1]:+.4f}, {h35[2]:+.4f}]: "
           f"{'holds' if h35[0] > 0.005 else 'fails'}"]
    ok = all(steps[d][0] < steps[d - 1][0] for d in steps if d - 1 in steps)
    hyp.append("- H36 (step gains keep shrinking): " + ", ".join(f"{d - 1}→{d} {s[0]:+.4f} [{s[1]:+.4f}, {s[2]:+.4f}]"
                                                              for d, s in steps.items()) + f": {'holds' if ok else 'fails'}")
    pf = pd.read_csv(OUT / "search_B_params_fullwidth.csv")
    pa = pf[pf.model == allk]
    cols = ["band", "tau", "beta_1"] + [c_ for c_ in pa.columns if c_.startswith("pi_") and pa[c_].notna().any()]
    pa = pa[cols].copy()
    deep = [f"pi_{k}" for k in range(1, len(modes) + 1) if a.depths[k - 1] >= 3]
    pa["share depth >= 3"] = pa[deep].sum(axis=1)
    hyp.append(f"- H37 (descriptive; weight on deeper components rises with rating): no lookahead "
               f"{pa.pi_0.iloc[0]:.2f} at 1000 → {pa.pi_0.iloc[-1]:.2f} at 2200; depth >= 3 "
               f"{pa['share depth >= 3'].iloc[0]:.2f} → {pa['share depth >= 3'].iloc[-1]:.2f}")
    md = ["# Full width at depths " + ", ".join(map(str, a.depths)) + " (docs/design.md §3.12)\n",
          "M10 subsample, validation 7,000 positions; searches on the cloud (exact alpha-beta for depth 3 and up, "
          "bit-identical to plain full width). Each depth: mixture of depth 0 and that depth, fitted as §3.7 "
          "(`fit_b.py --suffix _rs --out _fullwidth --mixture-only`). step_gain = gain over the previous depth "
          "(all-depths row: over the best single depth). 90% intervals resample games.\n",
          df.round(4).to_markdown(index=False), "", "## Hypotheses\n", *hyp, "",
          "## Mixture over all depths: parameters by band (pi_0 = no lookahead, pi_k = depth "
          f"{', '.join(map(str, a.depths))} in order)\n", pa.round(3).to_markdown(index=False), ""]
    (OUT / "search_fullwidth.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
