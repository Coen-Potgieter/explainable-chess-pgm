"""Candidate selection vs full width at depth 2 (docs/design.md §3.10).

Reads the validation NLL per position written by `fit_b.py --out <tag>` (data/v3/search/nll<tag>.npz),
the search files (leaves per mode) and the search log (Rust time per mode). Reports each mode's
gap to d2full (paired, 90% interval resampling games), the bar (gap < 0.01), leaves and time.
For selections whose replies are full width (leaves line up one to one with d2full), also the
share of replies whose pruned max equals the full max.

Usage: python scripts/compare_sel.py --tag _sel --log data/v3/b_search_sel.log [--modes ...]
Writes results/v3/search_sel.md/.csv.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_m10 import boot_gain  # noqa: E402

SEARCH = Path("data/v3/search")
OUT = Path("results/v3")
BAR = 0.01
D2FULL_SECONDS = 651  # research log, step 2 (the chunked rerun)


def times(logs: list[str]) -> dict[str, float]:
    t = {"d2full": float(D2FULL_SECONDS)}
    for log in logs:
        for m in re.finditer(r"^(\S+) \(rust\): .*?, (\d+)s$", Path(log).read_text(), re.M):
            t[m.group(1)] = float(m.group(2))
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_sel")
    ap.add_argument("--log", nargs="+", default=["data/v3/b_search_sel.log"])
    ap.add_argument("--out", default="search_sel")
    a = ap.parse_args()
    z = np.load(SEARCH / f"nll{a.tag}.npz")
    g = z["game_id"]
    full = z["B_d2full mixture"]
    v3f = z["v3f"]
    t = times(a.log)
    ref = np.load(SEARCH / "B_d2full_rs.npz")
    rng = np.random.default_rng(0)
    rows = []
    for key in z.files:
        if not key.startswith("B_") or not key.endswith(" mixture"):
            continue
        mode = key[2:-len(" mixture")]
        s = np.load(SEARCH / f"B_{mode}_rs.npz")
        row = {"mode": mode, "nll": z[key].mean(), "gain_vs_v3f": (v3f - z[key]).mean()}
        if mode != "d2full":
            row["gap"], row["lo"], row["hi"] = boot_gain(z[key], full, g, rng)
            row["passes"] = row["gap"] < BAR
        row["leaves_M"] = len(s["vals"]) / 1e6
        row["leaves_vs_full"] = len(s["vals"]) / len(ref["vals"])
        row["rust_s"] = t.get(mode, np.nan)
        if "_rf_" in mode and np.array_equal(s["n"], ref["n"]):  # replies full: leaves line up
            d = ref["vals"] - s["vals"]  # full max >= pruned max
            row["same_max"] = float(np.mean(np.abs(d) < 1e-6))
            row["mean_shortfall"] = float(d.mean())
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("nll")
    df.to_csv(OUT / f"{a.out}.csv", index=False)
    md = ["# Candidate selection vs full width at depth 2 (docs/design.md §3.10)\n",
          "M10 subsample, validation 7,000 positions; mixture of depth 0 and depth 2 (fit_b.py). "
          "gap = NLL minus d2full's (positive = worse), 90% interval resampling games; bar: gap < 0.01. "
          "Modes d2_r<replies>_f<follow-ups>: f = full width, hK / pK = forcing + K quiet moves by habit / "
          "policy, trailing r = unselected replies kept at depth 1. same_max: share of replies whose pruned "
          "max equals the full max (full-width replies only); mean_shortfall in evaluator units.\n",
          df.round(4).to_markdown(index=False), ""]
    (OUT / f"{a.out}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
