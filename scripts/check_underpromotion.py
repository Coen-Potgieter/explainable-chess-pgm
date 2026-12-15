"""Does an `underpromotes` feature fix the underpromotion artefact found via the demo?

`promotes` marks only queen promotions, and the model ends up preferring underpromotions
(see research log, M8). Here we add `underpromotes` (promotion to R/B/N), derived exactly
from the move string, and refit TPx (band × phase MLE, L2 = 1e-4) on train. Validation only.

Writes results/m8/underpromotion.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import PHASES, Standardizer, load  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.pgn_stream import N_BANDS  # noqa: E402

P = len(PHASES)
OUT = Path("results/m8")


def under(d) -> np.ndarray:
    m = d.moves["move"].str
    return ((m.len() == 5) & ~m.endswith("q")).to_numpy()


def queen(d) -> np.ndarray:
    m = d.moves["move"].str
    return ((m.len() == 5) & m.endswith("q")).to_numpy()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train, val = load("train"), load("val")
    for d in (train, val):
        d.X = np.hstack([d.X, under(d)[:, None].astype(np.float32)])
        d.features = d.features + ["underpromotes"]
    sc = Standardizer.fit(train.X)
    train.X, val.X = sc.transform(train.X), sc.transform(val.X)
    g_tr = (train.pos["band"] * P + train.pos["phase_idx"]).to_numpy()
    g_va = (val.pos["band"] * P + val.pos["phase_idx"]).to_numpy()
    has_promo = np.zeros(val.n_pos, bool)
    has_promo[val.seg[queen(val)]] = True
    u_va, q_va = under(val), queen(val)

    lines = ["# Underpromotion check (validation)\n",
             f"Positions with a promotion available: {has_promo.sum()} of {val.n_pos}. "
             f"Humans underpromoted in {u_va[val.chosen_row].sum()} and queened in {q_va[val.chosen_row].sum()}.\n",
             "| Features | NLL all | NLL promotion positions | Model top move is an underpromotion |",
             "| --- | --- | --- | --- |"]
    for name, cols in (("34 (as reported)", slice(0, 34)), ("35 (+ underpromotes)", slice(0, 35))):
        feats = train.features[cols]
        m = fit_clogit(train.X[:, cols], train.seg, train.chosen_row, g_tr, N_BANDS * P, feats, l2=1e-4)
        u = m.utilities(val.X[:, cols], g_va[val.seg])
        r = per_position_metrics(u, val.seg, val.chosen_row)
        order = np.lexsort((-u, val.seg))
        top = order[np.r_[0, np.flatnonzero(np.diff(val.seg[order])) + 1]]
        lines.append(f"| {name} | {r['nll'].mean():.4f} | {r['nll'][has_promo].mean():.4f} | "
                     f"{u_va[top].sum()} of {has_promo.sum()} |")
        print(lines[-1], flush=True)
    (OUT / "underpromotion.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
