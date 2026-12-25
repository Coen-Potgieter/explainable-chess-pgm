"""Does the candidate final model blunder like the humans it imitates? (the M9 question, redone)

On the 7,000 validation positions with Stockfish depth-10 scores for every legal move, per band:
the human blunder rate (share of played moves that are blunders) against the model's blunder
mass Σ_a P(a)·blunder(a), the rate at which a bot sampling from the model blunders. Also mistakes.

Blunder / mistake: Lichess's rule (docs/plan-next.md, decision 3): winning chances
wc(cp) = 2 / (1 + exp(−0.00368208·cp)) − 1 with cp clamped to ±1000 (mover's view); a drop from
the best move's wc of ≥ 0.3 is a blunder, ≥ 0.2 a mistake. Lichess's separate mate rule is not
applied (scores are clipped at ±1500 cp, so mates count as ±1000).

Models refit exactly as fit_latent.py: v3f, B (depths 0–3 with candidates), B + careless
(the temperature mixture with K = 2).

Usage: python scripts/blunders_final.py
Writes results/v3/blunders_final.md/.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_b  # noqa: E402
import fit_latent as fl  # noqa: E402
from fit_b import BData  # noqa: E402
from compare_search import ROOT  # noqa: E402
from run_m10 import L2, scored  # noqa: E402
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.metrics import log_softmax_np  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402
from ecp.v3features import V3F_FEATURES  # noqa: E402

OUT = Path("results/v3")


def wc(cp: np.ndarray) -> np.ndarray:
    return 2 / (1 + np.exp(-0.00368208 * np.clip(cp, -1000, 1000))) - 1


def main() -> None:
    fit_b.SUFFIX = "_rs"
    ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
    data = {}
    for s in ("train", "val"):
        d = load(s, root=ROOT, features=list(V3F_FEATURES))
        data[s] = scored(d.subset(d.pos.pos_id.isin(ids).to_numpy()))
    tr, va = data["train"], data["val"]
    sc = Standardizer.fit(tr.X)
    Xtr, Xva = sc.transform(tr.X), sc.transform(va.X)
    base = fit_clogit(Xtr, tr.seg, tr.chosen_row, tr.pos.band.to_numpy(), N_BANDS, list(V3F_FEATURES), l2=L2)
    btr, bva = BData(tr, Xtr, fl.B_MODES), BData(va, Xva, fl.B_MODES)
    probs = {"v3f": np.exp(log_softmax_np(base.utilities(Xva, va.pos.band.to_numpy()[va.seg]).astype(np.float64),
                                          va.seg, va.n_pos))}
    for name, kind, K in (("B", "B", 1), ("B + careless", "B+temp", 2)):
        spec = fl.Spec(kind, K, len(V3F_FEATURES))
        p, _ = fl.fit(btr, spec, base.W, 0)
        probs[name] = np.exp(np.asarray(fl.row_logp(bva, spec, p), np.float64))
        print(name, "fitted", flush=True)

    ev = pd.read_parquet("data/processed/engine/evals.parquet").set_index(["pos_id", "move"])
    cp = ev["cp"].reindex(pd.MultiIndex.from_frame(va.moves)).to_numpy(float)
    assert not np.isnan(cp).any(), "missing engine scores"
    seg = va.seg
    best = np.full(va.n_pos, -np.inf)
    np.maximum.at(best, seg, wc(cp))
    drop = best[seg] - wc(cp)
    flags = {"blunder": drop >= 0.3, "mistake+": drop >= 0.2}
    band = va.pos.band.to_numpy()
    rows = []
    for b in range(N_BANDS):
        m = band == b
        row = {"band": BAND_EDGES[b], "positions": int(m.sum())}
        for f, fl_ in flags.items():
            row[f"human {f}"] = fl_[va.chosen_row][m].mean()
            for name, pr in probs.items():
                mass = np.zeros(va.n_pos)
                np.add.at(mass, seg, pr * fl_)
                row[f"{name} {f}"] = mass[m].mean()
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "blunders_final.csv", index=False)
    show = df[["band", "positions"] + [c for c in df.columns if c.endswith(" blunder")]].copy()
    for c in show.columns[2:]:
        show[c] = (100 * show[c]).round(1)
    show2 = df[["band"] + [c for c in df.columns if c.endswith("mistake+")]].copy()
    for c in show2.columns[1:]:
        show2[c] = (100 * show2[c]).round(1)
    md = ["# Blunder rates: humans vs a bot sampling from each model (validation, 7,000 positions)\n",
          "`scripts/blunders_final.py`. Lichess's rule on Stockfish depth-10 scores: a drop in winning chances of "
          "≥ 0.3 (15 win-% points) from the best move is a blunder, ≥ 0.2 a mistake or worse. Model columns: the "
          "probability a bot sampling from the model plays such a move. Percent.\n",
          "## Blunders\n", show.to_markdown(index=False), "", "## Mistakes or worse\n", show2.to_markdown(index=False), ""]
    (OUT / "blunders_final.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
