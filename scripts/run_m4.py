"""M4: principles vs tactics (RQ3) and the engine baseline.

Part A, decomposition (uses M2's per-position validation results):
    principle value = NLL(T) - NLL(TP)  (what principles add on top of tactics)
    tactical value  = NLL(P) - NLL(TP)  (what tactics add on top of principles)
broken down by phase × quiet/tactical and by band, with bootstrap 90% intervals over positions.

Part B, engine (uses data/processed/engine/evals.parquet, a stratified subsample):
    B2  engine-softmax: softmax over -cp_loss with a per-band temperature (Regan-style)
    E+TP: engine cp_loss added as one more feature to the full model
All engine comparisons are fitted on the engine train subsample and evaluated on the engine
val subsample. TP is refitted on the same subsample so the comparison is like for like.

Writes results/m4/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.pgn_stream import N_BANDS, band_label  # noqa: E402

OUT = Path("results/m4")
RNG = np.random.default_rng(0)


def boot_ci(x: np.ndarray, n: int = 1000) -> tuple[float, float, float]:
    means = np.array([x[RNG.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(x.mean()), float(np.percentile(means, 5)), float(np.percentile(means, 95))


def part_a() -> pd.DataFrame:
    per_pos = pd.read_pickle("results/m2/per_pos_val.pkl")
    val_pos = load("val").pos
    d = pd.DataFrame({
        "phase": val_pos["phase"],
        "quiet": np.where(val_pos["tactical"], "tactical", "quiet"),
        "band": val_pos["band"].map(band_label),
        "principle_value": per_pos["T_tactical"]["nll"].to_numpy() - per_pos["TP_full"]["nll"].to_numpy(),
        "tactical_value": per_pos["P_principle"]["nll"].to_numpy() - per_pos["TP_full"]["nll"].to_numpy(),
        "nll_TP": per_pos["TP_full"]["nll"].to_numpy(),
        "nll_uniform": per_pos["B0_uniform"]["nll"].to_numpy(),
    })
    rows = []
    for keys, g in list(d.groupby(["phase", "quiet"])) + list(d.groupby(["band"])):
        keys = keys if isinstance(keys, tuple) else (keys,)
        pv = boot_ci(g["principle_value"].to_numpy())
        tv = boot_ci(g["tactical_value"].to_numpy())
        # Share of the full model's gain over uniform that each group adds uniquely.
        gain = (g["nll_uniform"] - g["nll_TP"]).mean()
        rows.append({
            "group": " / ".join(map(str, keys)), "n": len(g),
            "principle_value": pv[0], "pv_q05": pv[1], "pv_q95": pv[2],
            "tactical_value": tv[0], "tv_q05": tv[1], "tv_q95": tv[2],
            "gain_over_uniform": gain,
            "principle_unique_share": pv[0] / gain, "tactical_unique_share": tv[0] / gain,
        })
    return pd.DataFrame(rows)


def part_b() -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = pd.read_parquet("data/processed/engine/evals.parquet")
    keep = set(ev["pos_id"])
    out = []
    data = {}
    for split in ("train", "val"):
        d = load(split)
        d = d.subset(d.pos["pos_id"].isin(keep).to_numpy())
        m = d.moves.merge(ev[["pos_id", "move", "cp_loss"]], on=["pos_id", "move"], how="left")
        # Moves missing from the engine output (rare) get the worst observed loss.
        cp = m["cp_loss"].fillna(m.groupby("pos_id")["cp_loss"].transform("max")).fillna(1500)
        data[split] = (d, (-cp.to_numpy() / 100.0).astype(np.float32)[:, None])
    (tr, etr), (va, eva) = data["train"], data["val"]
    print(f"engine subsample: train={tr.n_pos:,} val={va.n_pos:,}", flush=True)
    scaler = Standardizer.fit(tr.X)
    Xtr, Xva = scaler.transform(tr.X), scaler.transform(va.X)
    gtr, gva = tr.pos["band"].to_numpy(), va.pos["band"].to_numpy()

    def evaluate(name, Xa, Xb, l2=1e-3):
        m = fit_clogit(Xa, tr.seg, tr.chosen_row, gtr, N_BANDS, [f"f{i}" for i in range(Xa.shape[1])], l2=l2)
        pp = per_position_metrics(m.utilities(Xb, gva[va.seg]), va.seg, va.chosen_row)
        out.append({"model": name, "nll": pp["nll"].mean(), "top1": pp["top1"].mean(),
                    "top3": pp["top3"].mean(), "n": len(pp)})
        print(f"  {out[-1]}", flush=True)
        return m

    pp0 = per_position_metrics(np.zeros(len(va.seg)), va.seg, va.chosen_row)
    out.append({"model": "B0_uniform", "nll": pp0["nll"].mean(), "top1": pp0["top1"].mean(),
                "top3": pp0["top3"].mean(), "n": len(pp0)})
    see = tr.features.index("see_gain")
    evaluate("B1_material", Xtr[:, [see]], Xva[:, [see]])
    m_e = evaluate("B2_engine_softmax", etr, eva, l2=0.0)
    evaluate("TP_full (refit on subsample)", Xtr, Xva)
    evaluate("E+TP", np.hstack([Xtr, etr]), np.hstack([Xva, eva]))
    temps = pd.DataFrame({"band": [band_label(b) for b in range(N_BANDS)],
                          "engine_weight_per_pawn": m_e.W[:, 0]})
    temps.to_csv(OUT / "engine_temperature_by_band.csv", index=False)
    return pd.DataFrame(out), temps


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a = part_a()
    a.to_csv(OUT / "decomposition.csv", index=False)
    with open(OUT / "summary.md", "w") as fh:
        fh.write("# M4 results (validation split)\n\n## A. Principles vs tactics\n\n")
        fh.write("Values are reductions in mean NLL per position (nats). principle_value = NLL(T) - NLL(TP); "
                 "tactical_value = NLL(P) - NLL(TP). Intervals are 90% bootstrap intervals over positions.\n\n")
        fh.write(a.round(4).to_markdown(index=False))
        if Path("data/processed/engine/evals.parquet").exists():
            b, temps = part_b()
            b.to_csv(OUT / "engine_comparison.csv", index=False)
            fh.write("\n\n## B. Engine baseline and engine ablation (engine subsample)\n\n")
            fh.write(b.round(4).to_markdown(index=False))
            fh.write("\n\nEngine-softmax weight per pawn of centipawn loss, by band (higher = more engine-like):\n\n")
            fh.write(temps.round(4).to_markdown(index=False))
        fh.write("\n")
    print(open(OUT / "summary.md").read())


if __name__ == "__main__":
    main()
