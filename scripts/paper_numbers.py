"""Numbers quoted in the paper (docs/paper) that no other script writes.

Parts (each writes one section of results/v3/paper_numbers.md, and --part all runs the cheap ones):
- test: uniform baseline on the test split, and the final model's gains with 90% intervals
  resampling games and, as a check, resampling players (data/v3/final/metrics_full_test.parquet).
- weights: selected posterior weights of the official v3f fit by band (mean and median), as quoted
  in the text and plotted in the weights figure (data/v3/fits/r2f_v3f_six.npz).
- depth: in the final fit, the depth-3 share among the lookahead components only (results/v3/final_full_test.md
  parameters, recomputed from data/v3/final/params_full.npz is not needed: the table values are used).
- cost: the selection's cost against full width at depths 2-4, paired by game, on the development
  sample (data/v3/search/nll_ladder4.npz, nll_fullwidth.npz).
- example: the Two Knights example of the explanations section, from the demo model
  (web/public/model, src/ecp/web_v3.contrast, native search).
- stockfish (slow, refits the control): top-1 and top-3 of the Stockfish depth-10 mixture on the
  development sample (recipe of scripts/fit_controls.py).

Usage: python scripts/paper_numbers.py --part all|test|weights|depth|cost|example|stockfish
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecp.dataset import load  # noqa: E402
from ecp.pgn_stream import BAND_EDGES  # noqa: E402
from ecp.v3data import cluster_boot, weighted_mean  # noqa: E402
from ecp.v3features import V3F_FEATURES  # noqa: E402

OUT = Path("results/v3/paper_numbers.md")
CELLS = ["opening", "middlegame with queens", "middlegame without queens", "queen endgame", "rook endgame",
         "minor-piece endgame"]
FINAL = "fixed: official v3f + B | nll"
OFFICIAL = "official v3f (hierarchical, six cells, full train) | nll"
V3F = "v3f | nll"


def part_test() -> list[str]:
    d = load("test", root=Path("data/v3/processed"), features=list(V3F_FEATURES)[:1])
    pos = d.pos.reset_index(drop=True)
    m = pd.read_parquet("data/v3/final/metrics_full_test.parquet").set_index("pos_id").loc[pos.pos_id]
    w, g, pl = pos.w.to_numpy(), pos.game_id.to_numpy(), pos.mover.to_numpy()
    n = pos.n_legal.to_numpy(float)
    rows = [{"quantity": "uniform over legal moves: NLL", "value": weighted_mean(np.log(n), w), "lo": np.nan, "hi": np.nan,
             "lo (players)": np.nan, "hi (players)": np.nan},
            {"quantity": "uniform over legal moves: top-1", "value": weighted_mean(1 / n, w), "lo": np.nan, "hi": np.nan,
             "lo (players)": np.nan, "hi (players)": np.nan}]
    for name, a, b in (("lookahead: official v3f minus final", OFFICIAL, FINAL),
                       ("final against per-band maximum likelihood (v3f)", V3F, FINAL),
                       ("official v3f against per-band maximum likelihood", V3F, OFFICIAL),
                       ("final minus Maia-1", FINAL, "Maia-1 (matched net) | nll")):
        diff = m[a].to_numpy() - m[b].to_numpy()
        lo, hi = cluster_boot(diff, g, w)
        plo, phi = cluster_boot(diff, pl, w)
        rows.append({"quantity": name, "value": weighted_mean(diff, w), "lo": lo, "hi": hi,
                     "lo (players)": plo, "hi (players)": phi})
    df = pd.DataFrame(rows)
    return ["## Test split: uniform baseline and paired gains\n",
            f"56,000 test positions, weighted by `w`. Uniform: log of the number of legal moves, and 1 / that number "
            f"for top-1. Gains in nats; 90% intervals resampling games (as everywhere else) and, as a check, resampling "
            f"players ({len(np.unique(pl)):,} movers, {len(np.unique(g)):,} games).\n",
            df.round(4).to_markdown(index=False), ""]


def part_weights() -> list[str]:
    z = np.load("data/v3/fits/r2f_v3f_six.npz")
    W = z["W_draws"]  # (S, bands, cells, F)
    feats = list(V3F_FEATURES)
    sel = [("s_material", [0, 1, 3, 4, 5]), ("s_swing", [0, 1, 3, 4, 5]), ("m_pop_band", [0]), ("m_pop_gap", [0]),
           ("s_center_control", [0, 4, 5]), ("s_threat", [0]), ("s_king_pressure", [0]), ("s_king_shield", [0, 1, 2, 3, 4, 5])]
    rows = []
    for f, cells in sel:
        i = feats.index(f)
        for c in cells:
            for stat, fn in (("mean", np.mean), ("median", np.median)):
                v = fn(W[:, :, c, i], axis=0)
                rows.append({"feature": f, "cell": CELLS[c], "stat": stat, **{str(BAND_EDGES[b]): v[b] for b in range(len(v))}})
    df = pd.DataFrame(rows)
    return ["## Selected weights of the official v3f fit, by band\n",
            "`data/v3/fits/r2f_v3f_six.npz`, 200 posterior draws; weights per standard deviation of the feature.\n",
            df.round(2).to_markdown(index=False), ""]


def part_depth() -> list[str]:
    txt = Path("results/v3/final_full_test.md").read_text()
    rows = []
    for line in txt.splitlines():
        if line.startswith("| fixed: official v3f + B ") and "careless" not in line:
            c = [x.strip() for x in line.strip("|").split("|")]
            if len(c) != 10 or not c[1].isdigit():
                continue
            band, r0, r1, r2, r3, tau, beta = int(c[1]), *map(float, c[4:10])
            rows.append({"band": band, "no lookahead": r0, "depth 3": r3, "depth 3 among lookahead": r3 / (r1 + r2 + r3),
                         "tau": tau, "beta": beta})
    df = pd.DataFrame(rows)
    return ["## Final fit: the depth-3 share among the lookahead components\n",
            "From the fitted parameters in `results/v3/final_full_test.md` (fixed: official v3f + B): depth 3 / "
            "(depth 1 + depth 2 + depth 3).\n", df.round(3).to_markdown(index=False), ""]


def part_cost() -> list[str]:
    from run_m10 import boot_gain
    a = np.load("data/v3/search/nll_ladder4.npz")
    b = np.load("data/v3/search/nll_fullwidth.npz")
    assert (a["game_id"] == b["game_id"]).all() and np.allclose(a["v3f"], b["v3f"])
    rows = []
    for k, full in ((2, "B_d2full mixture"), (3, "B_d3ab mixture"), (4, "B_d4ab mixture")):
        sel = f"B_d{k}_rd6c_fv12 mixture"
        mean, lo, hi = boot_gain(a[sel], b[full], a["game_id"], np.random.default_rng(0))
        rows.append({"depth": k, "selection NLL": a[sel].mean(), "full-width NLL": b[full].mean(),
                     "cost of the selection": mean, "lo": lo, "hi": hi})
    df = pd.DataFrame(rows)
    return ["## Cost of the selection against full width (development sample)\n",
            "7,000 validation positions; each depth mixed with depth 0; selection NLL minus full-width NLL, paired, "
            "90% intervals resampling games (`run_m10.boot_gain`, seed 0).\n", df.round(4).to_markdown(index=False), ""]


def part_example() -> list[str]:
    import chess
    from check_web_v3 import MODEL_DIR, native_search
    from ecp import web_v3
    meta = (MODEL_DIR / "meta.json").read_text()
    web_v3.init(meta, (MODEL_DIR / "weights.bin").read_bytes())
    web_v3.set_popularity(gzip.decompress((MODEL_DIR / "pop.json.gz").read_bytes()).decode())
    m = json.loads(meta)
    web_v3.set_search(native_search([(e[:20], e[20:40], e[40:56], e[56:72]) for e in m["evaluators"]]))
    b = chess.Board()
    hist = []
    for san in ["e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6"]:
        mv = b.parse_san(san)
        hist.append(mv.uci())
        b.push(mv)
    r = json.loads(web_v3.contrast(chess.STARTING_FEN, json.dumps(hist), 1, 5))  # start + game so far
    lines = ["## The Two Knights example (explanations section)\n",
             f"FEN `{b.fen()}`, demo model (`web/public/model`), `web_v3.contrast` with bands 1200 and 2000.\n",
             f"- favourite at 1200: {r['top_weak']['san'] if 'san' in r['top_weak'] else r['top_weak']}; "
             f"at 2000: {r['top_strong']['san'] if 'san' in r['top_strong'] else r['top_strong']}"]
    if not r["agree"]:
        lines += [f"- P(2000's favourite) at 1200, 2000: {r['p_a'][0]:.3f}, {r['p_a'][1]:.3f}",
                  f"- P(1200's favourite) at 1200, 2000: {r['p_c'][0]:.3f}, {r['p_c'][1]:.3f}",
                  f"- change in log odds from principles: {r['principles']:.3f} (factor {np.exp(r['principles']):.2f})",
                  f"- change in log odds from lookahead: {r['lookahead']:.3f} (factor {np.exp(r['lookahead']):.2f})",
                  "- largest principle terms (difference in weights times difference in features, towards the 2000's favourite):"]
        for t in r["terms"]:
            lines.append(f"  - {json.dumps(t)}")
    return lines + [""]


def part_stockfish() -> list[str]:
    import jax
    import jax.numpy as jnp
    from compare_search import ROOT
    from fit_controls import D, fit_ctrl
    from run_m10 import L2, calc_features, scored
    from ecp.clogit import fit_clogit, segment_log_softmax
    from ecp.dataset import Standardizer
    from ecp.metrics import per_position_metrics
    from ecp.pgn_stream import N_BANDS
    ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
    data = {}
    for s in ("train", "val"):
        d = load(s, root=ROOT, features=list(V3F_FEATURES))
        data[s] = scored(d.subset(d.pos.pos_id.isin(ids).to_numpy()))
    tr, va = data["train"], data["val"]
    sc = Standardizer.fit(tr.X)
    Xtr, Xva = sc.transform(tr.X), sc.transform(va.X)
    base = fit_clogit(Xtr, tr.seg, tr.chosen_row, tr.pos.band.to_numpy(), N_BANDS, list(V3F_FEATURES), l2=L2)
    Ftr, Fva = calc_features(tr, 10), calc_features(va, 10)
    fs = Standardizer.fit(Ftr)
    p, _, nit = fit_ctrl(D(tr, Xtr, fs.transform(Ftr)), "features", 1, base.W)
    dv = D(va, Xva, fs.transform(Fva))
    w, extra, logit_pi = (jnp.asarray(x) for x in p)
    u = jnp.sum(w[dv.row_band] * dv.X, axis=1)
    c0 = segment_log_softmax(u, dv.seg, dv.N)
    c1 = segment_log_softmax(u + jnp.sum(extra[dv.row_band] * dv.F, axis=1), dv.seg, dv.N)
    lpi = jax.nn.log_softmax(jnp.concatenate([jnp.zeros((N_BANDS, 1)), logit_pi], axis=1), axis=1)[dv.row_band]
    lp = np.asarray(jax.scipy.special.logsumexp(lpi + jnp.stack([c0, c1], 1), axis=1), np.float64)
    m = per_position_metrics(lp, va.seg, va.chosen_row)
    return ["## Stockfish depth-10 mixture: top-1 and top-3 (development sample)\n",
            "7,000 validation positions; refitted with the recipe of `scripts/fit_controls.py` (SF_d10 mixture).\n",
            f"NLL {m.nll.mean():.4f}, top-1 {m.top1.mean():.4f}, top-3 {m.top3.mean():.4f} ({nit} iterations)", ""]


PARTS = {"test": part_test, "weights": part_weights, "depth": part_depth, "cost": part_cost, "example": part_example,
         "stockfish": part_stockfish}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", *PARTS])
    a = ap.parse_args()
    names = [n for n in PARTS if n != "stockfish"] if a.part == "all" else [a.part]
    sections = {}
    if OUT.exists():  # keep the other parts' sections
        for block in re.split(r"(?m)^(?=## )", OUT.read_text()):
            if block.startswith("## "):
                sections[block.splitlines()[0]] = block.rstrip("\n").split("\n")
    for n in names:
        lines = PARTS[n]()
        sections[lines[0].rstrip("\n")] = [lines[0].rstrip("\n")] + lines[1:]
        print("\n".join(lines), flush=True)
    head = ["# Numbers quoted in the paper that no other script writes\n", "`scripts/paper_numbers.py`.\n"]
    OUT.write_text("\n".join(head + [l for s in sections.values() for l in s]).rstrip("\n") + "\n")


if __name__ == "__main__":
    main()
