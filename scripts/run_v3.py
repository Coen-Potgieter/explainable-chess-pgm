"""v3 experiments (docs/plan-next.md): phase schemes, feature lift, data lift, ablation.

Every model is the HIER_v2 recipe: per band × phase-cell MLE (L2 = 1e-4) as the starting
point, then the hierarchical prior (model_v2: phase cells pooled to a shared mean, random walk
over bands) fitted by SVI, 800 steps. Scored on validation only, as the plug-in posterior mean.
Metrics are weighted by `w` (inverse sampling weight, reweighting endgame oversampling to the
natural phase mix) when the positions table has it; intervals resample whole games.

Usage:
    python scripts/run_v3.py phase --root data/processed --features v2 --tag old_v2
    python scripts/run_v3.py compare --root data/v3/processed --scheme three --sets v2 v3base v3 --tag new
    python scripts/run_v3.py ablate --root data/v3/processed --scheme three --tag new
    python scripts/run_v3.py datalift --scheme six --sets v2 v3   (old-data vs new-data fits, both on new val)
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
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.features import FEATURES  # noqa: E402
from ecp.hier import fit_svi, init_from_mle_v2, model_v2  # noqa: E402
from ecp.lookahead import MOVE_FEATURES, STATE_FEATURES  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.pgn_stream import N_BANDS  # noqa: E402
from ecp.v3data import PHASE_SCHEMES, add_descriptors, cluster_boot, phase_index, weighted_mean  # noqa: E402
from ecp.v3features import NEW_MOVE, NEW_STATE, V3_FEATURES  # noqa: E402

OUT = Path("results/v3")
FITS = Path("data/v3/fits")
L2 = 1e-4
STEPS, LR = 800, 0.005

FEATURE_SETS = {
    "v2": list(FEATURES),
    "v3base": [f"m_{k}" for k in MOVE_FEATURES] + [f"s_{k}" for k in STATE_FEATURES],
    "v3": list(V3_FEATURES),
}
GROUPS = {  # drop-group ablation: sets of related or collinear features
    "popularity": ["m_pop_band", "m_pop_strong"],
    "tactics": ["m_creates_fork", "m_pins"],
    "minor_pieces": ["s_bishop_pair", "s_bishop_vs_knight", "s_bad_bishop", "s_outposts"],
    "king_safety": ["s_king_shield", "s_king_exposure", "s_king_pressure"],
    "mobility": ["s_mobility", "s_opp_mobility"],
    "reactive": ["m_responds_last", "m_is_recapture"],
}


def load_split(root: Path, split: str, features: list[str]):
    d = load(split, root=root, features=features)
    d.pos = add_descriptors(d.pos)
    return d


def fit_model(train, scheme: str, steps: int = STEPS, log_every: int = 200):
    P = len(PHASE_SCHEMES[scheme])
    ph = phase_index(train.pos, scheme)
    g = train.pos["band"].to_numpy() * P + ph
    W_mle = fit_clogit(train.X, train.seg, train.chosen_row, g, N_BANDS * P, train.features, l2=L2).W
    W_mle = W_mle.reshape(N_BANDS, P, -1)
    fit = fit_svi(train.X, train.seg, train.chosen_row, train.pos["band"].to_numpy(), ph, N_BANDS, P,
                  train.features, steps=steps, lr=LR, init=init_from_mle_v2(W_mle), model_fn=model_v2,
                  log_every=log_every, n_draws=200)
    return W_mle, fit


def score(W: np.ndarray, d, scheme: str) -> pd.DataFrame:
    ph = phase_index(d.pos, scheme)
    rb = d.pos["band"].to_numpy()[d.seg]
    u = np.sum(W[rb, ph[d.seg]] * d.X, axis=1)
    m = per_position_metrics(u, d.seg, d.chosen_row)
    m["game_id"] = d.pos["game_id"].to_numpy()
    m["phase"] = d.pos["phase"].to_numpy()
    m["band"] = d.pos["band"].to_numpy()
    m["w"] = d.pos["w"].to_numpy() if "w" in d.pos else 1.0
    return m


def summary_row(name: str, m: pd.DataFrame, base: pd.DataFrame | None) -> dict:
    w = m["w"].to_numpy()
    row = {"model": name, "nll": weighted_mean(m.nll.to_numpy(), w), "top1": weighted_mean(m.top1.to_numpy(), w),
           "top3": weighted_mean(m.top3.to_numpy(), w)}
    for ph in ["opening", "middlegame", "endgame"]:
        s = m[m.phase == ph]
        row[f"nll_{ph}"] = float(s.nll.mean())
    if base is not None:
        diff = (m.nll - base.nll).to_numpy()
        row["dnll"] = weighted_mean(diff, w)
        row["dnll_lo"], row["dnll_hi"] = cluster_boot(diff, m.game_id.to_numpy(), w)
    return row


def standardise(train, *others):
    sc = Standardizer.fit(train.X)
    for d in (train, *others):
        d.X = sc.transform(d.X)
    return sc


def write(tag: str, title: str, note: str, rows: list[dict], extra: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{tag}.csv", index=False)
    (OUT / f"{tag}.json").write_text(json.dumps(extra, indent=1, default=str))
    lines = [f"# {title}\n", note + "\n", df.round(4).to_markdown(index=False), ""]
    (OUT / f"{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def cmd_phase(args) -> None:
    feats = FEATURE_SETS[args.features]
    train, val = load_split(Path(args.root), "train", feats), load_split(Path(args.root), "val", feats)
    standardise(train, val)
    rows, scored = [], {}
    for scheme in ["three", "none", "six"]:
        t0 = time.time()
        W_mle, fit = fit_model(train, scheme)
        scored[scheme] = score(fit.W_mean, val, scheme)
        r = summary_row(scheme, scored[scheme], scored.get("three") if scheme != "three" else None)
        r["mle_nll"] = weighted_mean(score(W_mle, val, scheme).nll.to_numpy(), scored[scheme]["w"].to_numpy())
        r["cells"] = len(PHASE_SCHEMES[scheme])
        r["seconds"] = round(time.time() - t0)
        rows.append(r)
        print(r, flush=True)
    counts = pd.Series(phase_index(train.pos, "six")).map(dict(enumerate(PHASE_SCHEMES["six"]))).value_counts()
    write(f"phase_{args.tag}", f"Phase schemes ({args.tag}: {args.root}, features {args.features})",
          f"Validation, {val.n_pos:,} positions; train {train.n_pos:,}. HIER_v2 recipe per scheme. dnll = scheme minus "
          "'three' (negative = better), 90% interval resampling games. Training positions per six-scheme cell: "
          + ", ".join(f"{k} {v:,}" for k, v in counts.items()) + ".", rows,
          {"root": args.root, "features": args.features, "l2": L2, "steps": STEPS, "lr": LR})


def cmd_compare(args) -> None:
    rows, base = [], None
    for name in args.sets:
        feats = FEATURE_SETS[name]
        train, val = load_split(Path(args.root), "train", feats), load_split(Path(args.root), "val", feats)
        sc = standardise(train, val)
        t0 = time.time()
        W_mle, fit = fit_model(train, args.scheme)
        m = score(fit.W_mean, val, args.scheme)
        rows.append({**summary_row(name, m, base), "features": len(feats), "seconds": round(time.time() - t0)})
        base = m if base is None else base
        FITS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(FITS / f"{args.tag}_{name}_{args.scheme}.npz", W_draws=fit.W_draws, W_mle=W_mle,
                            mean=sc.mean, std=sc.std, features=np.array(feats))
        print(rows[-1], flush=True)
    write(f"compare_{args.tag}", f"Feature sets ({args.tag}, scheme {args.scheme})",
          f"Validation; dnll = set minus {args.sets[0]} (negative = better), 90% interval resampling games.", rows,
          {"root": args.root, "scheme": args.scheme, "sets": args.sets})


def cmd_ablate(args) -> None:
    feats = FEATURE_SETS["v3"]
    train, val = load_split(Path(args.root), "train", feats), load_split(Path(args.root), "val", feats)
    standardise(train, val)
    _, full = fit_model(train, args.scheme, steps=args.steps, log_every=0)
    base = score(full.W_mean, val, args.scheme)
    rows = [summary_row("full", base, None)]
    drops = {f: [f] for f in feats} if args.all else {f: [f] for f in [f"m_{k}" for k in NEW_MOVE] + [f"s_{k}" for k in NEW_STATE]
                                                       + ["s_king_exposure", "s_doubled", "m_underpromotes"]}
    drops.update({f"group:{k}": v for k, v in GROUPS.items()})
    for name, cols in drops.items():
        keep = [i for i, f in enumerate(feats) if f not in cols]
        tr, va = train.select_features([feats[i] for i in keep]), val.select_features([feats[i] for i in keep])
        t0 = time.time()
        _, fit = fit_model(tr, args.scheme, steps=args.steps, log_every=0)
        m = score(fit.W_mean, va, args.scheme)
        r = summary_row(f"drop {name}", m, base)
        r["seconds"] = round(time.time() - t0)
        rows.append(r)
        print(r, flush=True)
    write(f"ablate_{args.tag}", f"Drop-one / drop-group ablation ({args.tag}, scheme {args.scheme})",
          f"Validation; dnll = model without the feature(s) minus the full v3 model (positive = the feature helps). "
          f"SVI {args.steps} steps per fit.", rows, {"root": args.root, "scheme": args.scheme, "steps": args.steps})


def cmd_datalift(args) -> None:
    """Old-data vs new-data fits of the same feature set and scheme, both scored on the new
    validation split with each fit's own standardisation. Needs compare runs tagged old and new."""
    rows = []
    for name in args.sets:
        feats = FEATURE_SETS[name]
        val = load_split(Path(args.root), "val", feats)
        X = val.X.copy()
        scored = {}
        for tag in ["old", "new"]:
            z = np.load(FITS / f"{tag}_{name}_{args.scheme}.npz")
            assert list(z["features"]) == feats, f"{tag} fit has different features"
            val.X = (X - z["mean"]) / z["std"]
            scored[tag] = score(z["W_draws"].mean(axis=0), val, args.scheme)
        rows.append(summary_row(f"{name} old-data fit", scored["old"], None))
        rows.append(summary_row(f"{name} new-data fit", scored["new"], scored["old"]))
        print(rows[-2:], flush=True)
    write(f"datalift_{args.scheme}", f"Data lift (scheme {args.scheme}, scored on new validation)",
          "Same features and recipe, fitted on the old training data (the v2 games re-featurised, data/v3/old/processed, 225k positions) or the new "
          "(data/v3/processed, 420k); both scored on the new validation split. dnll = new-data fit minus old-data fit "
          "(negative = the new data helps), 90% interval resampling games.", rows,
          {"root": args.root, "scheme": args.scheme, "sets": args.sets})


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("phase")
    p.add_argument("--root", default="data/v3/processed")
    p.add_argument("--features", default="v2", choices=list(FEATURE_SETS))
    p.add_argument("--tag", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--root", default="data/v3/processed")
    c.add_argument("--scheme", default="three", choices=list(PHASE_SCHEMES))
    c.add_argument("--sets", nargs="+", default=["v2", "v3base", "v3"])
    c.add_argument("--tag", required=True)
    a = sub.add_parser("ablate")
    a.add_argument("--root", default="data/v3/processed")
    a.add_argument("--scheme", default="three", choices=list(PHASE_SCHEMES))
    a.add_argument("--steps", type=int, default=400)
    a.add_argument("--all", action="store_true", help="drop every feature, not just new/flagged ones")
    a.add_argument("--tag", required=True)
    dl = sub.add_parser("datalift")
    dl.add_argument("--root", default="data/v3/processed")
    dl.add_argument("--scheme", default="six", choices=list(PHASE_SCHEMES))
    dl.add_argument("--sets", nargs="+", default=["v2", "v3"])
    args = ap.parse_args()
    {"phase": cmd_phase, "compare": cmd_compare, "ablate": cmd_ablate, "datalift": cmd_datalift}[args.cmd](args)


if __name__ == "__main__":
    main()
