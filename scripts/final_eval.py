"""Freeze and final test evaluation (docs/design.md §3.14).

    python scripts/final_eval.py ids [--dry]
        Writes data/v3/final/ids.parquet (pos_id, role): 20,000 random new-data training positions
        (seed 0), 7,000 random validation positions ("check"), and the whole test split. --dry writes
        ids_dry.parquet for a pipeline test that never touches the test split: 400 train, 300 check,
        and 300 *other validation* positions in the test role.
    python scripts/final_eval.py run [--dry] [--tag _final]
        The final model: the official v3f weights (hierarchical, six cells, full training split,
        r2f_v3f_six) held fixed, plus B + careless, with only B's own parameters fitted on the train
        role. As a check against how B was developed, also v3f, v3f + B and v3f + B + careless with
        weights refit on the train role (recipe of fit_latent.py), and for context the official v3f
        alone and Maia-1. B search files: B_{mode}_rs{tag}.npz from b_search.py --ids. Scores the
        check role, stops if the sanity gate fails (the final model must beat the official v3f by
        > 0.05 nats on the check positions, no NaNs), then scores the test role once. Maia-1 (data/maia/preds_v3.parquet from run_maia.py --data v3).
        Writes results/v3/final_{check,test}.md/.csv and data/v3/final/metrics_{role}.parquet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_b  # noqa: E402
import fit_latent as fl  # noqa: E402
from fit_b import BData  # noqa: E402
from run_m10 import L2  # noqa: E402
from ecp.clogit import fit_clogit  # noqa: E402
from ecp.dataset import Standardizer, load  # noqa: E402
from ecp.metrics import per_position_metrics  # noqa: E402
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402
from ecp.v3data import add_descriptors, cluster_boot, phase_index, weighted_mean  # noqa: E402
from ecp.v3features import V3F_FEATURES  # noqa: E402

ROOT = Path("data/v3/processed")
FINAL = Path("data/v3/final")
OUT = Path("results/v3")
OFFICIAL = Path("data/v3/fits/r2f_v3f_six.npz")
MAIA_PREDS = Path("data/maia/preds_v3.parquet")
CHUNK = 4000  # positions per scoring chunk (memory)
GATE = 0.05


def make_ids(dry: bool) -> None:
    pos = pd.read_parquet(ROOT / "positions", columns=["pos_id", "split"])
    rng = np.random.default_rng(0)
    tr = pos.pos_id[pos.split == "train"].to_numpy()
    va = pos.pos_id[pos.split == "val"].to_numpy()
    te = pos.pos_id[pos.split == "test"].to_numpy()
    if dry:
        v = rng.permutation(va)
        parts = {"train": rng.choice(tr, 400, replace=False), "check": v[:300], "test": v[300:600]}
    else:
        parts = {"train": rng.choice(tr, 20000, replace=False), "check": rng.choice(va, 7000, replace=False),
                 "test": te}
    df = pd.concat([pd.DataFrame({"pos_id": v, "role": k}) for k, v in parts.items()], ignore_index=True)
    FINAL.mkdir(parents=True, exist_ok=True)
    f = FINAL / ("ids_dry.parquet" if dry else "ids.parquet")
    df.to_parquet(f, index=False)
    print(f, df.role.value_counts().to_dict())


def load_role(ids: pd.DataFrame, role: str, dry: bool):
    split = {"train": "train", "check": "val", "test": "val" if dry else "test"}[role]
    d = load(split, root=ROOT, features=list(V3F_FEATURES))
    d = d.subset(d.pos.pos_id.isin(set(ids.pos_id[ids.role == role])).to_numpy())
    d.pos = add_descriptors(d.pos)
    assert d.n_pos == (ids.role == role).sum(), f"{role}: {d.n_pos} positions loaded"
    return d


def chunked(d, fn) -> pd.DataFrame:
    """Score d in chunks of positions; fn(sub) -> per-position metrics DataFrame."""
    out = []
    for lo in range(0, d.n_pos, CHUNK):
        m = np.zeros(d.n_pos, bool)
        m[lo:lo + CHUNK] = True
        out.append(fn(d.subset(m)))
    return pd.concat(out, ignore_index=True)


def official_u(d, official) -> np.ndarray:
    """Row utilities under the official v3f fit (posterior mean, band x six phase cells)."""
    W, mean, std = official
    band, ph = d.pos.band.to_numpy(), phase_index(d.pos, "six")
    return np.sum(W[band[d.seg], ph[d.seg]] * ((d.X - mean) / std), axis=1).astype(np.float32)


def bdata(d, sc, fixed: bool, official) -> BData:
    bd = BData(d, sc.transform(d.X), fl.B_MODES)
    if fixed:
        import jax.numpy as jnp
        bd.u0 = jnp.asarray(official_u(d, official))
    return bd


def score_all(d, sc, base, fits, official) -> dict[str, pd.DataFrame]:
    band = d.pos.band.to_numpy()
    X = sc.transform(d.X)
    res = {"v3f": per_position_metrics(base.utilities(X, band[d.seg]), d.seg, d.chosen_row)}
    for name, (spec, p, fixed) in fits.items():
        def fn(sub, spec=spec, p=p, fixed=fixed):
            lp = np.asarray(fl.row_logp(bdata(sub, sc, fixed, official), spec, p), np.float64)
            return per_position_metrics(lp, sub.seg, sub.chosen_row)
        res[name] = chunked(d, fn)
    res["official v3f (hierarchical, six cells, full train)"] = per_position_metrics(official_u(d, official), d.seg,
                                                                                      d.chosen_row)
    if MAIA_PREDS.exists():
        mp = pd.read_parquet(MAIA_PREDS).drop_duplicates("pos_id").set_index("pos_id").reindex(d.pos.pos_id)
        if mp.p_played.notna().all():
            res["Maia-1 (matched net)"] = pd.DataFrame({"nll": -np.log(mp.p_played.to_numpy()),
                                                       "top1": (mp["rank"] == 0).astype(float).to_numpy(),
                                                       "top3": (mp["rank"] < 3).astype(float).to_numpy()})
        else:
            print(f"Maia: {mp.p_played.isna().sum()} positions missing, not reported", flush=True)
    for m in res.values():
        assert len(m) == d.n_pos
    return res


def report(d, res: dict, role: str, params: pd.DataFrame | None, note: str | None = None) -> pd.DataFrame:
    w = d.pos.w.to_numpy()
    g = d.pos.game_id.to_numpy()
    base = res["v3f"].nll.to_numpy()
    rows = []
    for name, m in res.items():
        row = {"model": name}
        for k in ("nll", "top1", "top3"):
            row[k] = weighted_mean(m[k].to_numpy(), w)
        for k in ("nll", "top1"):
            row[f"{k} (unweighted)"] = float(m[k].mean())
        if name != "v3f":
            diff = base - m.nll.to_numpy()
            row["gain vs v3f"] = weighted_mean(diff, w)
            row["lo"], row["hi"] = cluster_boot(diff, g, w)
        rows.append(row)
    df = pd.DataFrame(rows)
    ph = d.pos.phase.to_numpy()
    by_phase = pd.DataFrame([{"model": n, **{f"nll {p}": float(m.nll[ph == p].mean()) for p in ("opening", "middlegame", "endgame")},
                              **{f"top1 {p}": float(m.top1[ph == p].mean()) for p in ("opening", "middlegame", "endgame")}}
                             for n, m in res.items()])
    band = d.pos.band.to_numpy()
    by_band = pd.DataFrame([{"model": n, **{f"{BAND_EDGES[b]}": weighted_mean(m.nll.to_numpy()[band == b], w[band == b])
                                            for b in range(N_BANDS)}} for n, m in res.items()])
    top_band = pd.DataFrame([{"model": n, **{f"{BAND_EDGES[b]}": weighted_mean(m.top1.to_numpy()[band == b], w[band == b])
                                             for b in range(N_BANDS)}} for n, m in res.items()])
    df.to_csv(OUT / f"final_{role}.csv", index=False)
    md = [f"# Final evaluation, {role} positions (docs/design.md §3.14)\n",
          note.format(n=d.n_pos) if note else f"{d.n_pos:,} positions, new data. FINAL = official v3f weights (full training split, hierarchical, six cells) "
          "held fixed + B + careless, B's parameters fitted on 20,000 new training positions. Rows without 'official' refit "
          "their weights on those 20,000 (the B development recipe). Maia: pretrained. NLL / top-k weighted by `w` (v3 "
          "protocol) unless marked; gain = NLL improvement over v3f refit on 20k, 90% intervals resampling games.\n",
          df.round(4).to_markdown(index=False), "", "## NLL by phase (unweighted within phase) and top-1\n",
          by_phase.round(4).to_markdown(index=False), "", "## NLL by band (weighted)\n", by_band.round(4).to_markdown(index=False), "",
          "## Top-1 by band (weighted)\n", top_band.round(4).to_markdown(index=False), ""]
    if params is not None:
        md += ["## Fitted parameters by band\n", params.round(3).to_markdown(index=False), ""]
    (OUT / f"final_{role}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    pd.DataFrame({"pos_id": d.pos.pos_id, **{f"{n} | nll": m.nll.to_numpy() for n, m in res.items()}}).to_parquet(
        FINAL / f"metrics_{role}.parquet", index=False)
    return df


def run(dry: bool, tag: str) -> None:
    import jax
    fit_b.SUFFIX = f"_rs{tag}"
    ids = pd.read_parquet(FINAL / ("ids_dry.parquet" if dry else "ids.parquet"))
    tr = load_role(ids, "train", dry)
    sc = Standardizer.fit(tr.X)
    Xtr = sc.transform(tr.X)
    base = fit_clogit(Xtr, tr.seg, tr.chosen_row, tr.pos.band.to_numpy(), N_BANDS, list(V3F_FEATURES), l2=L2)
    z = np.load(OFFICIAL)
    official = (z["W_draws"].mean(axis=0), z["mean"], z["std"])
    assert list(z["features"]) == list(V3F_FEATURES)
    fits = {}
    for name, kind, K, fixed in (("v3f + B", "B", 1, False), ("v3f + B + careless (weights refit on 20k)", "B+temp", 2, False),
                                 ("official v3f + B", "B", 1, True),
                                 ("FINAL: official v3f + B + careless", "B+temp", 2, True)):
        spec = fl.Spec(kind, K, len(V3F_FEATURES))
        p, nit = fl.fit(bdata(tr, sc, fixed, official), spec, base.W, 0)
        fits[name] = (spec, p, fixed)
        print(f"{name}: fitted, {nit} iterations", flush=True)
    spec, p, _ = fits["FINAL: official v3f + B + careless"]
    pi = np.asarray(jax.nn.softmax(np.c_[np.zeros(N_BANDS), np.asarray(p["logit_pi"])], axis=1))
    rho = np.asarray(jax.nn.softmax(np.c_[np.zeros(N_BANDS), np.asarray(p["logit_rho"])], axis=1))
    params = pd.DataFrame({"band": BAND_EDGES[:N_BANDS], "careless share": pi[:, 1], "no lookahead": rho[:, 0],
                           "depth 1": rho[:, 1], "depth 2": rho[:, 2], "depth 3": rho[:, 3],
                           "tau": np.exp(np.asarray(p["log_tau"])), "beta": np.asarray(p["beta"])})
    print(f"careless scale kappa = {float(np.exp(p['log_kappa'][0])):.3f}", flush=True)

    ck = load_role(ids, "check", dry)
    res = score_all(ck, sc, base, fits, official)
    df = report(ck, res, "check_dry" if dry else "check", params)
    off = res["official v3f (hierarchical, six cells, full train)"].nll.to_numpy()
    gain = weighted_mean(off - res["FINAL: official v3f + B + careless"].nll.to_numpy(), ck.pos.w.to_numpy())
    nan = any(m.nll.isna().any() for m in res.values())
    print(f"SANITY GATE: final model's gain over the official v3f on check = {gain:.4f} (need > {GATE}), "
          f"NaNs: {nan}", flush=True)
    if dry:
        print("(dry run: gate not enforced)", flush=True)
    elif nan or not gain > GATE:
        print("SANITY GATE FAILED: test split not scored", flush=True)
        sys.exit(2)
    te = load_role(ids, "test", dry)
    report(te, score_all(te, sc, base, fits, official), "test_dry" if dry else "test", params)
    print("FINAL EVAL DONE", flush=True)


class _Base:
    """Per-band weights with the clogit fit's utilities() interface."""
    def __init__(self, W):
        self.W = W

    def utilities(self, X, g):
        return np.sum(self.W[g] * X, axis=1)


FULL_NOTE = ("{n:,} positions, new data. Every model fitted on the whole training split (420,000 positions; "
             "B searches on the cloud). Both variants are two-stage (leaf evaluator frozen). fixed: the official v3f "
             "weights (hierarchical, six cells) held fixed, only B's own parameters fitted (the final model, without "
             "careless). refit weights: root weights per band refitted together with B's parameters (ablation). "
             "careless rows: ablation. v3f = weights per band, maximum likelihood, on the training split. NLL / top-k "
             "weighted by `w` unless marked; gain = NLL improvement over v3f, 90% intervals resampling games.\n")
FINAL_NAME = "fixed: official v3f + B"
REFIT_NAME = "refit weights: v3f + B"
SWITCH_MARGIN = 0.01  # design §3.14: switch to refit weights only if it beats fixed by > 0.01 and the interval excludes 0


def score_full(roles: list[str], params_file: str) -> None:
    """Score the check / test positions with the parameters fitted on the cloud (fit_final_full.py)."""
    import jax
    import jax.numpy as jnp
    fit_b.SUFFIX = "_rs_final"
    z = np.load(params_file)
    sc = Standardizer(z["sc_mean"], z["sc_std"])
    base = _Base(z["base_W"])
    fits, params = {}, None
    for variant in ("joint", "fixed"):
        for kind, label in (("B", "B"), ("B+temp", "B + careless")):
            spec = fl.Spec(kind, 2 if kind == "B+temp" else 1, len(V3F_FEATURES))
            if f"{variant}|{kind}|w" not in z.files:
                continue
            p = {k: jnp.asarray(z[f"{variant}|{kind}|{k}"]) for k in spec.shapes}
            name = f"{'fixed: official' if variant == 'fixed' else 'refit weights:'} v3f + {label}"
            fits[name] = (spec, p, variant == "fixed")
            pi = np.asarray(jax.nn.softmax(np.c_[np.zeros(N_BANDS), np.asarray(p["logit_pi"])], axis=1))
            rho = np.asarray(jax.nn.softmax(np.c_[np.zeros(N_BANDS), np.asarray(p["logit_rho"])], axis=1))
            kap = float(np.exp(np.asarray(p["log_kappa"])[0])) if kind == "B+temp" else np.nan
            df = pd.DataFrame({"model": name, "band": BAND_EDGES[:N_BANDS],
                               "careless share": pi[:, 1] if kind == "B+temp" else np.nan, "its kappa": kap,
                               "no lookahead": rho[:, 0], "depth 1": rho[:, 1], "depth 2": rho[:, 2],
                               "depth 3": rho[:, 3], "tau": np.exp(np.asarray(p["log_tau"])),
                               "beta": np.asarray(p["beta"])})
            params = df if params is None else pd.concat([params, df], ignore_index=True)
    zo = np.load(OFFICIAL)
    official = (zo["W_draws"].mean(axis=0), zo["mean"], zo["std"])
    ids = pd.read_parquet(FINAL / "ids.parquet")
    for role in roles:
        d = load_role(ids, role, False)
        res = score_all(d, sc, base, fits, official)
        report(d, res, f"full_{role}", params, FULL_NOTE)
        if role == "check" and FINAL_NAME in res and REFIT_NAME in res:
            diff = res[FINAL_NAME].nll.to_numpy() - res[REFIT_NAME].nll.to_numpy()
            gain = weighted_mean(diff, d.pos.w.to_numpy())
            lo, hi = cluster_boot(diff, d.pos.game_id.to_numpy(), d.pos.w.to_numpy())
            pick = REFIT_NAME if gain > SWITCH_MARGIN and lo > 0 else FINAL_NAME
            line = (f"SELECTION RULE (check): refit weights minus fixed = {gain:+.4f} [{lo:+.4f}, {hi:+.4f}] nats "
                    f"(switch needs > {SWITCH_MARGIN} and interval above 0) -> final model: {pick}")
            print(line, flush=True)
            with open(OUT / "final_full_check.md", "a") as f:
                f.write(f"\n## Selection rule (design §3.14)\n\n{line}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ids")
    i.add_argument("--dry", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--dry", action="store_true")
    r.add_argument("--tag", default="_final")
    sc_ = sub.add_parser("score", help="score check/test with the cloud fit (params_full.npz)")
    sc_.add_argument("--roles", nargs="+", default=["check"])
    sc_.add_argument("--params", default=str(FINAL / "params_full.npz"))
    a = ap.parse_args()
    if a.cmd == "score":
        score_full(a.roles, a.params)
    elif a.cmd == "ids":
        make_ids(a.dry)
    else:
        run(a.dry, a.tag)


if __name__ == "__main__":
    main()
