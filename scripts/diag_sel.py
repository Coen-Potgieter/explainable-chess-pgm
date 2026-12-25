"""Which moves does candidate selection miss at depth 2? (docs/design.md §3.10, diagnostic)

For a random sample of (validation position, root move) pairs, searches every reply and every
follow-up in the Python reference, with the frozen evaluator for the position's band and cell.

Our side (hard max): for each reply, the follow-up with the highest leaf value. Is it forcing?
Among quiet moves, its rank by habit, by policy (habit + V after the move) and by V after the
move alone (static, unresolved).

Opponent's side (softmin): each reply's depth-2 value and its weight in the softmin with the
band's τ from the d2full mixture fit. Weight captured by forcing replies + the top 6 quiet replies
ranked by habit, by policy, or by lowest depth-1 value (one resolved leaf per reply, no follow-ups).
Also how depth-1 values compare with depth-2 values (the reductions' bias).

Usage: python scripts/diag_sel.py [--n 400] [--workers 7]
Writes results/v3/search_sel_diag.md.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.lookahead import move_features, root_balance  # noqa: E402
from ecp.search_b import Evaluator, leaf_value, phi_tilde  # noqa: E402
from ecp.v3data import add_descriptors, phase_index  # noqa: E402

FIT = Path("data/v3/fits/r2f_v3f_six.npz")
PARAMS = Path("results/v3/search_B_params_d2full.csv")
K = 6
_ev = None


def _init():
    global _ev
    z = np.load(FIT)
    _ev = (list(z["features"]), z["W_draws"].mean(axis=0), z["mean"], z["std"])


def forcing(b, m):
    return b.is_capture(m) or bool(m.promotion) or b.gives_check(m)


def ranks(scores):
    """Rank 0 = highest score (ties: earlier first)."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    r = [0] * len(scores)
    for pos, i in enumerate(order):
        r[i] = pos
    return r


def quiet_scores(b, ev, moves, last_cap):
    """habit, policy and static V (mover's side) for quiet moves."""
    me, rb = b.turn, root_balance(b)
    h, v = [], []
    for m in moves:
        h.append(ev.habit(np.asarray(move_features(b, m, last_cap))))
        b.push(m)
        v.append(ev.value(phi_tilde(b, me, rb, ev.phi_names)))
        b.pop()
    return h, [x + y for x, y in zip(h, v)], v


def _one(task):
    fen, band, cell, uci, tau = task
    feats, W, mean, std = _ev
    ev = Evaluator.from_fit(feats, W[band, cell], mean, std)
    b = chess.Board(fen)
    us, rb = b.turn, root_balance(b)
    a = chess.Move.from_uci(uci)
    ca = a.to_square if b.is_capture(a) else None
    b.push(a)
    if b.is_game_over():
        return None
    ours, replies = [], []
    rmoves = list(b.legal_moves)
    rq = [r for r in rmoves if not forcing(b, r)]
    rh, rp, _ = quiet_scores(b, ev, rq, ca)
    rqi = {r: i for i, r in enumerate(rq)}
    rh_rank, rp_rank = ranks(rh), ranks(rp)
    for r in rmoves:
        cr = r.to_square if b.is_capture(r) else None
        b.push(r)
        d1 = leaf_value(b, ev, us, rb)
        if b.is_game_over():
            d2 = ev.value(phi_tilde(b, us, rb, ev.phi_names))
        else:
            fm = list(b.legal_moves)
            vals = []
            for f in fm:
                b.push(f)
                vals.append(leaf_value(b, ev, us, rb))
                b.pop()
            j = int(np.argmax(vals))
            best = fm[j]
            d2 = vals[j]
            fq = [f for f in fm if not forcing(b, f)]
            row = {"forcing": forcing(b, best), "n_quiet": len(fq)}
            if fq:
                h, p, v = quiet_scores(b, ev, fq, cr)
                if not row["forcing"]:
                    i = fq.index(best)
                    row.update(habit_rank=ranks(h)[i], policy_rank=ranks(p)[i], value_rank=ranks(v)[i])
                fv = dict(zip(fm, vals))
                forced_best = max([fv[f] for f in fm if forcing(b, f)], default=-np.inf)
                for name, sc in (("habit", h), ("policy", p), ("value", v)):
                    top = [fq[i] for i in np.argsort(sc)[::-1][:K]]
                    row[f"loss_{name}"] = d2 - max(forced_best, max(fv[f] for f in top))
            ours.append(row)
        b.pop()
        f_r = forcing(b, r)
        replies.append({"d1": d1, "d2": d2, "forcing": f_r,
                        "habit_rank": -1 if f_r else rh_rank[rqi[r]],
                        "policy_rank": -1 if f_r else rp_rank[rqi[r]]})
    rp_df = pd.DataFrame(replies)
    w = np.exp(-(rp_df.d2 - rp_df.d2.min()) / tau)
    w = w / w.sum()
    quiet = ~rp_df.forcing
    d1_rank = rp_df.d1.where(quiet).rank(method="first")  # lowest d1 = most dangerous
    keep = {"habit": rp_df.forcing | (rp_df.habit_rank < K), "policy": rp_df.forcing | (rp_df.policy_rank < K),
            "d1low": rp_df.forcing | (d1_rank <= K)}
    rep = {f"w_{k}": float(w[m].sum()) for k, m in keep.items()}
    rep["w_forcing"] = float(w[rp_df.forcing].sum())
    rep["n_replies"] = len(rp_df)
    rep["n_quiet"] = int(quiet.sum())
    rep["d2_minus_d1"] = float((rp_df.d2 - rp_df.d1).mean())
    rep["d2_minus_d1_sd"] = float((rp_df.d2 - rp_df.d1).std())
    rep["corr_d1_d2"] = float(np.corrcoef(rp_df.d1, rp_df.d2)[0, 1]) if len(rp_df) > 2 else np.nan
    return ours, rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
    pos = pd.read_parquet("data/v3/old/processed/positions")
    pos = pos[pos.pos_id.isin(ids) & (pos.split == "val")].reset_index(drop=True)
    pos = add_descriptors(pos)
    cell = phase_index(pos, "six")
    taus = pd.read_csv(PARAMS).query("model == 'B_d2full mixture'").set_index("band").tau
    edges = sorted(taus.index)
    rng = np.random.default_rng(0)
    tasks = []
    for j in rng.choice(len(pos), a.n, replace=False):
        b = chess.Board(pos.fen[j])
        ms = list(b.legal_moves)
        m = ms[rng.integers(len(ms))]
        band = int(pos.band[j])
        tasks.append((pos.fen[j], band, int(cell[j]), m.uci(), float(taus[edges[band]])))
    ours, reps = [], []
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        for i, res in enumerate(ex.map(_one, tasks, chunksize=2), 1):
            if res:
                ours += res[0]
                reps.append(res[1])
            if i % 50 == 0:
                print(f"{i}/{len(tasks)}", flush=True)
    o, r = pd.DataFrame(ours), pd.DataFrame(reps)
    q = o[~o.forcing]
    lines = ["# Which moves does candidate selection miss at depth 2? (diagnostic, §3.10)\n",
             f"{len(r)} (validation position, random root move) pairs, {len(o):,} replies, every follow-up searched; "
             f"frozen evaluator; softmin τ per band from the d2full mixture. k = {K}.\n",
             "## Our follow-ups (hard max)\n",
             f"- Best follow-up is forcing: {o.forcing.mean():.1%}; quiet: {(~o.forcing).mean():.1%} "
             f"(mean {o.n_quiet.mean():.1f} quiet moves available).",
             f"- Quiet best move in the top {K} by habit: {(q.habit_rank < K).mean():.1%}; by policy: "
             f"{(q.policy_rank < K).mean():.1%}; by static value: {(q.value_rank < K).mean():.1%}.",
             f"- Median rank of the quiet best move: habit {q.habit_rank.median():.0f}, policy "
             f"{q.policy_rank.median():.0f}, static value {q.value_rank.median():.0f}.",
             "- Value lost per reply when keeping forcing + top 6 quiet (evaluator units, mean / share > 0.05): "
             + "; ".join(f"{n} {o[f'loss_{n}'].mean():.3f} / {(o[f'loss_{n}'] > 0.05).mean():.1%}"
                         for n in ("habit", "policy", "value")) + ".",
             "",
             "## The opponent's replies (softmin)\n",
             f"- Replies per root move: {r.n_replies.mean():.1f}, quiet {r.n_quiet.mean():.1f}.",
             f"- Softmin weight on forcing replies: {r.w_forcing.mean():.1%}. With the top {K} quiet replies added, by "
             f"habit: {r.w_habit.mean():.1%}; by policy: {r.w_policy.mean():.1%}; by lowest depth-1 value: "
             f"{r.w_d1low.mean():.1%}.",
             f"- Depth 2 minus depth 1 per reply: mean {r.d2_minus_d1.mean():.3f} (within-move sd "
             f"{r.d2_minus_d1_sd.mean():.3f}); correlation of depth-1 with depth-2 values within a root move: "
             f"{r.corr_d1_d2.mean():.3f}.",
             ""]
    Path("results/v3/search_sel_diag.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
