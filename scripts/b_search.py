"""Variant B search (docs/design.md §3.7) on the M10 subsample (train + validation positions with
Stockfish scores): for every legal move, v0 and the leaf values that the opponent's softmin is
taken over. The evaluator is the frozen v3f depth-0 fit (new data), for the position's band and
the root's phase cell.

Modes: d1full (depth 1, every reply), d1cand (depth 1, candidate replies, k = 6),
       d2cand (depth 2, candidate replies and follow-ups, k = 6).
Writes data/v3/search/B_{mode}.npz: pos_id, move (per row), v0, n (leaves per row), vals.

With --engine rust the search runs in the Rust port (ecp_core, docs/design.md §3.8; build with
`maturin develop --release` in rust/ecp_core) and writes B_{mode}_rs.npz, so the Python output
stays as the reference to compare against.

Selection modes (docs/design.md §3.10, Rust only): d2_r<sel>_f<sel>, sel = f (full), hK (habit),
pK (policy), vK (static value), dK (danger: lowest depth-1 value, replies), with a trailing r on
replies for reductions or c for calibrated reductions, e.g. d2_rd6c_fv6. With --parity N, N
random positions per mode are rerun in the Python reference and compared.

Robust runs (--isolate): each chunk runs in a fresh child process with a watchdog (killed and
retried if it takes over 20× the median chunk so far, at least 30 min), because two long batch runs
went wrong nondeterministically (a heap-corruption abort, research log 2026-12-25, and a chunk
that never finished; the same chunks rerun fine). --verify N then recomputes N random positions
one at a time in a fresh process and requires exact equality. Isolated runs save each finished
chunk under data/v3/search/chunks/ and resume from them, and a child that dies counts as a failed
attempt (retried).

Full width by alpha-beta (docs/design.md §3.12, Rust only): d<D>ab, e.g. d4ab; bit-identical to
d<D>_rf_ff. --limit N runs only the first N positions (output B_{mode}_rs_first{N}.npz), for test
runs; --first-limit sets the watchdog for the first chunk (default 3600 s) and the verify
timeout is max(--first-limit, 10 × the median chunk time).

Usage: python scripts/b_search.py --modes d1cand d1full d2cand [--workers 7] [--engine python|rust]
"""

from __future__ import annotations

import argparse
import os
import pickle
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecp.search_b import Evaluator, Sel, b_values, b_values_sel  # noqa: E402
from ecp.v3data import add_descriptors, phase_index  # noqa: E402

FIT = Path("data/v3/fits/r2f_v3f_six.npz")
OUT = Path("data/v3/search")
CHUNK = 1000
MODES = {"d1full": (1, None), "d1cand": (1, 6), "d2cand": (2, 6), "d2full": (2, None)}
_ev, _mode = None, None


def _init(mode: str) -> None:
    global _ev, _mode
    z = np.load(FIT)
    _ev = (list(z["features"]), z["W_draws"].mean(axis=0), z["mean"], z["std"])
    _mode = MODES[mode]


def _one(task):
    pid, fen, band, cell = task
    feats, W, mean, std = _ev
    ev = Evaluator.from_fit(feats, W[band, cell], mean, std)
    moves, v0, leaves = b_values(chess.Board(fen), ev, *_mode)
    return pid, [m.uci() for m in moves], v0, leaves


def rust_evaluators(feats, W, mean, std):
    """One evaluator per (band, cell), arranged in ecp_core's feature order."""
    import ecp_core
    evs = []
    for b in range(W.shape[0]):
        for c in range(W.shape[1]):
            ev = Evaluator.from_fit(feats, W[b, c], mean, std)
            idx = {n: i for i, n in enumerate(ev.phi_names)}
            order = [idx[n] for n in ecp_core.PHI]
            evs.append(([float(x) for x in ev.phi_mean[order]], [float(x) for x in ev.phi_scale[order]],
                        [float(x) for x in ev.psi_mean], [float(x) for x in ev.psi_scale]))
    return evs


AB_ORDER = 2  # alpha-beta move ordering (design §3.12): static-value ordering at nodes with >= 2 plies left


def ab_depth(mode: str) -> int | None:
    """'d4ab' -> 4: full width by alpha-beta below the first reply (design §3.12)."""
    m = re.fullmatch(r"d(\d+)ab", mode)
    return int(m.group(1)) if m else None


def parse_sel_mode(mode: str) -> tuple[int, Sel, Sel] | None:
    """'d2_rh6r_fp6' -> (2, Sel reply, Sel follow); None for the fixed MODES and alpha-beta modes."""
    if mode in MODES or ab_depth(mode) is not None:
        return None
    d, r, f = mode.split("_")
    assert d[0] == "d" and r[0] == "r" and f[0] == "f", mode
    return int(d[1:]), Sel.parse(r[1:]), Sel.parse(f[1:])


def _rs(s: Sel) -> tuple:
    return (s.k, s.rank, s.reduce, s.calibrate)


def _rust_call(mode, fens, idx, evs, threads):
    import ecp_core
    if ab_depth(mode) is not None:
        return ecp_core.b_values_ab_batch(fens, idx, evs, ab_depth(mode), AB_ORDER, threads)
    sm = parse_sel_mode(mode)
    if sm is None:
        depth, k = MODES[mode]
        return ecp_core.b_values_batch(fens, idx, evs, depth, k, threads)
    depth, reply, follow = sm
    return ecp_core.b_values_sel_batch(fens, idx, evs, depth, _rs(reply), _rs(follow), threads)


def _child(conn, mode, fens, idx, evs, threads):
    conn.send(_rust_call(mode, fens, idx, evs, threads))
    conn.close()


def isolated_call(mode, fens, idx, evs, threads, timeout):
    """One chunk in a fresh process; None if it timed out or died."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_child, args=(send, mode, fens, idx, evs, threads))
    p.start()
    send.close()
    try:
        out = recv.recv() if recv.poll(timeout) else None
    except EOFError:  # the child died (e.g. the rare malloc abort, research log)
        out = None
    if out is None:
        p.terminate()
    p.join()
    if out is None:
        print(f"  child exit code {p.exitcode}", flush=True)
    return out


def run_rust(mode: str, pos: pd.DataFrame, cell: np.ndarray, threads: int, parity: int = 0,
             isolate: bool = False, chunk: int = CHUNK, verify: int = 0, first_limit: float = 3600.0,
             tag: str = "") -> None:
    import ecp_core
    z = np.load(FIT)
    feats, W, mean, std = list(z["features"]), z["W_draws"].mean(axis=0), z["mean"], z["std"]
    evs = rust_evaluators(feats, W, mean, std)
    idx = (pos.band.astype(int).to_numpy() * W.shape[1] + cell.astype(int)).tolist()
    sm = parse_sel_mode(mode)
    if ab_depth(mode) is not None:
        call = lambda f, i: _rust_call(mode, f, i, evs, threads)  # noqa: E731
    elif sm is None:
        depth, k = MODES[mode]
        call = lambda f, i: ecp_core.b_values_batch(f, i, evs, depth, k, threads)  # noqa: E731
    else:
        depth, reply, follow = sm
        call = lambda f, i: ecp_core.b_values_sel_batch(f, i, evs, depth, _rs(reply), _rs(follow), threads)  # noqa: E731
    if parity and sm is not None:
        rng = np.random.default_rng(0)
        bad, worst = 0, 0.0
        for j in rng.choice(len(pos), parity, replace=False):
            ev = Evaluator.from_fit(feats, W[pos.band.iloc[j], cell[j]], mean, std)
            ms, v0, lv = b_values_sel(chess.Board(pos.fen.iloc[j]), ev, depth, reply, follow)
            r = call([pos.fen.iloc[j]], [idx[j]])
            vr = np.frombuffer(r[4], np.float32)
            vp = np.array([x for l in lv for x in l], np.float32)
            nr = np.frombuffer(r[3], np.uint32)
            ok = r[1] == [m.uci() for m in ms] and list(nr) == [len(l) for l in lv] and len(vr) == len(vp)
            worst = max(worst, float(np.abs(vr - vp).max())) if ok and len(vp) else worst
            bad += not ok or (len(vp) and np.abs(vr - vp).max() > 1e-4)
        print(f"  {mode} parity: {parity - bad}/{parity} match, max diff {worst:.1e}", flush=True)
    t0 = time.time()
    fens, parts, took = pos.fen.tolist(), [], []
    ckpt = OUT / "chunks" / f"{mode}{tag}_{len(fens)}_{chunk}"  # isolated runs resume from finished chunks
    if isolate:
        ckpt.mkdir(parents=True, exist_ok=True)
        os.environ["MallocNanoZone"] = "0"  # children: skip macOS's nano allocator, where the aborts surfaced
    for lo in range(0, len(fens), chunk):  # chunks: progress lines, and a crash names its chunk
        cf = ckpt / f"{lo}.pkl"
        if isolate and cf.exists():
            parts.append(pickle.loads(cf.read_bytes()))
            continue
        if not isolate:
            parts.append(call(fens[lo:lo + chunk], idx[lo:lo + chunk]))
        else:
            for attempt in range(4):
                tc = time.time()
                limit = max(1800.0, 20 * float(np.median(took))) if took else first_limit
                out = isolated_call(mode, fens[lo:lo + chunk], idx[lo:lo + chunk], evs, threads, limit)
                if out is not None:
                    took.append(time.time() - tc)
                    parts.append(out)
                    cf.write_bytes(pickle.dumps(out))
                    break
                print(f"  {mode}: chunk at {lo:,} failed or exceeded {limit:.0f}s (attempt {attempt + 1}), retrying",
                      flush=True)
            else:
                raise RuntimeError(f"{mode}: chunk at {lo} failed 4 times")
        print(f"  {mode}: {min(lo + chunk, len(fens)):,}/{len(fens):,} ({time.time() - t0:.0f}s)", flush=True)
    n_moves = np.concatenate([np.asarray(p[0], np.int64) for p in parts])
    moves = [m for p in parts for m in p[1]]
    v0 = np.concatenate([np.frombuffer(p[2], np.float32) for p in parts])
    n = np.concatenate([np.frombuffer(p[3], np.uint32) for p in parts]).astype(np.int32)
    vals = np.concatenate([np.frombuffer(p[4], np.float32) for p in parts])
    pids = np.repeat(pos.pos_id.to_numpy().astype(str), n_moves)
    if verify:  # recompute positions one at a time in a fresh process; must be identical
        start = np.r_[0, np.cumsum(n_moves)]
        lstart = np.r_[0, np.cumsum(n)]
        bad = 0
        for j in np.random.default_rng(1).choice(len(fens), verify, replace=False):
            r = isolated_call(mode, [fens[j]], [idx[j]], evs, threads, max(first_limit, 10 * float(np.median(took)) if took else 0))
            a, b = start[j], start[j + 1]
            same = (r is not None and r[1] == moves[a:b]
                    and np.array_equal(np.frombuffer(r[2], np.float32), v0[a:b])
                    and np.array_equal(np.frombuffer(r[4], np.float32), vals[lstart[a]:lstart[b]]))
            bad += not same
        print(f"  {mode} verify: {verify - bad}/{verify} positions identical when rerun alone", flush=True)
        if bad:
            raise RuntimeError(f"{mode}: verification failed for {bad} positions")
    np.savez(OUT / f"B_{mode}_rs{tag}.npz", pos_id=pids, move=np.array(moves), v0=v0, n=n, vals=vals)
    print(f"{mode} (rust): {len(pos):,} positions, {len(vals):,} leaves, {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["d1cand", "d1full", "d2cand"])
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--engine", choices=["python", "rust"], default="python")
    ap.add_argument("--parity", type=int, default=0, help="selection modes: check N positions against Python")
    ap.add_argument("--isolate", action="store_true", help="each chunk in a fresh process with a watchdog")
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--verify", type=int, default=0, help="rerun N positions alone and require equality")
    ap.add_argument("--limit", type=int, default=0, help="only the first N positions (test runs)")
    ap.add_argument("--first-limit", type=float, default=3600.0, help="watchdog seconds for the first chunk")
    ap.add_argument("--ids", default="", help="parquet with pos_id: search these positions of --root instead "
                    "of the M10 subsample (design §3.14)")
    ap.add_argument("--root", default="data/v3/processed", help="positions root for --ids")
    ap.add_argument("--tag", default="", help="output suffix with --ids, e.g. _final -> B_{mode}_rs_final.npz")
    a = ap.parse_args()
    if a.ids:
        want = pd.read_parquet(a.ids, columns=["pos_id"]).pos_id
        pos = pd.read_parquet(Path(a.root) / "positions")
        pos = pos[pos.pos_id.isin(set(want))].reset_index(drop=True)
        assert len(pos) == len(want), f"{len(want) - len(pos)} ids not found under {a.root}"
    else:
        ids = set(pd.read_parquet("data/processed/engine/evals.parquet", columns=["pos_id"]).pos_id)
        pos = pd.read_parquet("data/v3/old/processed/positions")
        pos = pos[pos.pos_id.isin(ids) & pos.split.isin(["train", "val"])].reset_index(drop=True)
    pos = add_descriptors(pos)
    cell = phase_index(pos, "six")
    tag = a.tag if a.ids else ""
    if a.limit:
        pos, cell, tag = pos.iloc[: a.limit].reset_index(drop=True), cell[: a.limit], f"_first{a.limit}"
    tasks = list(zip(pos.pos_id, pos.fen, pos.band.astype(int), cell.astype(int)))
    OUT.mkdir(parents=True, exist_ok=True)
    if a.engine == "rust":
        for mode in a.modes:
            run_rust(mode, pos, cell, a.workers, a.parity, a.isolate, a.chunk, a.verify, a.first_limit, tag)
        print("BSEARCH EXIT 0", flush=True)
        return
    for mode in a.modes:
        t0 = time.time()
        pids, moves, v0s, ns, vals = [], [], [], [], []
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(mode,)) as ex:
            for i, (pid, mv, v0, leaves) in enumerate(ex.map(_one, tasks, chunksize=8), 1):
                pids += [pid] * len(mv)
                moves += mv
                v0s += v0
                for lv in leaves:
                    ns.append(len(lv))
                    vals.extend(lv)
                if i % 1000 == 0:
                    print(f"  {mode}: {i:,}/{len(tasks):,} ({time.time() - t0:.0f}s)", flush=True)
        np.savez(OUT / f"B_{mode}.npz", pos_id=np.array(pids), move=np.array(moves),
                 v0=np.array(v0s, np.float32), n=np.array(ns, np.int32), vals=np.array(vals, np.float32))
        print(f"{mode}: {len(tasks):,} positions, {len(vals):,} leaves, {time.time() - t0:.0f}s", flush=True)
    print("BSEARCH EXIT 0", flush=True)


if __name__ == "__main__":
    main()
