"""Maia-2 on the final test split: the stronger neural reference, scored like Maia-1.

Maia-2 (Tang et al., 2024) is one network conditioned on both players' ratings. We use the
rapid model (our games are rapid), its raw policy masked to the legal moves (no search), and
score it exactly as the final evaluation scores Maia-1 and our models: NLL of the played move,
top-1 and top-3, weighted by `w`, on the test role of data/v3/final/ids.parquet.

Two rating inputs:
  exact: the mover's and the opponent's real ratings (Maia-2's best case);
  band:  the band centre for both players (the only rating information our model gets).
Maia-2 buckets ratings by 100 from 1100 to 2000, with one bucket for 2000 and above.

No model choice depends on these numbers; this is a comparison, not tuning.

Usage (two environments: torch is kept out of requirements.txt):
    .venv-maia2/bin/python scripts/run_maia2.py predict      # needs `pip install maia2==0.11.0 pyarrow`
    .venv/bin/python scripts/run_maia2.py summarise          # -> results/maia/maia2_test.md
The rapid weights (rapid_model.pt, checksum-verified by the package) go in data/maia/maia2/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecp.pgn_stream import BAND_EDGES, N_BANDS  # noqa: E402

IDS = ROOT / "data/v3/final/ids.parquet"
POS = ROOT / "data/v3/processed/positions"
PREDS = ROOT / "data/maia/preds2_v3.parquet"
WEIGHTS = ROOT / "data/maia/maia2"
METRICS = ROOT / "data/v3/final/metrics_full_test.parquet"
OUT = ROOT / "results/maia"
FINAL = "fixed: official v3f + B"
BATCH = 512


def test_positions() -> pd.DataFrame:
    ids = pd.read_parquet(IDS)
    want = set(ids.pos_id[ids.role == "test"])
    pos = pd.read_parquet(POS, columns=["pos_id", "game_id", "band", "phase", "w", "mover_elo", "opp_elo", "fen", "played"])
    pos = pos[pos.pos_id.isin(want)].reset_index(drop=True)
    assert len(pos) == len(want)
    return pos


def predict(args) -> None:
    import chess
    import torch
    from maia2 import inference, model
    from maia2.utils import mirror_move

    pos = test_positions()
    if args.limit:
        pos = pos.head(args.limit)
    net = model.from_pretrained(type="rapid", device="cpu", save_root=str(WEIGHTS))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = net.to(dev).eval()
    all_moves, elo_dict, rev = inference.prepare()
    centre = {b: BAND_EDGES[b] + 100 for b in range(N_BANDS)}
    rows = []
    for mode in ("exact", "band"):
        se = pos.mover_elo.to_numpy() if mode == "exact" else pos.band.map(centre).to_numpy()
        oe = pos.opp_elo.to_numpy() if mode == "exact" else se
        t0 = time.time()
        for s in range(0, len(pos), BATCH):
            sl = slice(s, s + BATCH)
            boards, es, eo, legal = [], [], [], []
            for fen, a, b in zip(pos.fen.to_numpy()[sl], se[sl], oe[sl]):
                bi, x, y, lm = inference.preprocessing(fen, int(a), int(b), elo_dict, all_moves)
                boards.append(bi)
                es.append(x)
                eo.append(y)
                legal.append(lm)
            with torch.no_grad():
                logits, _, _ = net(torch.stack(boards).to(dev), torch.tensor(es).to(dev), torch.tensor(eo).to(dev))
            lm = torch.stack(legal).to(dev).bool()
            logp = logits.float().masked_fill(~lm, float("-inf")).log_softmax(-1).cpu().numpy()
            lm = lm.cpu().numpy()
            for i, (pid, fen, played) in enumerate(zip(pos.pos_id.to_numpy()[sl], pos.fen.to_numpy()[sl], pos.played.to_numpy()[sl])):
                black = fen.split(" ")[1] == "b"
                idx = np.flatnonzero(lm[i])
                ucis = [mirror_move(rev[j]) if black else rev[j] for j in idx]
                lp = logp[i, idx]
                board = chess.Board(fen)
                assert len(ucis) == board.legal_moves.count(), (pid, fen)
                k = ucis.index(played)
                rows.append({"mode": mode, "pos_id": pid, "logp": float(lp[k]), "rank": int((lp > lp[k]).sum())})
            if (s // BATCH) % 20 == 0:
                print(f"{mode}: {min(s + BATCH, len(pos))}/{len(pos)} {time.time() - t0:.0f}s", flush=True)
    PREDS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(PREDS, index=False)
    print(f"wrote {PREDS}", flush=True)


def summarise(args) -> None:
    from ecp.v3data import cluster_boot, weighted_mean

    pos = test_positions()[["pos_id", "game_id", "band", "phase", "w"]]
    pr = pd.read_parquet(PREDS)
    met = pd.read_parquet(METRICS).set_index("pos_id").reindex(pos.pos_id)
    w, g, band = pos.w.to_numpy(), pos.game_id.to_numpy(), pos.band.to_numpy()
    ref = {"final model (principles + lookahead)": met[f"{FINAL} | nll"].to_numpy(),
           "Maia-1 (matched net)": met["Maia-1 (matched net) | nll"].to_numpy()}
    rows, by_band = [], []
    for mode, label in (("exact", "Maia-2 rapid, real ratings"), ("band", "Maia-2 rapid, band-centre ratings")):
        m = pr[pr["mode"] == mode].set_index("pos_id").reindex(pos.pos_id)
        assert m.logp.notna().all(), f"{mode}: missing positions"
        nll = -m.logp.to_numpy()
        row = {"model": label, "nll": weighted_mean(nll, w), "top1": weighted_mean((m["rank"] == 0).to_numpy(float), w),
               "top3": weighted_mean((m["rank"] < 3).to_numpy(float), w), "nll (unweighted)": float(nll.mean())}
        for name, r in ref.items():
            d = r - nll
            lo, hi = cluster_boot(d, g, w)
            row[f"gain vs {name.split(' (')[0]}"] = f"{weighted_mean(d, w):.4f} [{lo:.4f}, {hi:.4f}]"
        rows.append(row)
        by_band.append({"model": label, **{f"{BAND_EDGES[b]}": weighted_mean(nll[band == b], w[band == b]) for b in range(N_BANDS)}})
    for name, r in ref.items():
        by_band.append({"model": name, **{f"{BAND_EDGES[b]}": weighted_mean(r[band == b], w[band == b]) for b in range(N_BANDS)}})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "maia2_test.csv", index=False)
    md = ["# Maia-2 on the final test split\n",
          f"{len(pos):,} test positions of data/v3/final/ids.parquet (the same as results/v3/final_full_test.md). Maia-2 rapid "
          "(Tang et al. 2024, package maia2 0.11.0), raw policy masked to legal moves, no search, no game history (Maia-2 "
          "sees only the board). Real ratings: mover's and opponent's game ratings. Band-centre: the band centre for both, "
          "the information our model gets. NLL / top-k weighted by `w`; gain = NLL improvement over the named model, 90% "
          "intervals resampling games. For reference (final_full_test.md): final model 1.9487 / 0.4271 / 0.7059; "
          "Maia-1 1.4875 / 0.5185 / 0.8009.\n",
          df.round(4).to_markdown(index=False), "", "## NLL by band (weighted)\n",
          pd.DataFrame(by_band).round(4).to_markdown(index=False), ""]
    (OUT / "maia2_test.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["predict", "summarise"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"predict": predict, "summarise": summarise}[args.cmd](args)


if __name__ == "__main__":
    main()
