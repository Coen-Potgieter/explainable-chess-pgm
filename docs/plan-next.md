# Next-iteration plan (temporary)

Working doc for deciding the next iteration. Delete once the plan is agreed and the
decisions are recorded in `docs/design.md` / `docs/research-log.md`.

Order: measure → discuss → one v3 rebuild → demo → report.

## Step 1: Measure (done)

- [x] **Lookahead gain by phase.** Already in `results/m9/strata.csv` (see
  `docs/theory/ECP-Evaluator.md`, "By Phase"): depth 1 helps 1600+ in middlegames
  (+0.073), possibly everyone in endgames (wide intervals), not openings.
- [x] **Evaluator vs move model at depth 0.** Not worth measuring: at depth 0 the evaluator is
  the move model with reworded features (position features minus a constant cancel in
  the softmax; S1 cost 0.010 nats). The real question is feature wording + whether we want
  lookahead. This goes into discussion 1.
- [x] **Maia on our test split** (`results/maia/summary.md`). Maia-1: NLL 1.509, top-1 51.7%,
  top-3 79.7%. Ours: HIER_v2 2.186 / 36.0% / 63.9%; M7 mixture 2.065 / 38.8% / 65.8%. The gap is
  largest in openings (51.4% vs 31.3%), then middlegame (51.3% vs 38.1%) and endgame
  (55.8% vs 42.6%).
- [x] **Bots vs Maia for Elo anchors** (`results/maia/elo.md`). On the Lichess rapid scale:
  Stockfish 1320/1600/2000 → 1465/1747/1995. v1 bots 1060–1210 at every band; calc_10
  1267 (1000 band), 1585 (1600), 1693 (2200), so still compressed.

## Step 2: Discussions (before any v3 code)

Taken in order; later ones depend on earlier ones. Record the outcome under each.

1. **Architecture:** move-model wording or evaluator wording (own minus opponent), and do we
   want lookahead in the main model? Inputs: by-phase table above, Maia gap.
2. **Features:** add rook on the 7th, opponent pawn structure (free in evaluator wording),
   tilt ("just blundered", "down material"); rework `doubled` (positive weight);
   underpromotion fix; keep mate features learned? (data: mate-in-1 played 69% at
   1000–1199, ~85–90% at 2000+).
3. **Blunder definition:** visible (loss shows at depth 1–2) vs deep; win probability vs pawns.
4. **Time and phase:** clock as a conditioning variable vs a higher cut-off (60 s drops 1.3%
   of positions but 7% of endgames); queens on/off as a phase axis.
5. **Latent styles:** keep / rename / continuous (1–2-dim "care" dial) / temperature-only
   check. User has more thoughts. After features, which may absorb part of it.
6. **Clustered errors:** in scope? Needs consecutive moves.
7. **Data:** consecutive moves per game, endgame oversampling, longer window, player split.
   Mostly follows from 2, 5 and 6.

## Step 3: v3 rebuild

One data rebuild + refit with everything agreed in step 2. Tune on validation; freeze; one
test evaluation.

## Step 4: Demo and report (later)

- Demo on the chosen model, calculation bot (open question: ship GPL WebAssembly Stockfish,
  or our own evaluator + small search?), refutation lines in the coach.
- Report updated once, after v3 and the demo settle.
