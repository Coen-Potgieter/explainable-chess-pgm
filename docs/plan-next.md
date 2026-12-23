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

1. **Architecture. Decided (2026-12-23): evaluator** (position features own minus
   opponent, plus move habits, with lookahead as a switchable component). The hierarchical
   prior and phase split must be carried over (M9 was MLE, per band only).
2. **Features (in discussion).** Candidates, roughly by expected payoff:
   - *Opening knowledge*: popularity of the move in this position among the mover's band, and
     among strong players ("mainline"), counted on training games only. Targets the biggest
     Maia gap (openings 31% vs 51%) and gives "2200s follow the mainline, 1200s don't".
   - *Simple tactics*: move creates a fork (attacks two pieces worth more or undefended);
     move pins a piece.
   - *Responds to the last move*: attacks or captures the piece the opponent just moved
     (Maia sees the move history; we don't).
   - *User's list*: rook on the 7th; opponent's doubled/isolated pawns (free in evaluator
     wording). Mate features stay learned (mate-in-1 played 69% at 1000–1199, ~85–90%
     at 2000+). Centre-control cap: dropped by the user.
   - *Fixes*: underpromotion; investigate `doubled` (positive weight in the evaluator);
     `king_exposure` (drop or replace: low value, misleading text).
   - *Backlog in `docs/ideas.md`*: outposts, colour complex, king activity as distance to the
     action, knight vs bishop trades, SEE-aware promotion. Plus a knight-on-the-rim habit.
   - *Not features*: tilt and clock are constant across a position's moves, so they cancel in
     the softmax; they could only enter as conditioning (like rating), not as features.
   - *Pruning*: drop-one (and drop-group for collinear sets) ablation on the v3 evaluator. Drop
     a feature when it's worth < ~0.002 nats and either misleads in explanations or splits
     credit with a collinear partner. Otherwise accept naive-but-harmless features.
3. **Blunder definition (in discussion):** use Lichess's win-probability rule (as published in
   its source) instead of our 3-pawn rule (Lichess's old centipawn threshold); add a
   visible/deep split as our own analysis.
4. **Time (in discussion):** user prefers selecting unhurried positions over modelling time.
   Candidate: cut-off relative to the base time instead of a fixed 30 s.
5. **Phase (in discussion):** user wants a richer typology (heavy-piece endgame, queenless
   middlegame, open/closed, ...). Options: discrete position types vs weights varying
   smoothly with crisp descriptors (queens on/off, non-pawn material, open files, piece
   types left); compare both on validation.
6. **Latent styles:** keep / rename / continuous (1–2-dim "care" dial) / temperature-only
   check. User has more thoughts. After features, which may absorb part of it.
7. **Clustered errors:** in scope? Needs consecutive moves.
8. **Data:** consecutive moves per game, endgame oversampling, longer window, player split.
   Mostly follows from 2, 6 and 7.

## Step 3: v3 rebuild

One data rebuild + refit with everything agreed in step 2. Tune on validation; freeze; one
test evaluation.

## Step 4: Demo and report (later)

- Demo on the chosen model, calculation bot (open question: ship GPL WebAssembly Stockfish,
  or our own evaluator + small search?), refutation lines in the coach.
- Report updated once, after v3 and the demo settle.
