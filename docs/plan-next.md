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
- **Follow-up on Maia** (from memory of the papers, not yet verified): Maia-1 is a small
  lc0-style residual CNN (~6 blocks), one net per 100-point bin, trained on millions of
  Lichess games, with the last few positions as input. Maia-2 is one model conditioned on both
  players' ratings. No phase split and no extra endgame capacity. The paper may have skipped
  the first plies when scoring, so its ~50% may be opening-free; ours includes openings.
  Borrowable: move history (the "responds to last move" feature) and their data filtering.
  Not the architecture or the data scale: our limit is what the features can express. Their bots
  are compressed too (the 1100 net plays at 1533) because they play the top move; ours sample.
  Lower sampling noise in the demo is a product choice, not a model change.
- **Opening knowledge**: the user is open to it, as long as openings aren't over-optimised. The
  popularity tables (below) are bounded: counts, fading out naturally once a position is rare.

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
     `king_exposure` (drop or replace: low value, misleading text). Note: the user's Bc4-hits-f7
     example is `king_pressure` (our attacks on their king), not `king_exposure` (their attacks
     on our king zone). Hypothesis for exposure looking good in openings: castling moves the
     king zone to g1/h1, where enemy pieces already aim, so castling raises measured exposure.
   - *Backlog in `docs/ideas.md`*: outposts, colour complex, king activity as distance to the
     action, knight vs bishop trades, SEE-aware promotion. Plus a knight-on-the-rim habit.
   - *Not features*: tilt and clock are constant across a position's moves, so they cancel in
     the softmax; they could only enter as conditioning (like rating), not as features.
   - *Pruning*: drop-one (and drop-group for collinear sets) ablation on the v3 evaluator. Drop
     a feature when it's worth < ~0.002 nats and either misleads in explanations or splits
     credit with a collinear partner. Otherwise accept naive-but-harmless features.
     Why: extra features don't steal predictive power (the hierarchical prior shrinks useless
     ones); the costs are collinear features splitting credit (unstable weights: mobility,
     checks, advance had the worst SVI uncertainty) and junk drivers in explanations. Agreed
     stance: admit naive-but-harmless parts rather than over-engineer every feature.
3. **Blunder definition (in discussion):** use Lichess's win-probability rule (as published in
   its source) instead of our 3-pawn rule (Lichess's old centipawn threshold); add a
   visible/deep split as our own analysis. Roughly: drops of 10/20/30 win-% points for
   inaccuracy/mistake/blunder; verify exact thresholds and the cp→win% mapping in Lichess's
   source before citing. Reference for "against perfect play": Anderson, Kleinberg &
   Mullainathan (KDD 2016), tablebase-based, so few-piece positions only.
4. **Time (in discussion):** user prefers selecting unhurried positions over modelling time
   (Claude agrees). Candidate: cut-off relative to the base time (e.g. ≥ 10% of the starting
   clock) instead of a fixed 30 s. Caveats: the model then describes unhurried *rapid* players,
   not classical (say so in the report); the cut falls hardest on endgames (a 2-min cut drops
   17% of them), another reason to oversample endgames.
5. **Phase (in discussion):** user wants a richer typology (heavy-piece endgame, queenless
   middlegame, open/closed, ...). Options: discrete position types vs weights varying
   smoothly with crisp descriptors (queens on/off, non-pawn material, open files, piece
   types left); compare both on validation. Claude's reservations (not opposition): fuzzy
   labels like "dynamic" or "principled" are mini-classifiers with their own naivety; hard
   boundaries misfile positions (the Berlin problem); sparse cells are less of an issue thanks
   to the shared phase mean in the hierarchy.

**Open questions to the user (2026-12-23):** happy with Lichess's win-% blunder rule? With a
relative clock cut-off? With running the phase comparison (discrete types vs smooth
descriptors)? Then on to latent styles, clustered errors, data.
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
