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
- **Follow-up on Maia** (McIlroy-Young et al., KDD 2020, arXiv:2006.01855; checked
  2026-12-23): lc0-style residual CNN, 6 blocks × 64 channels, previous 12 plies as input;
  one net per 100-point bin (1100–1900), 12M training games each. Filtering: only games where
  both players are in the same bin; no bullet; moves with < 30 s left dropped; the first 10
  plies skipped in evaluation. Reported accuracy 46–52%. No phase split or endgame analysis.
  Bots: one forward pass, top policy move (README: `go nodes 1`), plus opening books on Lichess.
  **Decision (user):** Maia is a different product; do our own thing now and treat their ideas
  as later optimisations. Ideas recorded: move history (→ "responds to the last move"
  feature, already a candidate); their filtering (we already use the same 30 s rule; the
  same-bin rule is not used by us). Not borrowed: architecture and data scale.
- **Bot rating with top-move play (deferred).** Maia's bots play their top move, ours sample, so
  "our bot vs Maia" mixes model quality with noise. Add an argmax variant of each bot to the
  Elo suite as an extra player (sampling stays for the demo). Not needed before iterating: the
  v2 fits are saved, so run it once for v2 and v3 together in the v3 evaluation.
- **Opening knowledge**: the user is open to it, as long as openings aren't over-optimised. The
  popularity tables (below) are bounded: counts, fading out naturally once a position is rare.

## Step 2: Discussions (before any v3 code)

Taken in order; later ones depend on earlier ones. Record the outcome under each.

1. **Architecture. Decided (2026-12-23): evaluator** (position features own minus
   opponent, plus move habits, with lookahead as a switchable component). The hierarchical
   prior and phase split must be carried over (M9 was MLE, per band only).
2. **Features. Decided (2026-12-23): build all candidates below, then ablate.** Opening
   popularity is in. `king_exposure` stays until the ablation (no early drops). Tilt moves to
   discussion 7. Candidates, roughly by expected payoff:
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
3. **Blunder definition. Decided (2026-12-23): Lichess's rule**, replacing our ≥ 300 cp at
   depth 10. From the source (checked 2026-12-23):
   - scalachess `core/src/main/scala/eval.scala`: winning chances
     wc(cp) = 2 / (1 + exp(−0.00368208 · cp)) − 1, with cp clamped to ±1000 and mate = ±1000;
     win% = 50 + 50·wc.
   - lila `modules/tree/src/main/Advice.scala`: a drop in wc (mover's view) ≥ 0.3 is a blunder,
     ≥ 0.2 a mistake, ≥ 0.1 an inaccuracy, i.e. 15 / 10 / 5 win-% points (not 30/20/10 as
     first said). Lost or allowed mates use a separate rule (MateAdvice: by the cp before,
     thresholds 700 and 999 cp).
   - On the non-test engine subsample (17.5k positions): 6.6% of played moves are blunders by
     this rule.
   - Plus our own visible/deep split (does the loss show at depth 1–2?) as analysis.
   - Background reference: Anderson, Kleinberg & Mullainathan, "Assessing Human Error Against a
     Benchmark of Perfection", KDD 2016 (doi 10.1145/2939672.2939803). Blunder = a move that
     worsens the game-theoretic value, from 6-piece tablebases; FICS games. They reject
     engine-based labels; their main finding is that position difficulty predicts errors
     better than skill or time. Cite as the "against perfect play" definition we can't use in
     general.
   - The claim that 300 cp was Lichess's old threshold is unverified; don't cite it.
4. **Time. Decided: no time feature; select unhurried positions.** Cut-off: proposed to keep
   ≥ 30 s on the mover's clock (as now, and Maia's threshold). Evidence (non-test engine
   subsample, Lichess rule): blunder rate is flat across clock buckets from 30 s up (about 3–8%
   per bucket, no knee; small n under 2 min). Raising to 60 s or 120 s would drop 7% or 17% of
   endgames for no measured gain. Re-check on the v3 data (bigger sample). The model describes
   unhurried rapid players (76% of games are 10+0); say so. **Agreed: keep 30 s.**
5. **Phase. Agreed: run the comparison.** Compare three schemes on validation, with the same
   hierarchy:
   - (0) no phase;
   - (1) current: endgame if non-pawn material ≤ 13, else opening up to move 10, else
     middlegame;
   - (2) refined, exact, 6 cells:
     - opening;
     - middlegame with queens;
     - middlegame without queens;
     - endgame with a queen;
     - endgame with rooks and no queens;
     - minor-piece / pawn endgame.

   Keep (2) only if it beats (1) on validation by more than the noise. Smooth descriptors and
   fuzzy types (open/closed, dynamic) only if (2) bears fruit. Claude's reservations, not
   opposition: fuzzy labels are mini-classifiers; hard boundaries misfile positions (the
   Berlin problem); the hierarchy's shared phase mean handles sparse cells. Maia having no
   phases isn't evidence against them: a CNN learns phase interactions itself; a linear model
   can only get them from phase cells or interaction terms.

6. **Latent styles:** keep / rename / continuous (1–2-dim "care" dial) / temperature-only
   check. Discuss *after* the new features exist (they may absorb part of it), with results.
7. **Clustered errors** (and tilt): in scope? Needs consecutive moves (whole games are stored).
8. **Data. Agreed (2026-12-23):**
   - Goals: endgame coverage, deep opening tables, sequences, precision for the ablation, no
     player leakage. Not headline lift.
   - One full month (Lichess 2026-11), streamed; uniform reservoir of 30k qualifying games per
     band over the month. Rated rapid, 600+0 and 600+5 only; same-band filter as before
     (already in v2: both players in one 200-point band).
   - Split by player (hash of username, 80/10/10); a game is test if either player is, else val
     if either is, else train; val/test positions are moves by val/test players only.
   - Whole games stored; fitting sample per band: 15k train / 2k val / 2k test games, up to 4
     positions per game, endgame plies drawn with weight 10 (≈ 18% endgames vs 7% in v2).
     Evaluation reweights to the natural phase mix of eligible plies (endgames are 11.4% of
     eligible moves; v2's 7.4% was per game, which under-weights long games).
   - Popularity tables from every qualifying training game of the month (first 16 plies, SAN
     line as key, transpositions not merged), leave-one-out for training positions.
   - Intervals resample whole games.

## Execution order (agreed 2026-12-23)

1. Top-move Elo for the current bots (in progress; `scripts/play_maia.py play-top`, `rate-top`).
2. Collect (`scripts/fetch_parallel.py | zstd -dc | scripts/collect_v3.py`; Lichess throttles a
   single connection to ~135 KB/s, parallel ranges give ~2 MiB/s) and build
   (`scripts/build_v3.py select|tables|features`).
3. Data lift: the v2 model (old features) refit on the new data, scored on the new validation.
4. Phase comparison (none / three / six), `scripts/run_v3.py phase` (also run on the old data).
5. Feature lift: v2 features vs evaluator base vs evaluator + new features (`run_v3.py compare`).
6. Ablation (`run_v3.py ablate`); look at counter-intuitive weights (`doubled`, `king_exposure`).
7. Then discuss latent styles and clustered errors with these results; then the single test
   evaluation (and top-move + sampling Elo for v2 and v3 together).

**Status (2026-12-23 evening): steps 1–6 done**; full numbers in `docs/research-log.md`
(2026-12-23 entry) and `results/v3/`, `results/maia/top.md`.
- Top-move play adds +180 to +420 Elo per bot; v1 top-move bots are still flat across bands (about 1400).
- New data: 532k positions from November 2026, 19% endgames.
- Phase: six cells beat three (−0.008) and none (+0.029 for none vs three) → **use six**.
- Feature lift: v3 −0.106 vs v2 (top-1 36.6% → 40.2%), mostly openings via `pop_band`;
  v3base alone +0.014 (slightly worse than v2).
- Data lift: under 0.01 nats (v2 −0.002, v3 −0.006). The model is limited by what it can
  express, not by data.
- Ablation: cut candidates `bishop_vs_knight`, `bad_bishop`, `creates_fork`, `pop_strong`;
  redefine `king_exposure` (queens-on only) and `bad_bishop` (fraction) if kept.
- Next: discussion of latent styles and clustered errors, then pruning, then freeze and run the single test.

**Status (2026-12-24): features frozen as v3f** (44 features; `docs/feature-decisions.md`). Pruning and
redefinition cost 0.0007 against v3 and give cleaner explanations. Next: whether depth-10 calculation
(+0.17 on top of v3, `results/v3/calc_m10.md`) goes into the main model, and how the demo would run it;
then latent styles and clustered errors on top.

## Step 3: v3 rebuild

See "Execution order" above. Tune on validation; freeze; one test evaluation.

## Step 4: Demo and report (later)

- Demo on the chosen model, calculation bot (settled 2026-12-25: our own evaluator and search,
  variant B, compiled from `rust/ecp_core` to WebAssembly; see below), refutation lines in the coach.
- Report updated once, after v3 and the demo settle.

## Option on file: cloud compute (logged 2026-12-24, not taken)

Only for runs too long for the laptop. The main candidate is B at depth 2 with candidate replies
on all 532k positions: about 2.5 days locally (§3.7 of `docs/design.md`).

- **The local machine:** Apple M1 with 4 performance + 4 efficiency cores and 16 GB. Worker
  processes give about 3× a single process. More parallel jobs only share the same cores.
- **Free trials** (late 2026; check current terms):
  - Google Cloud: $300 over 90 days.
  - Oracle: $300 over 30 days, plus an Always Free Arm machine (reportedly cut to 2 cores
    and 12 GB in June 2026).
  - Azure: $200 over 30 days.
  - AWS: $100–200.
- **Why the trials help little:** trial accounts cap cores (Google's trial reportedly at about 8
  virtual cores, unverified), which is roughly the M1. Always-free machines and Colab/Kaggle have
  2–4 cores.
- **When it would pay:** a paid account (e.g. Google, upgraded from the trial, which normally
  keeps the remaining credits and lifts the core cap) renting a 64-core spot machine for a few
  hours. Probably single-digit dollars per full depth-2 run; check prices first.
- **The alternative:** the C++ search core (§3.7) costs days of work, but speeds up everything
  50–200× permanently, including the demo bot. Cloud only speeds up training runs.
- **Decision:** not now. Revisit if B works and depth 2 on all data is wanted. Signing up is the
  user's call (their account and card).

## Decisions on depth with variant B (agreed 2026-12-25)

After B at depths 1 and 2 (`results/v3/search_B.md`, research log 2026-12-25).

- **B is the calculation model; the mixture form only.** The additive form lost at every depth
  and is dropped.
- **Stockfish's depth cap does not transfer to us.** Stockfish flattens at depth 2 because its
  evaluation is strong; ours is weaker, so depth may keep paying further. Measured, not assumed.
- **Order:**
  1. **Controls, no new search.** (a) Stockfish features as a mixture, the like-for-like
     comparison with B. (b) A B mixture without lookahead: depth 0 mixed with a flattened copy
     of itself (M9's `mixscale`), which measures how much of the mixture gain is shape rather
     than lookahead.
  2. **Depth 2 at full width** on the subsample, to test whether candidate replies stay
     representative at depth 2 (bar set before running: the candidate gap stays under 0.01).
     If they do, candidates stand in for deeper searches, and full width is reserved for
     depths that show gain.
  3. **Joint fit, tied weights:** one set of position weights scores the position after the
     move and every leaf, fitted together with habits, τ, π (no two-stage freeze). Design note
     first.
  4. **Depth ladder with candidates,** on the jointly fitted evaluator: depths 3 and 4 in one
     mixture over all depths, hypotheses written first. Depth 5 needs pruning of our own
     (hard-max) moves first.
  5. **Full data set**, then the demo.
- **Swapped 2026-12-25 (user's proposal, after the controls):** the joint fit now comes before
  the depth ladder. The evaluator decides how much each extra ply pays, so a ladder on the frozen
  evaluator would have to be rerun after the joint fit. The controls also point at the evaluator
  as the bottleneck: at equal depth and form, B beats material-only A by only 0.03, while
  Stockfish's depth-1 mixture beats B's by 0.08 (`results/v3/search_controls.md`).
- **After steps 2 and 3 (agreed 2026-12-25):**
  - **Joint fit dropped.** It beat the tied two-stage fit by only 0.004 (depth 1) and 0.009
    (depths 1 + 2), under the 0.01 bar, and only tied current B. B keeps the two-stage form with
    the frozen full-data evaluator, which is simpler and as good (research log, step 3).
  - **Candidates first, then the ladder.** Candidates (forcing + 6 habitual quiet moves) missed
    full width by 0.026 at depth 2. Before any deeper search, make candidate selection better and
    measure it against depth 2 at full width; step 4 is decided from there.
- **Candidate selection result (2026-12-25, design §3.10):** the opponent's replies can be
  pruned (danger ranking + calibrated reductions, 0.004 off full width), our follow-ups cannot
  (best pruning 0.013). Best selection `d2_rd6c_ff` at 28% of full width's time. Next step to be
  agreed with the user.
- **Depth ladder result (2026-12-25, design §3.11):** with candidates, depth 2 adds +0.028 over
  depth 1 and depth 3 adds +0.009; the mixture over depths 0–3 is best (+0.146 over v3f). Depth 4
  was stopped after a crash: it needs about 7 h locally and would only show the flattening. A full-width
  or cloud run is an optional later check. Next: latent states.
- **Demo:** the bot uses a WebAssembly build of `rust/ecp_core` instead of the Pyodide search,
  with a toggle between full-width and candidate search (each with its own fitted mixture).
  Estimated per move in the browser: depth 1 about 4–15 ms, depth 2 about 40 ms with
  candidates and 0.5 s at full width, depth 3 with candidates about 0.4 s. Built later.
