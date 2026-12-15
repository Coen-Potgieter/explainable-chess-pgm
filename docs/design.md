# Design: An Interpretable, Rating-Conditioned Model of Human Move Choice

Status: living document. Decisions that change are recorded in `docs/research-log.md`.

## 1. Motivation

Strong chess engines choose moves by deep search. Humans choose using learned principles
(develop pieces, keep the king safe, trade when ahead) plus selective calculation. Neural
models such as Maia predict human moves well but cannot say *why* a move was chosen.

This project builds a model whose parameters *are* the explanation: a log-linear choice model
over legal moves whose features are named chess principles and cheap tactical signals, with
weights that vary smoothly with player rating. The explanations of interest are contrastive
across skill: "at 1200 you played Nxe5; a 2000-rated player would more likely play O-O,
mainly because they weight king safety more and grabbing material less."

## 2. Research questions

- **RQ1 (predictive adequacy).** How much of human move choice can a small set of
  interpretable principle and tactical features explain? Measured by held-out log-likelihood
  and move-matching accuracy against a baseline ladder, per rating band.
- **RQ2 (skill dependence).** How do the weights on principles change with rating? Which
  differences are credible under a hierarchical Bayesian model with posterior uncertainty?
- **RQ3 (principles vs tactics).** Where (game phase, quiet vs tactical positions, rating)
  do principle features add predictive power beyond tactical features, and vice versa?
- **RQ4 (explanations).** Are the model's move explanations stable, and are its
  rating-contrast explanations supported by the data?

Hypotheses written down before looking at results (to be reported whether or not they hold):

- H1: Tactical features dominate the predictive power in middlegames and endgames. Principle
  features matter most in the opening and in quiet middlegame positions.
- H2: The weight on material-winning features rises with rating, and the penalty for leaving
  pieces hanging rises sharply with rating.
- H3: Low-rated players show stronger "surface" preferences: checks, captures, forward and
  queen moves, and an aversion to retreats.

## 3. Model

### 3.1 Choice model (core)

For a position *s* with legal moves *A(s)*, a player in rating band *b* and game phase *p*:

    U(a) = w_{b,p} · φ(s, a)
    P(a | s, b, p) = exp U(a) / Σ_{a' ∈ A(s)} exp U(a')

- **φ(s, a)** is a vector of features of the move, from the mover's perspective. Most are
  *changes* caused by the move, such as the change in king safety.
- This is a **conditional logit** (McFadden), equivalently a single-variable CRF. It is
  convex in *w*, and its explanations are faithful by construction: each feature's
  contribution w_i · φ_i(s, a) is exactly why the model ranks one move above another.
- Phase is **observed**, computed from material and move number, not latent.

### 3.2 Hierarchy over rating (the PGM part)

Rating bands are ordered, so weights get a **Gaussian random-walk prior across bands**:

    w_1 ~ Normal(0, σ_0)
    w_b ~ Normal(w_{b-1}, τ)        for b = 2..B,  with τ learned per feature

This is a linear-Gaussian state-space model over skill. It partially pools neighbouring
bands, gives posterior intervals on each weight, and lets the data decide how much a
principle's weight changes with rating (small τ means flat).

Inference: NumPyro. MAP or SVI on the full data, and NUTS on a subsample to check posterior
calibration. Rating-contrast explanations come from posterior draws of w_b - w_b'.

### 3.3 Stretch goal: latent styles (M7, specified 2026-12-15 before fitting)

The original idea was latent *plans* with Markov dynamics over a player's consecutive moves.
Our positions are sampled (about 5 per player per game, not consecutive), so an HMM over
moves is not identifiable from this data. What the data can support is a latent class that
is either redrawn at every decision or held fixed for one player through one game.

A latent class z ∈ {1..K} selects the weight vector:

    P(a | s, b, p) = Σ_k π_{b,k} · softmax_a( w_{k,p} · φ(s, a) )

- **Per-decision mixture.** z is redrawn for every move. This is a discrete mixed logit. It
  relaxes IIA and tests whether the M3 posterior-predictive gain (a mixture over weight
  draws beat the plug-in) reflects real heterogeneity.
- **Per-player-game mixture ("style").** One z for all of a player's sampled moves in a game:
  P(a_1..a_T) = Σ_k π_{b,k} Π_t p_k(a_t). Within-game persistence is what makes this a style
  rather than noise.
- Two parametrisations:
  - **Styles-only:** w_{k,p} shared by all bands; rating enters only through the mixing
    weights π_b. This asks whether rating differences can be described as different mixes
    of a few shared styles.
  - **Hybrid:** w_{k,b,p} = w_{b,p} + δ_{k,p}. Band-specific base weights plus shared style
    offsets. This is the strict extension of TPx.
- Fitted by direct maximisation of the marginal likelihood (L-BFGS on JAX gradients, L2 =
  1e-4, several random starts), not EM. Same optimum, simpler code. K is chosen on
  validation.

RQ5 and hypotheses, written before fitting:

- **RQ5.** Is there structure in human move choice beyond rating and phase, and does it
  persist within a game?
- **H4.** A per-decision mixture (K ≥ 2) improves validation NLL over TPx, by a small
  margin (about 0.01–0.03 nats). This is consistent with the M3 posterior-predictive result.
- **H5 (style persistence).** For a per-player-game model, conditioning on the player's
  *other* sampled moves in the same game improves prediction of a held-out move. The
  control conditions on moves from a random other game in the same band, and should give
  no gain. If the real gain is about zero, there is no detectable within-game style.
- **H6.** The styles are interpretable, for example "materialist/tactical" vs "positional",
  and the mixing weights shift with rating.

The main risk is unchanged: the classes may be unidentifiable or meaningless. Mixture
components that are not stable across random starts will not be interpreted.

### 3.4 Lookahead: the choice model as a position evaluator (M9, specified 2026-12-16 before fitting)

Motivation. The demo bot sampled from the 2200 model loses to a 1200 player. The model
has no lookahead: every feature describes the move itself, so the gap between ratings
that comes from calculation cannot be represented. Bolting on a search that scores lines
by material alone would mix two targets. Instead the model is rewritten so that it *is* an
evaluator, and lookahead becomes a parameter of one model fitted to one target.

Features are split into two kinds (`src/ecp/lookahead.py`):

- ψ(s, a), **move habits**: piece moved, capture, check, recapture, (under)promotion,
  castles, forfeits castling, early queen, retreat, advance, centre pawn.
- φ(t), **position features** of any position t, from the root mover's perspective:
  material, the side to move's best SEE capture (`swing`), the other side's threat,
  mate-in-1 for the side to move, checkmate, and own-minus-opponent centre control,
  mobility, king shield, king-zone attacks, pawn structure, passed pawns, development, rook
  files, king centralisation (split by endgame material), and simplification when ahead.

With V_b(t) = v_b · φ(t), per rating band b:

    d0:   Q(s, a) = r_b·ψ(s, a) + V_b(s_a)
    d1:   Q(s, a) = r_b·ψ(s, a) + softmin_τ_b { V_b(s_{a a'}) : all legal replies a' }
    mix:  P(a | s) = π_b P_d0(a | s) + (1 − π_b) P_d1(a | s)     (shared r_b, v_b)
    P(a | s) = softmax_a Q(s, a)

softmin_τ(x) = −τ log mean exp(−x/τ). τ → 0 is an opponent who finds the reply that is
worst for us; τ → ∞ is a random opponent. Replies are full width, so there is no pruning
by a fitted model. d0 is the v1 model in a new parametrisation; `mix` asks how often a
player of each rating behaves as if they looked one reply ahead, with the *same* evaluator.

This is the approach of van Opheusden et al. (2023) for four-in-a-row (feature-based
heuristic value plus fitted search, planning depth rising with expertise), adapted to
chess, a softmax choice rule, and rating bands.

Data: positions sampled from v1 (stratified, 4,000 per band from train, 1,000 per band
from validation; about 960 reply positions each), `scripts/build_lookahead.py`. Weights are
per band only (no phase split) to keep the parameter count low; king centralisation is
split by the material of the evaluated position instead.

Hypotheses, written before fitting:

- **S1 (sanity).** d0 is within 0.02 nats of a v1 per-band conditional logit fitted to the
  same subsample. If it is much worse, the position-feature rewrite has lost information.
- **H7.** d1 improves validation NLL over d0 (90% game-bootstrap interval above 0).
- **H8.** The gain from lookahead grows with rating: the d1 − d0 gain, and the depth-1
  share 1 − π_b in `mix`, increase from the 1000 band to the 2200 band.
- **H9 (exploratory).** With lookahead, static tactical shortcuts (`swing`, `threat`,
  `mate_threat`) lose weight relative to `material`, because the reply is played out
  instead of estimated. Their meaning changes with the side to move, so this is
  descriptive only.

Playing strength by rating × depth (the "how much is one move of lookahead worth" grid)
needs a game-playing harness and is a separate milestone (M10).

### 3.5 Calculation depth and playing strength (M10, specified 2026-12-16 before fitting)

M9 showed that the bot's blunders (moves losing ≥ 3 pawns by Stockfish depth 10) are
mostly invisible to its own features, even one reply ahead. Humans avoid exactly those
blunders more as rating rises (7.9% → 1.7% of moves from 1000 to 2200). Rather than
grow our own search, M10 adds an explicit **calculation module**: a search of depth k
whose verdict on each move enters the logit as features. The weights are fitted per
band from human choices.

    U(a) = w_b · x(s, a) + c_b · loss_k(s, a) + d_b · blunder_k(s, a)

- x: the 34 v1 features. loss_k: pawns lost against the best move by Stockfish at depth k
  (clipped at 15). blunder_k: 1 if loss_k ≥ 3.
- k ∈ {1, 2, 4, 6, 10}. Stockfish depth is nominal (it extends and prunes), so k orders
  search effort rather than counting plies exactly.
- The principles stay interpretable; the module is a named, checkable claim ("this loses
  a piece; the refutation is ..."). Its weight per band says how strongly players of that
  rating act on what a depth-k search would show.
- Data: the Stockfish-scored subsample (1,500 train and 1,000 validation positions per
  band). Weights per band. Blunders are always judged by depth 10.

Hypotheses, written before fitting:

- **H10.** Every k improves validation NLL over v1; the gain grows with k.
- **H11.** The calculation weights rise with rating at every k (as M4 found for depth 10).
  The 2200/1000 ratio is larger at deeper k: the rating gap lies mostly in deeper
  calculation.
- **H12.** With depth-10 calculation, the expected blunder rate of a bot sampling from the
  model is within 1.5 percentage points of the human rate in every band (calibration by
  move quality). Without it (v1), it is not (M9: 12–17% vs 2–11%).
- **H13 (games).** Bots play rated games against Stockfish anchors (UCI_LimitStrength).
  Bots with calculation get stronger with band and with k; v1 bots are about equally
  strong at every band.

## 4. Features (initial set)

All features are computed with python-chess, with no search beyond 1-ply checks. The
features fall into two **groups**, which RQ3 compares.

**Tactical group**

| Feature | Definition |
| --- | --- |
| `see_gain` | Static exchange evaluation of the move, in pawns (0 for quiet moves) |
| `hangs_value` | Value of the most valuable own piece left en prise after the move |
| `threat_value` | Value of the most valuable opponent piece newly en prise after the move |
| `escapes` | The moved piece was en prise before the move and is not afterwards |
| `is_check` | The move gives check |
| `is_mate` | The move delivers checkmate |
| `allows_mate` | The opponent has a mate in 1 after the move |
| `is_recapture` | The move captures on the square of the opponent's last capture |
| `promotes` | The move promotes to a queen |

"En prise" is approximated as "attacked, and either undefended or attacked by a piece of
lower value". This deliberately cheap heuristic is documented as a limitation.

**Principle group**

| Feature | Definition |
| --- | --- |
| `develops` | Moves a knight or bishop off its starting square |
| `castles` | Castling move |
| `forfeits_castling` | King or rook move that loses castling rights without castling |
| `center_control` | Change in own attacks on d4, e4, d5, e5 |
| `center_pawn` | Pawn move to a central square |
| `mobility` | Change in own legal-move count, divided by 10 |
| `opp_mobility` | Change in opponent legal-move count, divided by 10 |
| `king_shield` | Change in own pawn-shield count in front of the king |
| `king_exposure` | Change in opponent attacks on own king zone |
| `king_pressure` | Change in own attacks on opponent king zone |
| `passed_push` | Pushes a passed pawn (scaled by rank) |
| `creates_isolated` / `creates_doubled` | Pawn-structure damage to own pawns |
| `simplify_when_ahead` | Material balance (capped) × change in total non-pawn material |
| `early_queen` | Queen move in the first 10 moves |
| `rook_open_file` | Rook moves to an open or half-open file |
| `king_activity` | Change in king centralisation (meaningful in endgames) |
| `retreat` | Piece moves towards its own back rank |
| `advance` | Rank progress of the moved piece |
| `piece_*` | One-hot for the type of the moved piece (a human "habit" prior) |

Features are standardised on the training set. Correlated features (centre control,
mobility) make individual weights less stable, so RQ4 measures stability explicitly.

## 5. Data

- **Source:** Lichess open database, standard rated games, streamed from the head of one
  recent monthly dump. The full dump (~30 GB compressed) does not fit on local disk, and only
  a sample is needed.
- **Filters:** rapid and classical time controls only (base time ≥ 8 minutes), both players
  in the same rating band, no abandoned games, at least 20 plies.
- **Rating bands:** 200-point bands from 1000 to 2400 (7 bands, as in Maia). The mover's
  rating defines the band.
- **Position sampling:** up to 10 positions per game, uniformly over plies ≥ 1. The
  following positions are excluded from training:
  - positions where the mover has less than 30 s on the clock (time scrambles);
  - positions with only one legal move (forced).
  Opening plies are kept but flagged, because early moves are largely memorised.
- **Splits:** by game, never by position: train 80% / validation 10% / test 10%, fixed seed.
  The test set is used once, for the final numbers in the report.
- **Limitation:** the stream head covers only the first day(s) of the month. Time-of-day and
  player-pool effects are a known bias.

## 6. Evaluation

### 6.1 Move prediction (RQ1 and RQ3)

- **Metrics:** mean negative log-likelihood per position (primary), top-1 and top-3
  accuracy, and calibration (reliability diagram and ECE).
- **Breakdowns:** rating band × phase × "quiet vs tactical" position.
- **Baseline ladder:**
  1. B0, uniform random legal move;
  2. B1, material-greedy (softmax over `see_gain` with a fitted temperature);
  3. B2, engine-softmax (Regan-style): softmax over shallow Stockfish evaluations with a
     per-band temperature;
  4. Ceiling: Maia / Maia-2 published accuracies, quoted with the caveat that they come from
     different data. Running Maia-2 locally on our test set is optional.
- **Ablations (RQ3):** tactical-only vs principle-only vs both. Each feature group's
  contribution is measured as the held-out log-likelihood gain, by phase and band.

### 6.2 Explanations (RQ4)

- **Faithfulness:** holds by construction, but we demonstrate it with a deletion test.
  Removing the top-contributing feature's contribution should change the predicted move in a
  measurable share of positions.
- **Stability:** rank correlation of per-move feature attributions across bootstrap refits.
  How often does the top explanatory feature stay the same?
- **Rating contrasts:** for positions where the predicted move differs between bands, the
  feature difference driving it, with posterior uncertainty. Report how often the contrast
  is credible (90% interval excludes 0).
- **Plausibility (light):** a small qualitative set of worked examples, inspected by hand
  and reported as such. It is not a user study.

## 7. Milestones

| # | Milestone | Done when |
| --- | --- | --- |
| M0 | Design, environment, research log | This document and the log exist |
| M1 | Data pipeline | Filtered games → sampled positions → feature Parquet files, with feature tests |
| M2 | Baselines and flat conditional logit | B0/B1 and per-band MLE model evaluated on validation |
| M3 | Hierarchical Bayesian model | Random-walk model fitted; weight-vs-rating plots with intervals |
| M4 | Principles vs tactics, engine baseline | Ablation tables by phase/band; B2 evaluated |
| M5 | Explanations | Explanation generator, rating contrasts, stability and deletion tests |
| M6 | Report | Short research-style write-up with final test-set numbers |
| M7 | Stretch: latent styles | Mixture logits fitted, style persistence tested (RQ5). Done |
| M8 | Demo | Interactive browser demo running the real feature code. Done |
| M9 | Lookahead | Position-evaluator reformulation; depth-0 vs depth-1 vs mix fitted by rating (§3.4). Done |
| M10 | Calculation and strength | Depth-k calculation features (§3.5); blunder calibration; bots' Elo vs Stockfish anchors. Done |

## 8. Repository layout

    src/ecp/          package: pgn streaming, features, datasets, models, evaluation
    scripts/          entry points for each pipeline stage (thin wrappers)
    tests/            pytest tests for features and models
    configs/          experiment configs (JSON)
    data/             git-ignored: raw, interim, processed
    results/          small result tables and figures (committed)
    docs/             design, research log, reading list, report
