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

### 3.6 Our own search: variant A, material-only (v3, specified 2026-12-24 before fitting)

M10's calculation features came from Stockfish: depth 1 already gave +0.155 of depth 10's
+0.195. Stockfish has two drawbacks for this project. Its centipawn verdict includes a
neural-network positional judgement, which is a black box. And shipping it in the demo
raises a GPL question. Our own earlier search (M9, depth 1, principle-scored leaves, no
quiescence) gained only 0.02–0.07. Variant A asks how much of Stockfish's gain is
*transparent forced material*.

**Search** (`src/ecp/search.py`). It is pure python-chess, with a swappable leaf evaluation;
variant B, principle-scored leaves, will reuse the same search.

- **Depth k:** the root move, then k − 1 further full-width plies (negamax with alpha-beta),
  then quiescence. So depth 1 is the move plus quiescence.
- **Quiescence:** stand pat on the leaf value, then try captures and promotions, ordered most
  valuable victim first. When the side to move is in check, it searches all evasions with no
  stand pat. Checks are not otherwise extended.
- **Leaf, variant A:** material, own minus opponent, with P 1, N 3, B 3, R 5, Q 9.
- **Terminal positions:** checkmate scores as losing 100 pawns; stalemate and insufficient
  material score as 0.
- **Each root move** gets an exact value (full window, like Stockfish's MultiPV).

**Features (as M10):** `loss_k(a)` is the best root value minus the value of a, in pawns,
clipped at 15. `blunder_k(a)` is 1 if `loss_k(a) ≥ 3`. Depths k ∈ {1, 2, 3}.

**Comparison (C):** M10's Stockfish features at k ∈ {1, 2, 4, 6, 10}, on the same positions,
on top of the same base features.
- Data and recipe: the M10 subsample (10,500 train / 7,000 validation positions,
  old data), per-band MLE, L2 1e-4, as in `scripts/compare_calc_v3.py`.
- Base features: v3f.
- Script: `scripts/compare_search.py`.

Hypotheses, written before fitting:

- **H14.** A at depth 1 recovers at least half of Stockfish depth 1's gain over v3f. The
  missing part is Stockfish's positional judgement and its better quiescence.
- **H15.** A's gain grows from depth 1 to 2, and little from 2 to 3, as Stockfish's did.
- **H16.** As in M10, A's per-band aversion to material lost rises with rating.

Result (2026-12-24, `results/v3/search_A.md`): H14 rejected (A recovers 14% of Stockfish
depth 1's gain, 28% by depth 3); H15 and H16 hold. See the research log.

### 3.7 Our own search: variant B, principles looked ahead (v3, specified 2026-12-24 before fitting)

Variant B evaluates the leaves of the search with the player's own principles. This is the
"board evaluation x moves down" that the switch to the evaluator (§3.4) was for. It extends M9
in three ways: quiescence, depth 2, and depth as a latent variable per band.

**Evaluator.** V_b,c(t) = v_b,c · φ̃(t). v_b,c are the frozen depth-0 v3f position weights
(`s_` features, band b, phase cell c of the root). φ̃ is φ *without* `swing`, `threat` and
`mate_threat`.

- **Two-stage fit.** v is estimated once at depth 0, then frozen. The search parameters are
  fitted afterwards. Assumption, agreed with the user: a player evaluates a position two
  moves ahead the same way they evaluate the one in front of them.
- **Why drop the three features from leaves.** At depth 0 their weights partly stand in for
  the missing lookahead (M9's H9). At leaves they would count the next move twice. Quiescence
  plays the captures out instead.
- **Joint fit not used, because:**
  - the likelihood is not concave in v, so the fit can settle in the wrong place;
  - v, τ and π partly substitute for each other;
  - it needs the reply positions in memory (M9: 29M for 28k positions; ×30 per extra ply).

  The cost of two-stage is measured instead (check 1 below).

**Leaves.** After the searched plies, captures and promotions are resolved by the
material-only quiescence of §3.6, and φ̃ is evaluated at the quiet position at the end of the
best material line. This keeps the search independent of band weights, so it runs once and
each band's V is one dot product per leaf.

**Values of a move a** (s_a = position after a; s_aa′ = after a and reply a′):

    Q_0(a) = r_b,c · ψ(a) + V_b,c(s_a)
    Q_1(a) = r_b,c · ψ(a) + softmin_τ_b { V_b,c(leaf(s_aa′)) : replies a′ }
    Q_2(a) = r_b,c · ψ(a) + softmin_τ_b { max_a″ V_b,c(leaf(s_aa′a″)) : replies a′ }
    softmin_τ(x) = −τ log mean exp(−x / τ)

- **τ_b, respect for the opponent:** how strongly a player of band b expects the opponent
  to find the reply that is worst for them. τ → 0 is minimax; τ → ∞ is a random opponent.
  It is fitted per band. This is a quantal-response (noisy-optimal) opponent model,
  following van Opheusden et al. (2023).
- **Own follow-up:** the player's own second move (a″) is the best by V. This keeps depth 2's
  inner maximum independent of τ, so it can be precomputed per band. Storage is then the same
  as at depth 1: one value per (a, a′) per band.
- **Which moves are searched:**
  - **Root:** every legal move of the player, which is inherent to the softmax over legal
    moves.
  - **Below the root:** either *full width* (every reply, and every own follow-up) or
    *candidate replies*. Softmin needs a value for each reply searched, so there is no
    alpha-beta pruning above quiescence.

**Candidate replies.** People consider a few replies, not all ~31.
- The candidates at each level below the root are:
  - all *forcing* moves: checks, captures and promotions;
  - plus the *k* most plausible quiet moves, by the frozen depth-0 model of the band to move
    (the opponent's band for replies, the player's own for the follow-up). k = 6.
- **Why this is allowed now:** M9 avoided pruning by a fitted model because that model was
  fitted at the same time. Here the depth-0 model is frozen (two-stage), so selecting with it
  is not circular.
- **What it can miss:** a quiet killer reply outside the top k, which humans miss too.
- **How the softmin treats it:** the softmin averages over the candidates searched (n =
  number of candidates).
- **Later, not now:** k could become a per-band parameter ("how many replies does a 1200
  consider?"). It stays fixed at first.

**Depth as a latent variable per move:**

    P(a | s, b) = Σ_k π_b,k softmax_a Q_k(a),   k ∈ {0, 1, 2},   Σ_k π_b,k = 1

- **π_b,k, how often a player of band b calculates k plies:** a hidden choice on each move
  ("did they calculate this time?"), not a blend of horizons.
- **Shared weights:** ψ weights r and the evaluator V are shared by all components, so only
  probability mass is traded between depths, not feature weights.
- **Priors:** logit π_b and log τ_b each follow a random walk over bands, like the feature
  weights.
- **Fitting:** r_b,c starts from depth 0 and is refitted with τ and π by SVI, while v stays
  frozen.

**Implementation on the M10 subsample** (`src/ecp/search_b.py`, `scripts/b_search.py`,
`scripts/fit_b.py`; added 2026-12-24 before fitting):

- **Evaluator:** the new-data v3f HIER fit (`data/v3/fits/r2f_v3f_six.npz`, posterior mean),
  applied to the old-data subsample. Players are split by the same username hash, so validation
  players are never in its training data.
- **Recipe:** the same per-band recipe as A and C, so B is comparable to them. The base is the
  v3f per-band fit, and B adds Δ_k(a) = softmin_τ_b(leaves_k(a)) − V(s_a) per depth k.
  - A per-band scale β_b multiplies Δ, because the frozen evaluator comes from a different fit.
  - Additive: U = w·x + Σ_k β_b,k Δ_k. Mixture: P = π_b,0 softmax(w·x) + Σ_k π_b,k
    softmax(w·x + β_b Δ_k).
  - w, τ_b, β_b and π_b are fitted jointly with L-BFGS. The hierarchical prior comes in at
    full scale.
- **Candidate ranking:** quiet candidates are ranked by the habit part r·ψ alone (27 µs per
  move), not the full depth-0 utility, which would evaluate every reply's position, the very cost
  candidates avoid.
- **Leaves:** φ̃ is computed with `state_features(..., tactical=False)`, about 0.4 ms instead
  of 1.1 ms.
- **Leaf resolution** (`search.resolve_pv`): a lean version of A's quiescence. It searches at
  most 6 plies, considers check evasions only in the first 2 of them, generates only captures
  and promotions, and doesn't detect stalemate.
  - Why: A's quiescence averaged about 700 nodes per leaf on real positions, because
    capture → check → evasions chains exploded. Depth 1 full width then took 15 s per position.
  - The lean version makes the whole search about 10× faster (1.5 s per position).
  - A's own runs keep the original quiescence.

**Order after B at depths 1–2** (decided 2026-12-25, `docs/plan-next.md`): controls, depth 2 at
full width, the joint fit with tied weights (one set of position weights at the root and at every
leaf), then the depth ladder on the jointly fitted evaluator.

**Checks:**

1. **Two-stage vs joint, at depth 1** on M9's data (reply features already built). M9's joint
   `mix` gained +0.073. The difference is the cost of two-stage.
2. **Additive vs mixture.** Additive: Q(a) = r·ψ + Σ_k λ_b,k V_k(a), every move judged by a
   blend of horizons, as more features in one logit. Mixture: as above. It is run first on
   variant A's loss features at depths 1–3 together, which is free, then on B. The additive λs
   are expected to be unstable because the V_k are highly correlated; the mixture is preferred
   for the depth story if they are.
3. **B vs A vs C** (Stockfish) on the M10 subsample, recipe as §3.6.
4. **Full width vs candidates, at depth 1** on the subsample (full width is affordable there).
   If NLL and τ_b agree closely, depth 2 and beyond use candidates only.

Hypotheses, written before fitting:

- **H17.** B at depth 1 beats A at depth 1: principles add value beyond forced material.
- **H18.** τ_b falls with rating: stronger players expect stronger replies.
- **H19.** The depth profile shifts with rating: π_b,0 falls and π_b,2 rises from 1000 to 2200.
- **H20.** Two-stage loses less than 0.02 nats against the joint fit at depth 1.
- **H21.** Candidate replies (k = 6) change depth-1 validation NLL by less than 0.005 nats
  against full width.

**Compute.**
- Per position: one φ̃ evaluation ≈ 1.1 ms in Python, and about 31 legal moves.
- Parallel speed: worker processes on this Apple M1 (4 performance + 4 efficiency cores) give
  about a 3× speed-up over one process. That is measured on variant A: 7 workers took 345 s
  and 919 s at depths 1 and 2, against an estimated 910 s and 2,850 s for one process.

| Run | Leaves per position | Python (≈ 3× parallel) | Storage |
| --- | --- | --- | --- |
| Depth 1 full width, M10 subsample (17.5k) | ~1,000 | ~2 h | ~0.5 GB (one value per band per leaf) |
| Depth 1 candidates, subsample | ~190 | ~25 min | ~0.1 GB |
| Depth 2 candidates, subsample | ~1,100 | ~2 h | as depth 1 (inner max precomputed) |
| Depth 2 full width, subsample | ~30,000 | ~2 days | as depth 1 |
| Depth 2 candidates, all 532k | ~1,100 | ~2.5 days | ~3 GB |
| Depth 2 full width, all 532k | ~30,000 | ~2 months | ~15 GB |

- **Demo bot at depth 2 with candidates:** about 1 s per move in Python, more in the browser.
- **Candidates make depth 2 feasible in Python** for the experiments and the demo.
- **A compiled core** (C++ with an MIT-licensed move generator, Python bindings, a WebAssembly
  build for the demo; about 2–4 days, mostly proving the features match the Python ones) is
  only needed for depth 3+, the full data at depth 2 in hours, or a snappier bot. It is
  decided after B at depth 1 (see `docs/plan-next.md`). Decided 2026-12-24: see §3.8.

Result (2026-12-25, `results/v3/search_B.md`, `m9_twostage.md`, `search_controls.md`): H17 holds,
but by less than the additive A suggested. Fitted in the same mixture form, B beats A by 0.032 at
depth 1 and 0.027 at depth 2. B's d1 + d2 mixture (+0.113 over v3f) reaches 52% of Stockfish's
depth-10 mixture (+0.218). A shape-only mixture without lookahead gains +0.022, so B's lookahead
is worth about 0.075–0.087; H19 holds (π_0 falls 0.58 → 0.25, π_2 rises 0.32 → 0.54 from 1000 to 2200); H18 not
supported; H20 holds narrowly for the mixture (0.019); H21 mixed (0.009 for the mixture).
See the research log.

### 3.8 The compiled search core (Rust, `rust/ecp_core`, decided 2026-12-24)

**Why.** B at depth 1 recovers 70% of Stockfish depth 1's gain (`results/v3/search_B_d1.md`),
so B is the road ahead. In Python, B on the full data costs about a day at depth 1 and
about a week at depth 2, and a joint fit (if the two-stage fit proves too lossy) would need the
search re-run every time the evaluator moves. A compiled core makes these runs take minutes.

**Rust rather than C++.**
- The toolchain was already installed.
- `maturin` builds the module straight into the virtual environment.
- It is memory-safe, so a port bug shows up as a test failure rather than silent corruption.

**What is ported (only the hot path).**
- Board, FEN parsing, `push` and legal move generation: a line-by-line port of python-chess 2.0
  (`board.rs`). No chess library is used, because the order of the moves matters (below).
- φ̃ (the 20 v3f position features without swing, threat and mate_threat) and ψ (the 16 move
  habits) (`features.rs`), and `resolve_pv`, `searched_moves`, `leaf_value` and `b_values`
  (`search.rs`).
- Everything else stays in Python: data, the evaluator fit, the B fit in jax, and the demo.
  The demo keeps the Python search for now, because it runs in Pyodide. Decided 2026-12-25:
  the demo bot will use a WebAssembly build of this crate (see `docs/plan-next.md`).

**Exactness: the port must reproduce Python move for move.** The search breaks ties by taking
the first move generated, so the same values in a different move order evaluate a different line.
- **Move order:** python-chess's generation order is reproduced: pieces from the highest
  square down, then castling, pawn captures, single pushes, double pushes and en passant;
  evasions when in check.
- **Candidate ties:** quiet candidates are ranked with `np.argsort(util)[::-1][:k]`. numpy's
  default sort is not stable, so numpy's introsort is ported (`np_argsort`). It matches numpy
  on 23,700 random tie-heavy arrays.
- **Floating point:** feature sums follow Python's order. V and the habit utility are plain
  sums, where numpy's `dot` may round differently in the last bit. That matters only if two
  different candidate moves tie to the last bit.

**Validation (all on the M10 subsample's positions, the Python output as the reference).**
1. **Pieces:** `scripts/check_rust_parity.py` checks 3,000 positions: real ones, positions after
   random play (to get more checks, en passant, castling and promotions) and 17 hand-made edge
   cases. It compares legal moves and captures (in order), null-move mobility, game-over status,
   φ̃, ψ for every move, `resolve_pv` value and line, and candidate sets. It also compares
   `b_values` for depth 1 full width, depth 1 candidates and depth 2 candidates.
2. **Whole runs:** `scripts/compare_rust_npz.py` compares the full Rust search output with
   tonight's Python output, row by row (v0 and the leaf values of every root move).
3. **End to end:** `fit_b.py --suffix _rs` refits B on the Rust output. Its validation NLL must
   equal the Python-output fit.
4. **Tests:** `tests/test_search_rs.py` (fixed positions, skipped if the module isn't built).

**Build:** `cd rust/ecp_core && maturin develop --release`. Use: `scripts/b_search.py --engine rust`.

### 3.9 Joint fit of B with tied weights (v3, specified 2026-12-25 before fitting)

**Outcome (2026-12-25): dropped.** H22 failed (+0.004 and +0.009 over tied two-stage) and the joint
fit only tied current B; B stays two-stage (research log, step 3; `docs/plan-next.md`).

**Why.** B is two-stage: the leaf evaluator v is frozen from the depth-0 fit, and only the root
weights w, τ, β and π are fitted. The root and the leaves can then disagree (w may value king
safety more than v does), and v never learns from the lookahead. The controls (§3.7 result) show
evaluation is the main gap to Stockfish.

**Model.** One set of weights per band b, used at the root and at every leaf:
- r_b on the 21 move features ψ (habits), p_b on the 3 tactics proxies (swing, threat,
  mate_threat), v_b on the 20 position features φ̃. Standardised with the subsample's training
  means and stds, at the root and at the leaves alike.
- V_b(t) = v_b · z(φ̃(t)). Mixture component k (depth k, k = 0 is no lookahead):

      u_k(a) = r_b·ψ(a) + p_b·proxies(a) + V_b,k(a)
      V_b,0(a) = V_b(position after a)
      V_b,k(a) = softmin_τ_b over the opponent's replies of the depth-k leaf values (as §3.7)
      P(a) = Σ_k π_b,k softmax(u_k)(a)

  So u_0 is the v3f utility, and u_k is the same utility with the position value taken k plies on.
  β is fixed at 1: the lookahead value is already in the units of the root utility. The proxies
  stay at the root only; the leaves are resolved instead.
- Per band, not per band × phase cell, like the root weights in §3.7. The frozen evaluator had
  6 phase cells and was fitted on all the data, so it has more data and more structure than
  the joint fit gets on the 10.5k-position subsample.

**Fitting.**
- The search stores each leaf's φ̃ (20 numbers) instead of its value, so leaf values are linear
  in v_b and the gradient is exact. Resolved lines depend only on material, so depth-1 leaves
  do not depend on v.
- Depth 2: which of our follow-ups is best depends on v. Alternate: fix the chosen follow-up per
  reply, fit, rerun the search in Rust with the new v, refit from there. Stop (on training data
  only) when the training NLL changes by less than 1e-4, or after 5 rounds.
- Candidate replies stay as chosen by the frozen habits (§3.7), so the searched tree is fixed.
- Start from the v3f per-band fit (r, p, v) and τ = 1.
- Rust: a leaf-features variant of `b_values` (the Python reference gets the same, and parity is
  checked as in §3.8).

**Models compared** (validation NLL, M10 subsample, same mixtures as §3.7):
1. Current B: two-stage, frozen full-data evaluator (as reported).
2. Two-stage, tied start: v = the φ̃ part of the subsample's v3f per-band fit, frozen; r, p, τ, π
   fitted, β = 1. Isolates joint vs two-stage from the evaluator's data and cells.
3. Joint, tied: everything fitted together.
4. Check: joint with a free β_b.

Done for the depth-1 full-width mixture and the depth-1 + depth-2 mixture (candidates, or full
width if step 2 shows candidates fall short).

**Hypotheses, written before fitting:**
- **H22.** Joint (3) beats tied two-stage (2) by more than 0.01 nats at depth 1.
- **H23.** Joint (3) at least matches the current B (1), despite less data and no phase cells.
- **H24** (descriptive). The leaf evaluator moves weight toward material and king safety
  relative to the depth-0 weights, as M9's H9 did.

### 3.10 Better candidate selection (v3, specified 2026-12-25 before running)

**Why.** Candidates (forcing moves + the 6 quiet moves with the highest habit utility, at both
the opponent's replies and our follow-ups) missed depth 2 at full width by 0.026 (bar 0.01),
so they cannot stand in for full width in a depth ladder. Engines solve pruning for a hard max:
rank moves, search the late ones shallower (late move reductions) instead of dropping them, and
let a policy decide where effort goes (Leela). Our tree has a hard max at our follow-ups, but a
softmin (a soft average) over the opponent's replies, where every reply counts. So the opponent's
side may need a different fix from ours.

**Selection at a node** (applied separately to the opponent's replies and to our follow-ups):
- `full`: every legal move.
- `hK`: forcing moves (captures, promotions, checks) + the K quiet moves with the highest habit
  utility r·z(ψ) (current candidates, K = 6).
- `pK`: forcing + the K quiet moves with the highest policy utility r·z(ψ) + V_mover(position
  after the move), the v3f utility without the three tactics proxies, for the side to move (the
  opponent ranks by their own value: φ̃ from their side, root balance of the node). Ties as
  `np.argsort`, quiet moves in legal order.
- suffix `r` (replies only): reduce instead of drop. Replies outside the selection still enter the
  softmin, with their depth-1 value V(resolve(position after the reply)) instead of the max over
  our follow-ups. Engine analogue: late move reductions.

Mode names `d2_r<sel>_f<sel>`, e.g. `d2_rh6_ff` = replies h6, follow-ups full. Python reference in
`search_b.py` (`b_values_sel`), Rust port with parity checked as in §3.8.

**Runs** (depth 2, M10 subsample, mixture of depth 0 and depth 2, fitted as §3.7):

| Run | Replies | Follow-ups | Question |
|:--|:--|:--|:--|
| E1 | full | h6 | Cost of pruning our side only |
| E2 | h6 | full | Cost of pruning the opponent's side only |
| E3 | p6 | p6 | Policy ranking instead of habits |
| E4 | h6r | h6 | Reductions on the opponent's side |
| E5 | h12 | h12 | Wider k, the simple baseline |

Then one combined run from the best choices per side (named in the research log before it runs).
Reference: `d2cand` (= h6/h6) and `d2full`. Reported: validation NLL, the gap to `d2full` with
a paired interval, leaves searched and Rust time. For E1, also the share of replies whose pruned
max equals the full max, since E1's leaves line up one to one with `d2full`.

**Bar (as step 2):** a selection passes if its gap to `d2full` is under 0.01. Among passing
selections the cheapest (leaves) is preferred; it then carries the depth ladder (step 4).

**Hypotheses, written before running:**
- **H25.** Most of the gap comes from the opponent's side: E2's gap is larger than E1's.
- **H26.** Policy ranking narrows the gap: E3 beats `d2cand`.
- **H27.** Reductions recover most of the opponent's side: E4's gap is under half of `d2cand`'s.

**Round 2 (specified 2026-12-25 after round 1 and the diagnostic, before running).** Round 1
failed the bar everywhere (gaps 0.019 to 0.026); `results/v3/search_sel.md`. The diagnostic
(`scripts/diag_sel.py`, `results/v3/search_sel_diag.md`, 400 positions, every move searched) says
why: habits rank our best quiet follow-up near the middle (median rank 17 of 29), while the static
value after the move ranks it first (top 6: 83%); and depth-1 values track depth-2 values within a
root move (r = 0.93) but sit 0.65 lower, so plain reductions made the unsearched replies look too
good for the opponent. New selections:
- `vK` (our follow-ups): forcing + the K quiet moves with the highest V after the move (static,
  unresolved, mover's side). Engine analogue: ordering by static evaluation.
- `dK` (replies): forcing + the K quiet replies with the lowest depth-1 value V(resolve(position
  after the reply)) from the root mover's side, the most dangerous after a one-ply check.
- suffix `c` (replies): calibrated reductions. Unselected replies enter the softmin with their
  depth-1 value plus the mean of (depth-2 − depth-1) over the searched replies of the same root
  move. No fitted parameter; engine analogue: reduce, then correct for the shallower search.

| Run | Replies | Follow-ups | Question |
|:--|:--|:--|:--|
| F1 | full | v6 | Our side ranked by value |
| F2 | d6 | full | The opponent's side ranked by danger |
| F3 | d6c | full | Danger plus calibrated reductions |
| F4 | d6c | v6 | Both, the candidate for the ladder |
| F5 | d6c | v3 | Cheaper follow-ups |

Same bar and reporting as round 1.
- **H28.** F1's gap is under 0.01 (our side is fixed by value ordering).
- **H29.** F3's gap is under F2's, and F2's under E2's (0.023).
- **H30.** F4 passes the bar (gap < 0.01) at under half of d2full's Rust time.

**Round 3 (specified 2026-12-25 after round 2, before running).** Round 2 solved the opponent's
side (F3 `d2_rd6c_ff`, gap 0.004) but not ours (F1 `d2_rf_fv6`, 0.013). One wider check on our
side, value ranking with K = 12: F6 `d2_rf_fv12` (our side alone) and F7 `d2_rd6c_fv12` (with the
opponent-side fix). Same bar. **H31.** F7 passes (gap < 0.01). If it does, F7 carries into the
depth ladder; if not, F3 (our side full width) does.

### 3.11 Depth ladder with candidate search (v3, specified 2026-12-25 before running)

**Question.** Does looking further ahead keep improving the fit, or does it flatten? Full width
past depth 2 is too slow on one machine (depth 3 about 5–6 h on the subsample), so the ladder
runs with the best fully pruned selection from §3.10 (chosen after round 3, named in the research
log). The user's framing, agreed: candidates are a probe of the depth trend, not a stand-in for
full-width numbers. Reading is asymmetric: a gain with candidates is a lower bound on full
width's gain (full width searches a superset); a flat curve is inconclusive, because pruning
errors may compound per ply (the old candidates' gap tripled from depth 1 to 2), and would be
checked with full width on a slice before concluding.

**Tree** (depth D = plies after the root move, the root move's leaves as in §3.7):

    leaves(a)   = [ Q_us(s_ar, D − 1) for each selected reply r ]        (softmin_τ when fitting)
    Q_us(s, 0)  = V(resolve(s))
    Q_us(s, d)  = V(s) if the game is over, else max over selected moves f of Q_opp(s_f, d − 1)
    Q_opp(s, 0) = V(resolve(s))
    Q_opp(s, d) = V(s) if the game is over, else min over the selected replies' values

- The first opponent reply is soft (fitted τ_b), later ones hard (min), as agreed for step 4.
  (The fixed-τ variant for later replies is not run now; it needs τ inside the search.)
- Every opponent node uses the reply selection, with its reductions: unselected quiet replies
  enter with Q_us(s_r, 0) plus the mean of (Q_us(s_r, d − 1) − Q_us(s_r, 0)) over the searched
  replies. Every node of ours uses the follow-up selection. Depths 1 and 2 reproduce
  `b_values_sel` exactly (it becomes this recursion).
- No alpha-beta: the calibrated reductions need exact values of the searched replies.
- With calibrated danger replies, depth 1 equals full width exactly (every reply gets its exact
  depth-1 value), so depth 1 is `d1full`.

**Runs.** Depths 1–4 with the chosen selection on the M10 subsample (Rust, parity with Python on
real positions at every depth; depth 4 timed on a slice first). Fitted as §3.7: each depth alone
as a mixture with depth 0, and one mixture over depth 0 and all depths. Depth 5 only if depth 4
still pays and the time allows.

**Hypotheses, written before running:**
- **H32.** Depth 3 beats depth 2 (same selection, mixtures) by more than 0.01.
- **H33.** Depth 4 beats depth 3 by more than 0.005 (depth still pays).
  *Not tested:* depth 4 was stopped for cost; the ladder ends at depth 3 (research log, 2026-12-25).
- **H34** (descriptive). In the mixture over all depths, higher bands put more weight on the
  deeper components.

### 3.12 Full width at depths 3–6 on the cloud (v3, specified 2026-12-25 before running)

**Purpose.** A write-up reference, not the product: the demo and the model going forward use the
depth-3 candidate ladder (§3.11), as agreed with the user. Full width answers what §3.11 could
only bound. How much do candidates lose at depth 3? Does the full-width curve keep paying at
depths 4 and 5, or flatten?

**Exact alpha-beta.** With full-width selections the tree of §3.11 is a plain max/min tree below
the first opponent reply. That reply needs every value (softmin), so it stays a plain loop, but
each reply's subtree Q_us(s_ar, D − 1) is computed by alpha-beta with the window (−∞, ∞) at
its root:
- Fail-soft alpha-beta returns the exact minimax value when the window at the root is (−∞, ∞).
  The values are taken from the same leaf and terminal evaluations and only compared, never
  combined, so the result is bit-identical to `b_values_sel` with `f`/`f` (no tolerance).
- Move ordering only changes speed, never values. Ordering is tuned for speed on a slice, which is
  not tuning on data. Our nodes try moves in descending static value V (root mover's side),
  opponent nodes in ascending value; nodes just above the leaves use a cheap ordering (captures
  first by victim value).
- Depth 2 gains nothing (follow-ups are leaves). The gain grows with depth.
- No transposition table, no iterative deepening: keep the search simple and exact.
- Parallelism: positions in parallel and, within a position, root moves (rayon work stealing),
  so one deep position does not hold up a chunk.

**Checks before the cloud run.**
1. Alpha-beta equals plain full width bit for bit: depth 2 and 3 on 30 real positions; depth 4
   on positions with few legal moves (plain depth 4 is too slow otherwise).
2. Plain full width at depth 3 matches the Python reference on a few positions (the existing
   parity tests cover depth 3 only with selections).
3. Local timing per position on a slice at depths 3, 4 and 5 to size the job against the credit
   ($300) and the quota (32 vCPUs).
4. On the cloud machine, a small test run with `--verify` against values computed locally (exact
   equality: same architecture, and the evaluator uses only +, ×, ÷).

**Runs.** `d3ab`, `d4ab`, `d5ab` (D = depth, full width, alpha-beta) on the M10 subsample (17,500
positions), in that order, in isolated, checkpointed chunks (§3.11 incident). Depth 5 only if
the timing says it fits. *Timing (on the VM, 64 random positions; depth 6 from 16):* depth 4 0.33 s
and depth 5 1.3 s per position, about 1.6 h and 6.3 h; depth 6 13.6 s, about 66 h. All fit the
credit, so `d6ab` is added as the last mode (decided from timing, before any result; it can be
stopped without affecting depths 3–5). Fitted as §3.7: each depth alone as a mixture with depth 0, and one
mixture over depth 0 and all full-width depths 1–6. Compared with the candidate ladder.

**Hypotheses, written before running:**
- **H35.** Full width at depth 3 beats candidates at depth 3 (2.0126) by more than 0.005: the
  candidate gap at depth 2 was 0.009 and pruning errors do not shrink with depth.
- **H36.** Full-width step gains keep shrinking: depth 2 → 3 is under depth 1 → 2 (+0.038), and
  depth 3 → 4 under depth 2 → 3 (and so on to depth 6).
- **H37** (descriptive). In the mixture over full-width depths 0–6, the weight on deeper
  components rises with rating, as H34 found for candidates.

### 3.13 A free latent as a yardstick for variant B (v3, specified 2026-12-25 before fitting)

**Purpose: report only.** Not part of the model or the demo. Latent *styles* were closed for
the model: a player-level latent cannot help anonymous positions (it averages back to the band
model), and per-decision latents stay explainable only with named mechanisms, which variant B
already is (research log, 2026-12-25). What is left to learn is a yardstick: variant B is a
per-decision latent with named components (no lookahead, lookahead to depth k). How much of the
variation between decisions that an *unnamed* latent can find does B explain, and what remains?
A latent on the weights only reweights existing principles; missing features are a separate gap
(measured against black-box references such as the Stockfish mixture).

**Models** (M10 subsample, the same data, train/validation split, L2 and recipe as `fit_b.py`;
per band b, classes j = 1..K, depth components k):

    free      P = Σ_j π_b,j softmax((w_b + d_j)·x)              d_1 = 0, d_j shared by bands
    temp      P = Σ_j π_b,j softmax(κ_j w_b·x)                  κ_1 = 1   (control)
    B + free  P = Σ_j Σ_k π_b,j ρ_b,k softmax((w_b + d_j)·x + β_b Δ_k)
    B + temp  P = Σ_j Σ_k π_b,j ρ_b,k softmax(κ_j w_b·x + β_b Δ_k)

- Δ_k as in the best B model: depths 1, 2, 3 with candidates (`rd6c_fv12`), plus k = 0 (no
  lookahead). Class and depth are independent (π × ρ), one τ_b and β_b as in B.
- Class deviations d_j are shared across bands (M7: shared styles were as good as per-band ones,
  and this keeps the parameter count low on 10,500 training positions); only π varies by band.
- `temp` is M7's lesson as a control: much of a free mixture's gain is "sharp vs loose" choice
  (a scale on the utilities), not reweighting of principles.
- K ∈ {2, 4, 8}, two seeds (random small d_j or κ_j at the start; w from v3f, as in B).
  L-BFGS, 500 iterations (M7 hit 300). Seeds disagreeing by more than 0.005 are reported, not
  tuned away.
- Reported: validation NLL, top-1, paired gains with 90% intervals resampling games.

**Hypotheses, written before fitting:**
- **H38.** The free latent on v3f gains 0.10–0.15 over v3f at K = 8 (M7: 0.10–0.125 on older
  features).
- **H39.** B explains most of it: B + free (K = 8) beats B by less than 0.03.
- **H40.** The remainder is mostly looseness: B + temp (K = 8) gets at least half of B + free's
  gain over B.

### 3.14 Freeze and final test evaluation (v3, specified 2026-12-25 before touching the test split)

**Frozen model** (as validated on the M10 subsample; agreed with the user):
- v3f features (44); weights per band, maximum likelihood, L2 = 1e-4 (the recipe of §3.7).
- Variant B: mixture over no lookahead and depths 1–3 with candidates (`rd6c_fv12`, §3.10–3.11),
  leaves scored by the frozen depth-0 v3f evaluator (`data/v3/fits/r2f_v3f_six.npz`).
- Careless component: two-component temperature mixture (§3.13), κ shared, share per band;
  seed 0, 500 iterations.

**Data.** B was developed on the old data (re-featurised v2 games); its fitted parameters are tied to
that data's feature scaling, so the recipe is refitted on the new data:
- Train: 20,000 positions drawn at random (seed 0) from the new training split (size set by
  search time; the old fits used 10,500).
- Sanity check: 7,000 random new validation positions. Confirms the pipeline on the new data
  before the test split is scored; a check for bugs, not a tuning step.
- Test: the whole new test split, 56,000 positions (8,000 per band; moves by test players).

**Searches.** `d1_rd6c_fv12`, `d2_rd6c_fv12`, `d3_rd6c_fv12` on all 83,000 positions (Rust, isolated
checkpointed chunks, `--verify`).

**Models on test**, all fitted on the same 20,000 training positions: v3f; v3f + B; v3f + B +
careless (the headline). For context: the official v3f model (hierarchical, six phase cells, full
training split) and Maia-1 (the net matched to each band, real game history, as
`results/maia/summary.md`), scored on the same positions.
- *Added before any test number (after the dry run):* B + careless on top of the official v3f
  weights, held fixed, with only B's own parameters (shares, τ, β, κ) fitted on the 20,000
  positions. The headline refits its weights on 20,000 positions while the official model used
  420,000, so the headline could trail the official model for lack of data alone; this row
  separates the two.
- **Changed before any test number, at the user's objection: the final model is that row.** The
  official v3f weights (all 420,000 training positions, hierarchical, six cells) held fixed, plus
  B + careless, with only B's own ~40 parameters fitted on the 20,000 positions. Refitting the
  weights on 20,000 positions was a constraint of the B development subsample, not a modelling
  choice, and discards most of the data. The 20,000-position refits stay as a check against the
  development recipe; "official v3f + B" (no careless) is added to separate the two components.
  Caveat: fixed weights cannot adjust to the lookahead (in development they were refit jointly);
  the check positions show what that costs.
- Sanity gate on the check positions: the final model must beat the official v3f by more than
  0.05 nats with no NaNs, otherwise the test split is not scored. The dry run (400 training positions,
  validation positions in the test role) showed the per-band refit overfits badly at that size
  (v3f 3.03), so the gate is meaningful only at full size.

**Reported:** NLL, top-1, top-3 weighted by `w` (v3 protocol) and unweighted; by phase and band;
paired gains with 90% intervals resampling games; the fitted depth and careless shares by band.
Not on test: blunder rates (no Stockfish scores on test positions) and the full-width runs.

**Full-training-split fit (2026-12-26, agreed with the user before any full-fit number).**
B's own parameters are fitted on all 420,000 training positions (searches and fit on the cloud,
`scripts/fit_final_full.py`); the 20,000-position run above is a preview.
- **Careless dropped from the final model.** It adds about 0.02 nats but explains nothing (it never
  appears in an explanation, only reshapes probabilities), its meaning is unstable (with fixed weights
  it fits as a sharper copy, κ = 3.14), and it does not fix the flat blunder rate. Chosen for
  interpretability, not on validation; B + careless is reported as an ablation.
- **Final model: the official v3f weights held fixed + B** (only B's ~40 parameters fitted), as
  agreed above. Both variants are two-stage (leaf evaluator frozen); the dropped joint fit of §3.9
  is a different thing.
- **Selection rule on the check positions** (7,000 validation positions): switch to the variant
  with root weights refitted together with B only if it beats the fixed-weights model by more than
  0.01 nats with its 90% interval above zero. Otherwise keep fixed. The test split is then scored
  once; the non-selected variant and the careless fits are reported as ablations.

**One run.** Whatever comes out is reported. Elo games for the final bot follow separately; they
do not use the test split.

### 3.15 Elo of the final bot (v3, specified 2026-12-26 before any game)

**Question.** How strong does the final model play, and how much does lookahead add, on the
Lichess scale?

**Bots.** At each of the 7 bands: the final model (official v3f weights fixed + B, parameters from
`data/v3/final/params_full.npz`) and the official v3f alone (no lookahead). Each plays in two
modes: *top move* (its most likely move, as Maia's bots play) and *sampling* (a move drawn from its
distribution, as a human of that band would according to the model). Plus, for the final model only,
*top-3*: a move drawn from its three most likely moves in proportion to their probabilities (the demo's
default opponent, agreed with the user). 35 bots in all.

**Per move,** the bot computes exactly what the final evaluation scored: the 44 v3f features of
every legal move (with the move history for the reactive features), the official weights of its
band and phase cell, and the three searches (`d1/d2/d3_rd6c_fv12`, Rust) feeding B's mixture.
Popularity features: the stored tables only hold the opening lines of the sampled positions, so
the counts are recomputed on demand from the same 10M opening games (a sorted prefix index), with
the same definition (no leave-one-out: the bot's game is not in the counts).

**Parity before any game:** on 50 random test positions, replayed from their games, the bot's
features must match the stored ones and its log-probability of the played move must match
`results/v3/final_full_test` (to 1e-3, float32 vs float64), for both models.

**Protocol (as `scripts/play_maia.py play-top`).** Each bot plays the three Maia-1 nets (1100, 1500,
1900; lc0 0.32.1, one node, top policy move) from the same 10 human openings
(`results/maia/openings.json`), each with both colours: 60 games per bot, 2,100 games. Ratings: one
joint Bradley-Terry fit with all earlier games (M10, Maia, top-move), Maia fixed at the Lichess
rapid ratings of Maia's bots (1533, 1617, 1727), weak prior as before, 90% bootstrap over games.
Run on the cloud VM (the depth-6 full-width run pauses meanwhile).

**Anchor sensitivity (added 2026-12-26 before any game, after checking the live Lichess bot list).**
The Maia anchors stop at 1533, so weak bots are extrapolated. Three more Lichess bots are open source
and hardware-independent (fixed-ply search; `github.com/herohde/morlock`), rated on many games with a
large share of human opponents (last 300 rated rapid games, 2026-12-26): sargon-1ply (rapid 1246,
58k games, 78% human), bernstein-2ply (1184, 21k, 50%), turochamp-1ply (1370, 20k, 46%). Run with
the flags their names and the source defaults imply (`sargon --ply 1`, `bernstein --ply 2`,
`turochamp --ply 1`; default noise), an assumption since their Lichess flags are not published.
- Games: the 21 sampling and top-3 bots play each of the three (10 openings × 2 colours): 1,260
  games. Consistency: each of the three plays each Maia net over the same openings: 180 games.
- Primary ratings stay Maia-anchored (the three are free players in that fit). Sensitivity: the same
  fit with the three also fixed at their Lichess rapid ratings; reported side by side.
- Consistency check: their Maia-anchored ratings against their Lichess ratings. Agreement within
  about 100 points supports the extrapolation below 1533; a larger gap is reported as such.
- Caveat: part of their ratings comes from bot opponents (the author notes ratings dropped once bots
  were allowed), and our builds are the current source, not necessarily the deployed versions.

**Hypotheses.**
- **H41.** The top-move final bot gets stronger with band: its 2200 bot is rated above its 1000 bot,
  with the 90% interval of the difference above zero.
- **H42.** Lookahead adds strength: averaged over the 7 bands, the final bot is rated above v3f
  alone in top-move mode, interval above zero.
- **H43 (descriptive).** Sampling compresses the ratings: the 1000-to-2200 spread of the sampling
  final bots is smaller than that of the top-move ones (M10 saw the same).

The top-3 bots are reported descriptively (no hypothesis): their ratings label the demo's opponents.

Caveats carried over: the Maia anchors span only 1533–1727, so ratings far outside are
extrapolated; Maia's Lichess bots are assumed to play the one-node top policy move as replayed.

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
