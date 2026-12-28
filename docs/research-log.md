# Research Log

A dated lab notebook: what was done, what was decided and why, and what was observed,
including dead ends. Newest entries at the bottom.

## 2026-12-15: M0, design and environment

- Wrote `docs/design.md`: four research questions, hypotheses H1–H3 (recorded before any
  results), model, features, data, evaluation and milestones.
- Environment: Python 3.12 venv, python-chess 2.0.0, pandas 3.1, JAX 0.12 / NumPyro 0.22.
- Constraint: about 13 GB free disk. The full Lichess monthly dump (~30 GB compressed) won't
  fit, so the pipeline **streams** the head of the dump and stops once the per-band quotas
  are full. Consequence: the sample comes from the first day(s) of one month. This is noted
  as a limitation.
- Decision: phase is an observed variable (computed from material and ply), not latent.
  Latent structure is reserved for plans (stretch goal).
- Decision: the hierarchy across rating bands is a Gaussian random walk, not an exchangeable
  prior, because bands are ordered and neighbouring skill levels should behave alike.

## 2026-12-15: M1, data pipeline (code)

- `collect_games.py` streams `lichess_db_standard_rated_2026-11.pgn.zst` through `zstd -dc`
  and keeps rated rapid/classical games (Lichess's own `Event` category), with normal or
  time-forfeit termination, both players in the same 200-point band from 1000 to 2399, at
  least 20 plies, and clock data. Throughput: about 11.5k games/s scanned.
- Observation: the 2200–2399 band is rare. About 0.09% of all scanned games qualify, versus
  15k games for the 1000–1999 bands within the first ~1.3M games. Filling it needs about
  17M scanned games, so it dominates collection time.
- Features (`src/ecp/features.py`): 10 tactical and 24 principle features, as in the design
  doc. Implementation notes:
  - SEE uses the *legal* capture generator recursively (least valuable attacker first), so
    pins are handled correctly. Promotions during exchanges are approximate.
  - Many features are computed as "value after the move" rather than "change". In a
    conditional logit these are equivalent, because terms constant across a position's legal
    moves cancel in the softmax.
  - "Our threats" and "our mobility" are computed after a null move (a pass), which is
    standard but approximate when the move gives check.
- Feature extraction costs about 11 ms per position (opening) on one core. Building the
  move-level table in memory as Python dicts would need >10 GB at full scale, so the
  builder writes float32 Parquet parts every 2,000 games.
- Test bugs found while writing feature tests (all in the *tests*, not the features): a
  pawn on e7 doesn't attack d5; a queen next to its king isn't free; a rook can interpose
  against a back-rank "mate". Kept as a reminder that hand-built chess test positions need
  care.
- Installed Stockfish 19 via Homebrew for the engine baseline. Homebrew also ran its
  automatic cleanup, which removed some stale `__pycache__` files from the system Python
  3.14 site-packages. That is harmless and unrelated to this project's venv.

## 2026-12-15: M1, data built

- Collection scanned 17.8M games in 26 min and kept 105,000 (15,000 per band). The games
  span UTC 2026-11-01 to 2026-11-06. 98% are rapid; 80% are 10+0. Median game length grows
  with rating, from 55 plies (1000–1199) to 73 (2200–2399). Time forfeits are 9–11%.
- Features: 4,000 games per band × up to 10 positions gives 280,000 positions and 8.67M
  legal-move rows (71 MB Parquet). This took 16 min on 8 cores. Splits by game: train
  225,350 / val 27,760 / test 26,890 positions. Average of 31 legal moves per position. 50%
  of positions are "tactical" by the design-doc definition.
- Phase mix: about 40% opening (moves 1–10), 52% middlegame, 8% endgame. Endgames become
  more common with rating (2.5k → 3.5k positions per band).
- Bug: pandas 3 `groupby(...).apply` drops the grouping column, which broke per-band
  sampling. Replaced with `groupby(...).sample(n=...)`.

## 2026-12-15: M2, baselines and flat conditional logit (validation)

| Model | NLL | Top-1 | Top-3 |
| --- | --- | --- | --- |
| B0 uniform | 3.311 | 0.050 | 0.144 |
| B1 material (SEE) | 2.883 | 0.174 | 0.302 |
| T tactical-only | 2.450 | 0.302 | 0.524 |
| P principle-only | 2.964 | 0.182 | 0.399 |
| TP full, per band | 2.235 | 0.344 | 0.623 |
| TPx full, per band × phase | 2.190 | 0.356 | 0.640 |

- L2 = 1e-4 was best of {1e-4, 1e-3, 1e-2}. That is the edge of the grid, but with
  ~200k training positions and 34–102 parameters per group, regularisation barely matters.
- Predictability is nearly flat across rating (top-1 between 0.34 and 0.37 for TPx). This is
  consistent with Maia's finding that move-matching accuracy for a rating-matched model is
  similar across levels. Our ceiling is well below Maia's (~0.5 top-1 on their data, not
  directly comparable).
- Tactics carry most of the signal overall, but in the **opening** principles do better
  than tactics on top-3 (0.47 vs 0.38). This is a first sign for H1.
- Per-band weights of TP (first look at RQ2):
  - The penalty for leaving material hanging almost doubles from 1000–1199 to 2200–2399
    (−1.21 → −2.31 per s.d.).
  - The weight on SEE material gain rises from 2.27 to 3.21, and the penalty for allowing
    mate in one from −0.10 to −0.46. This supports H2.
  - The weights on checks, knight moves, captures and king pressure decline with rating,
    which supports part of H3. Retreat aversion does *not* decline: the strongest band
    avoids retreats slightly more, contrary to H3.
  - Possible feature-validity problems: `king_exposure` has a positive weight (moves that
    let more enemy pieces bear on one's own king are *preferred*), and `promotes` is
    negative. The second is probably collinearity with `see_gain`, which already includes
    the promotion gain. The first needs investigation; see M4/M5 notes.

## 2026-12-15: M3, hierarchical model, first run

- SVI (AutoNormal, 800 full-batch Adam steps, initialised at the band × phase MLE): val
  NLL 2.1870 vs 2.1896 for the independent MLE. A small gain, as expected with ~32k
  positions per band.
- Learning curve, first version, 2 seeds: pooling helped at 1,000 and 4,000 positions per
  band, and was mixed at 250. **Problem found:** the no-pooling baseline's L2 grid at each
  size was {1e-3, 1e-2, 1e-1}, which omits 1e-4, the best value on the full data. That
  could unfairly handicap the baseline at larger sizes. Rerunning with
  {1e-4, 1e-3, 1e-2, 1e-1}, 5 seeds, and sizes {250, 1000, 4000, 16000}. The first-run
  numbers are not reported.
- The weight-vs-rating plot shows a clear skill gradient in principle features in the
  **opening**: centre control 0.69 → 0.95 and development 0.19 → 0.36. Opening checks and
  king pressure become strongly negative with rating (premature attacks are avoided).
- Concern: the posterior intervals look very narrow, which is typical of mean-field VI.
  Added `scripts/check_svi_vs_nuts.py` to compare against NUTS on a reduced problem.
- Some cells are unidentified: `early_queen` is zero by construction outside the opening, and
  castling is rare in endgames. The plot now omits cells with fewer than 30 positions where
  the feature varies across legal moves.

## 2026-12-15: M4, principles vs tactics, and the engine baseline (validation)

**A. Decomposition (RQ3).** principle_value = NLL(T) − NLL(TP), tactical_value =
NLL(P) − NLL(TP). Each "unique share" is that value divided by TP's gain over uniform.

| Positions | Principles' unique share | Tactics' unique share |
| --- | --- | --- |
| opening / quiet | 0.71 | 0.28 |
| opening / tactical | 0.10 | 0.68 |
| middlegame / quiet | 0.30 | 0.69 |
| middlegame / tactical | 0.02 | 0.80 |
| endgame / quiet | 0.19 | 0.94 |
| endgame / tactical | −0.01 (n.s.) | 0.86 |

- **H1 is supported, and sharply.** Principles are the main explanatory signal in quiet
  opening positions, a minority signal in quiet middlegames, and nearly irrelevant once
  material is en prise. In tactical endgames their contribution is indistinguishable from
  zero (90% CI −0.04 to 0.02 nats). The shares don't sum to 1, because the two groups
  overlap: a shared part is explained by either group.
- The principle share is flat across rating (0.18–0.21 in every band). Rating changes
  *how* principles are weighted (M3), not *how much* of choice they explain.
- Caveat: "opening/quiet" mixes genuine principle-driven choice with memorised theory.
  Principle features like centre pawn moves and development correlate with book moves, so
  part of this share may be memory that looks like principles. To be tested by excluding
  plies < 10, or by comparing with an opening-book indicator (future work).

**B. Engine.** Stockfish 19 at depth 10 with MultiPV = all legal moves, on a stratified
subsample (1,500 train / 1,000 val positions per band). This took 70 min on 8 cores, about
4× my estimate, because middlegames with many legal moves dominate the cost.

| Model (val engine subsample, n = 7,000) | NLL | Top-1 | Top-3 |
| --- | --- | --- | --- |
| B0 uniform | 3.307 | 0.051 | 0.146 |
| B1 material | 2.880 | 0.176 | 0.305 |
| B2 engine-softmax (Regan-style) | 2.390 | 0.380 | 0.647 |
| TP full (refit on same subsample) | 2.248 | 0.340 | 0.616 |
| E+TP (engine loss as an extra feature) | 2.064 | 0.403 | 0.685 |

- The interpretable model beats the engine-softmax baseline on likelihood (−0.14 nats) but
  loses on top-1 (−4 points). It is better calibrated about *which alternatives* humans
  consider, and worse at pinpointing the single best move.
- Principles and tactics add 0.33 nats on top of the engine (E+TP vs B2). Much of human
  choice is not explained by how good a move is. This is evidence the feature set captures
  human-specific tendencies, not just a crude engine.
- The engine-softmax weight per pawn of loss doubles with rating (0.72 → 1.47): stronger
  players' choices track engine evaluation more closely. This is a sanity check that the
  band labels carry the signal we expect.
- **Follow-up on the memorisation caveat.** Quiet opening positions split by ply: the
  principle unique share is 0.78 at moves 1–5 (n = 3,813) and 0.63 at moves 6–10
  (n = 2,947), with tactical shares of 0.21 and 0.37. Principles still dominate at moves
  6–10, where memorisation is weaker for these rating levels. The opening result is not
  just a book effect, though early moves probably inflate it. (One-off analysis; numbers
  from `results/m2/per_pos_val.pkl`.)

## 2026-12-15: M3, model criticism and revision (v1 → v2)

- The corrected learning curve (L2 grid {1e-4, …, 1e-1}, 5 seeds) at **250 positions per
  band** for v1 gave hierarchical vs MLE validation NLL of 2.420 vs 2.398, 2.371 vs 2.410,
  **2.642** vs 2.411, 2.360 vs 2.462, and 2.297 vs 2.396. v1 wins on 3 of 5 seeds but has one
  catastrophic seed. (Run stopped after n = 250 to switch to the combined comparison below;
  log in `data/m3_lc_v1_partial.log`.)
- **Diagnosis.** In v1, the first band's weights have an independent wide prior,
  Normal(0, 3), per phase, and the random walk only pools *across bands*. With 250
  positions per band, each band's endgame cell has about 15 positions for 34 weights.
  Nothing shrinks those weights or shares information across phases, so a sparse cell can
  overfit and the random walk propagates the error to every band.
- **v2.** The first band's phase weights are partially pooled towards a shared per-feature
  mean: `w0[p, f] = mu[f] + sigma_ph[f] * z[p, f]`, with `mu ~ N(0, 2)` and
  `sigma_ph ~ HalfNormal(0.5)`. The random walk over bands is unchanged. Sparse phases now
  borrow strength from the others, and the model learns per feature how much phases differ.
  This is the standard fix (a deeper hierarchy). It is chosen *before* seeing v2's results.
- Rerunning the learning curve with MLE, v1 and v2 on identical subsamples, and refitting
  the full-data posterior with v2. The v1 full-data posterior is kept as
  `results/m3/posterior_v1.npz`.

## 2026-12-15: M3, v2 results

- Full data: v2 val NLL 2.1872 (v1 2.1870, MLE 2.1896). The models are indistinguishable at
  ~32k positions per band, as expected.
- Learning curve. MLE L2 tuned on validation from {1e-4, …, 1e-1}; 5 seeds per size;
  identical subsamples for all three models.

| Positions per band | MLE | v1 | v2 | v2 gain (sd) | v2 wins |
| --- | --- | --- | --- | --- | --- |
| 250 | 2.415 | 2.418 | **2.342** | 0.073 (0.101) | 4/5 |
| 1,000 | 2.259 | 2.211 | **2.207** | 0.052 (0.003) | 5/5 |
| 4,000 | 2.203 | 2.194 | **2.194** | 0.010 (0.001) | 5/5 |

  - Partial pooling gives a reliable gain that shrinks as data grows. This is the expected
    shape, and it is the main predictive argument for the hierarchical model.
  - With the corrected grid, the MLE at 4,000 per band is 2.203. The first run's 2.228
    confirms the original grid handicapped the baseline.
  - At 250 per band, v2 still loses on one seed (seed 2: 2.496 vs 2.411). Diagnosis: v2
    inflates `see_gain` and `hangs_value` in sparse cells (for example, 2200+ opening
    `see_gain` 5.4 vs MLE 1.6). Plug-in predictions then become confidently wrong on a few
    validation positions, costing up to 177 nats each; the worst 50 positions account for
    the entire excess. This is near-separation with a too-permissive Normal(0, 2) prior on
    standardised weights.
  - Follow-up (`scripts/run_m3_priors.py`): compare prior scale 2 vs 1, scored by the
    plug-in posterior mean vs the posterior predictive, at 250 and 1,000 per band.
- The v2 posterior (`results/m3/posterior.npz`) is the one used for M5's explanations.

## 2026-12-15: M3, prior scale, scoring rule, and why the predictive helps

- `run_m3_priors.py`: v2 with prior scale 2 vs 1, scored by plug-in vs posterior
  predictive (50 draws), on 5 seeds at 250 and 1,000 positions per band.

| Positions per band | MLE (tuned) | v2 plug-in | v2 predictive | Predictive wins | Worst seed vs MLE |
| --- | --- | --- | --- | --- | --- |
| 250 | 2.415 | 2.342 | **2.229** | 5/5 | −0.166 |
| 1,000 | 2.259 | 2.207 | **2.199** | 5/5 | −0.057 |

  - **Prior scale makes no difference** (scale 1 vs 2: ≤ 0.002 nats). The seed-2 failure
    was not a prior problem.
  - **The scoring rule makes all the difference.** Under the posterior predictive, the
    hierarchical model beats the tuned MLE on every seed, and even its worst seed is 0.17
    nats better. The inflated weights in sparse cells come with wide posteriors, so
    averaging over draws neutralises them. The plug-in mean throws that information away.
- `check_predictive_calibration.py`: is it just calibration? An oracle temperature is
  fitted on validation itself, an upper bound for calibration alone (3 seeds).

| Positions per band | v2 plug-in | Oracle-T plug-in (T) | v2 predictive |
| --- | --- | --- | --- |
| 250 | 2.382 | 2.357 (1.23) | **2.231** |
| 1,000 | 2.208 | 2.207 (1.05) | **2.200** |
| all (~32k) | 2.1872 | 2.1872 (1.00) | 2.1867 |

  - Calibration explains only a small part of the gap (0.025 of 0.15 nats at 250 per
    band). The rest comes from the predictive being a **mixture of conditional logits**.
    This is effectively a random-coefficients (mixed) logit, which relaxes IIA and is more
    expressive than any single logit (Train, ch. 6). The effect vanishes on the full data,
    where the posterior is narrow (T = 1.00, predictive ≈ plug-in).
  - Implication for the report: (a) Bayesian evaluation should use the posterior predictive;
    (b) the gain from a mixture over weight vectors hints that an explicit mixed or
    latent-class logit (the latent-plans stretch goal) may beat the single-logit models
    even with full data. That is now a concrete, motivated hypothesis for M7.
- Caveat: the MLE's L2 and the v2 initialisation are both tuned on validation. That gives
  slight validation leakage, applied equally to both sides. Final numbers come from the
  untouched test split.

## 2026-12-15: M5, explanation analysis, and a wording bug

- First M5 run (1200–1399 vs 2000–2199 contrast, validation split): the most likely move
  differs between the two bands in 15.2% of positions. The top driver is "credible" (90%
  interval excludes 0) in 99% of them. Top-feature agreement is 96% across posterior draws
  and 94% across MLE refits on 63% game subsamples. Deleting the top term flips the
  predicted move in 55% of positions, vs 22% for a random non-zero term.
- **Bug found by reading the worked examples.** The renderer collapsed two signs (which move
  has more of a feature, and which band weights it more) into one verb. That produced
  sentences such as "the 2000 player prefers O-O because it values that it is a capture".
  The actual content was "dxe5 is a capture, and the stronger player is less drawn to
  captures". About half of the rendered lines were misleading. The numbers were right; the
  words were wrong.
  - Fix: each term now states both facts ("{move} {feature} more than {other}; a 2000
    player is more drawn to / more put off by this"). Added a regression test,
    `tests/test_explain.py`.
- Second issue: castling sets both `castles` and `piece_king`, so explanations showed
  "+0.68 castles, −0.50 moves the king" for one idea. When either move is castling, the
  king-move term is now merged into the castling term.
- Lesson for the report: being faithful to the model doesn't make an explanation correct as
  written. The natural-language layer needs its own tests, and the only reason this was
  caught is that the examples were read by hand.
- Caveat: the 99% credible share uses mean-field SVI intervals, which are likely too
  narrow. The NUTS comparison (running) will quantify how much.

## 2026-12-15: M6, final test-split evaluation (run once)

- `scripts/run_test_eval.py`: all models fitted on train, with hyperparameters frozen from
  validation (L2 = 1e-4; v2 posterior from M3). The test split was not used before this run.

| Model | NLL [90% CI] | Top-1 | Top-3 |
| --- | --- | --- | --- |
| B0 uniform | 3.308 | 0.051 | 0.145 |
| B1 material | 2.885 | 0.175 | 0.303 |
| T tactical-only | 2.448 | 0.302 | 0.522 |
| P principle-only | 2.957 | 0.181 | 0.395 |
| TP full, per band | 2.233 | 0.345 | 0.621 |
| TPx full, per band × phase | 2.188 [2.174, 2.202] | 0.357 | 0.638 |
| Hierarchical v2, plug-in | 2.186 [2.171, 2.201] | 0.360 | 0.639 |
| Hierarchical v2, predictive | 2.186 [2.170, 2.200] | 0.360 | 0.639 |

- Test numbers replicate validation to within 0.005 nats for every model. There is no sign
  of overfitting to validation through the many model choices made there.
- Calibration: expected calibration error of the hierarchical plug-in over all legal moves
  is 0.004.
- Engine test subsample (n = 7,000): engine-softmax 2.431 / 0.370 top-1; TP 2.280 / 0.336;
  E+TP 2.109 / 0.394. Same conclusions as on validation.
- By band (hierarchical): top-1 ranges from 0.347 to 0.370 with no trend. NLL is lowest at
  2000–2199 (2.140) and highest at 1000–1399 (2.217).

## 2026-12-15: Posterior calibration, SVI vs NUTS

- `check_svi_vs_nuts.py`: the same v2-style random-walk model on middlegame positions,
  1,000 per band (7,000 positions, 230k rows). SVI (3,000 steps) vs NUTS (2 chains × 400
  warmup + 400 draws, 54 min).
  - NUTS diagnostics: max R-hat 1.024, min ESS 218, 4 divergences. Acceptable for a
    calibration check, but not perfect.
  - SVI/NUTS posterior SD ratio: median 0.82, 10th percentile 0.46, 90th 1.17. The worst
    are correlated features: `opp_mobility` (0.44), `is_check` (0.52), `advance` (0.61),
    `mobility` (0.69).
  - Means agree (median |diff| 0.30 NUTS SDs), and τ correlates at 0.98 across features.
- `check_contrast_credibility.py`: posterior deviations widened by k. The share of
  1200-vs-2000 contrasts whose top driver is credible is 0.991 (k = 1), 0.982 (k = 1.22)
  and 0.943 (k = 2.17). The contrast claims are robust to the known SVI under-dispersion.
- Report updated (limitations section, explanation table).

## 2026-12-15: M7 design (latent styles), written before fitting

- The original stretch goal was latent *plans* with HMM dynamics over consecutive moves.
  Our positions are about 5 sampled plies per player per game, not consecutive, so an HMM
  is not identifiable from this data. Replaced by latent *styles*: a class redrawn every
  decision (per-decision mixture) or held fixed for one player through one game
  (per-group mixture). Hypotheses H4–H6 and the control (shuffled groups) are written in
  `docs/design.md` §3.3 before any fit.
- Direct L-BFGS on the marginal likelihood instead of EM: one jitted objective, a
  synthetic recovery test (`tests/test_models.py::test_group_mixture_recovers_styles_and_persistence`)
  checks that it recovers two planted styles and that leave-one-out conditioning helps
  when styles persist.

## 2026-12-15: M8 demo, and a feature flaw it exposed

- Static site in `web/`: Pyodide runs `src/ecp/features.py`, `explain.py` and a new thin
  `web_api.py` in a Web Worker. There is no JavaScript re-implementation of the model, so the
  demo cannot drift from the research code. The model bundle holds 100 posterior draws of the v2
  W (0.29 MB). Two modes: *Explore* (likely moves per rating, the 1200-vs-2000 contrast,
  per-move "why") and *Play the model* (a bot that samples moves as a chosen rating
  would, plus coach feedback on each of your moves).
- `explain.rating_contrast` was refactored into `pair_contrast(a, c)` so the coach can
  explain "why a 2000 prefers X over the move you played", not only over the weak band's
  top move. Behaviour of `rating_contrast` is unchanged (tests pass).
- Contrast terms now carry an `identified` flag (from `results/m3/identified_cells.npy`)
  so the demo can say when a weight is set mostly by the prior.
- **Flaw found by playing with the demo: underpromotion.** `promotes` is 1 only for
  promotion to a queen. Because promotions are rare, the standardised feature is large
  (std 0.012), and its slightly negative weight (it is collinear with `see_gain`, which
  already counts the promoted piece) pushes the model *away* from queening relative to
  underpromotion. On validation: 117 positions (0.4%) have a promotion available. The
  model's top move is an underpromotion in 44 of them, and humans underpromoted once. When
  the human queened, the model still put 16% on underpromotions. The aggregate NLL effect
  is about 0.001 nats, so no reported result changes, but the bot in the demo will
  sometimes underpromote. Fix for the next feature version: an `underpromotes`
  indicator (see M7/M8 follow-up below for a quick test).
- Example gallery: validation positions only (never test), where 1200 and 2000 disagree,
  both are fairly decisive (p ≥ 0.3), and the top driver is credible *and* identified.
  The first build without the identified filter picked the underpromotion position above,
  which is how the flaw was found.

## 2026-12-15: M7 results (validation)

- `run_m7.py`: grid over kind {hybrid, styles} × level {decision, group} × K {2, 3, 4}
  × 2 seeds, then hybrid per-decision K {6, 8}. L-BFGS, L2 = 1e-4, maxiter 300 (most fits
  stopped at the cap, so these are slight underestimates of what each K can do). About 3
  minutes per fit on the full train split (6.98M move rows).
- **H4: supported, and much larger than predicted.** Per-decision mixtures beat TPx (2.190):
  K = 2: 2.130, K = 3: 2.104–2.109, K = 4: 2.089, K = 6: 2.072–2.076, K = 8: 2.065. I
  predicted 0.01–0.03 nats, and K = 4 gives 0.10. There's no plateau by K = 8, which
  suggests continuous heterogeneity (a random-coefficients logit) more than a few discrete
  types. Seeds agree to within 0.005 nats.
- **Rating as a mix of shared styles.** The styles-only mixture (weights shared by all
  bands; rating only changes π) is as good as the hybrid (K = 4: 2.091 vs 2.089). For
  comparison, giving each band its own weights without a mixture gains only 0.007 nats over
  a single rating-blind model (TPx 2.190 vs 2.197).
- **Interpretation (styles-only K = 4).** Matched-class weight correlation across seeds is 0.90.
  - Class 0, "careful": the strongest weights on material and hanging pieces (SEE +5.0,
    hanging −4.4), restricts the opponent's mobility. Most accurate on its own (top-1 0.36).
  - Class 1, "diffuse": small weights everywhere (norm 3.7 vs 9–12), move-distribution
    entropy 2.47 nats vs 1.6–1.7 for the others (uniform: 3.31). Loosely guided choice.
  - Class 2, "principled": centre control, rescuing attacked pieces, threats, avoids early
    queen moves and allowing mate.
  - Class 3, "active": advances, threats, rescues; avoids captures.
  - With π free per band (no ordering imposed), the diffuse share falls monotonically from
    0.20 (1000–1199) to 0.06 (2200–2399), and the careful share rises from 0.36 to 0.48.
    Stronger players have fewer loose moves and more careful ones, which is a cleaner
    statement of skill than any single weight.
  - Responsibilities do not vary with clock time (all positions have ≥ 30 s by
    construction), phase, or tactical vs quiet. The class is a property of the decision,
    not an obvious situational variable.
- **H5: not supported.** There is no useful within-game style persistence.
  - Per-group models (one class per player-game) fit worse per move (2.13–2.15 vs 2.09).
  - Conditioning on the player's other moves makes their predictions *worse* than the prior
    (2.159 vs 2.133). The fixed-style assumption is too strong, so the class posterior is
    overconfident.
  - It is still better than conditioning on a random game of the same band, by
    +0.013 nats [0.007, 0.018].
  - A mixed-membership layer on the per-decision model (θ_g ~ Dirichlet(α π_b), α fitted on
    train by leave-one-out) chooses α = 40 against about 4 other moves per game, so it is
    effectively "no persistence". The validation gain is 0.0001 [−0.0004, 0.0002].
  - Caveat: about 5 sampled moves per player-game is a weak signal. The conclusion is
    "none detectable at this sampling", not "none".
- **H6: partly supported.** Interpretable classes (with the caveat that the labels are
  mine) and a clear monotone shift of the mix with rating. They are not the
  "materialist vs positional" split I guessed, and the most rating-sensitive class is a
  diffuse "loose move" mode.
- Per-decision LOO numbers in `grid.csv` (2.3–2.5) are not meaningful. Multiplying
  per-decision likelihoods as if the class were shared is exactly the misspecification
  shown above. They are kept in the table for completeness.

## 2026-12-15: Underpromotion fix tested (validation)

- `check_underpromotion.py`: TPx refitted with an extra `underpromotes` indicator,
  derived from the move string. Validation NLL 2.1896 → 2.1861 overall. On the 117
  promotion positions: 2.534 → 1.878. The model's top move is an underpromotion in 43 → 0
  of 117 positions.
- Not propagated to the reported models (M2–M6 and the demo still use 34 features). The
  test split has been used, and the gain is small and confined to 0.4% of positions. It is
  the first item for a v2 feature set.

## 2026-12-16: M9 design (lookahead), written before fitting

- Prompt: playing the demo, a 1200 player beat the 2200 bot. The bot samples one move at a
  time from a model with no lookahead, so it cannot represent the calculation that separates
  ratings, and small per-move blunder probabilities add up over a game.
- First idea: score lines by material only. Rejected (the user's objection): it would
  graft a second, incoherent target onto the choice model.
- Chosen design (design.md §3.4): split features into move habits ψ and position features
  φ, so the logit is r·ψ + V(position after the move). Lookahead then evaluates V further
  down the tree with the same weights, and depth becomes a model parameter fitted by
  maximum likelihood. Hypotheses S1, H7–H9 are in the design doc.
- Cost check: full-width depth-1 expansion takes about 0.4 s per position (about 960 reply
  positions, 0.43 ms each, mostly SEE and mate-in-1 scans). A 28k/7k subsample takes about
  30 minutes on 8 cores. Fitting on all 225k training positions would need about 26 GB
  for the reply features, so M9 uses a subsample and compares models on it.

## 2026-12-16: M9 results (validation subsample)

Setup: 28,000 train positions (4,000 per band) with 29.2M reply positions, and 7,000
validation positions (1,000 per band). Weights per band, L2 = 1e-4. `results/m9/summary.md`.

| Model | Validation NLL | Top-1 |
| --- | --- | --- |
| v1 (34 features, per band, same positions) | 2.2344 | 34.6% |
| d0 (habits + evaluator, no lookahead) | 2.2443 | 35.0% |
| d1 (one reply, softmin) | 2.2221 | 35.9% |
| mixscale (control: d0 mixed with a rescaled d0) | 2.2149 | 35.1% |
| mix (d0 and d1 mixed, shared evaluator) | 2.1712 | 36.2% |

- **S1 passes.** d0 is 0.010 [0.003, 0.017] nats worse than v1. Collapsing `see_gain`,
  `hangs_value` and `escapes` into material plus `swing` costs a little, within the
  pre-set 0.02.
- **H7 supported.** d1 beats d0 by 0.022 [0.008, 0.038].
- **H8 half supported.** The d1 − d0 gain rises with rating: about zero or negative for
  1000–1400 (−0.014, +0.007, −0.017) and +0.03 to +0.05 from 1600 up; the slope is
  +0.012 per band [0.005, 0.020]. The depth-1 *share* in `mix` does not rise: it is flat at
  0.51–0.60. Stronger players are not "more often" deep. The depth-1 component describes
  their choices better when it is used.
- **A control I added after seeing the mix result.** In M7 any two-component mixture
  gained about 0.1 nats, largely by pairing a sharp and a loose component. So `mix`
  might gain without lookahead mattering. `mixscale` has the same parameter count, but
  its second component is d0 with its utilities multiplied by κ_b. It gains 0.029 over
  d0. Its loose component (κ ≈ 0.13–0.24) shrinks with rating (14% → 3%, except 2200 at
  9%), reproducing M7's diffuse style. `mix` beats `mixscale` by 0.044 [0.032, 0.056]. That
  advantage also rises with rating: −0.019 at 1000, +0.08 to +0.09 at 2000–2200. The control
  was not pre-registered; it is reported as a robustness check.
- **Where the gain is (exploratory).** In tactical positions, lookahead *hurts* for
  1000–1599 (d1 − d0 = −0.035 [−0.069, −0.001]) and helps for 1600–2399 (+0.037
  [−0.001, +0.070]). The largest gain is strong players in middlegames (+0.073). There is
  none in openings, which fits memorised play. Low-rated players in sharp positions are
  better described by a model that does not look at the reply.
- **H9 (descriptive).** `material` gains weight with lookahead (3.34 → 4.13 standardised;
  4.71 in mix), while `swing` barely moves (3.35 → 3.47). The static capture estimate
  matters relatively less once the reply is played out, as predicted. The meanings of
  `swing` differ between depths, so this stays descriptive.
- The opponent temperature τ is about 0.5 in standardised value units in every band. The
  model expects a fairly, but not perfectly, accurate reply.

## 2026-12-16: Why the 2200 bot loses to a 1200: blunder rates

- `analyze_m9_blunders.py`: on the 7,000 validation positions with Stockfish scores for
  every legal move, compare the share of human moves that lose ≥ 300 cp with the
  probability mass each model puts on such moves (the rate for a bot sampling from it).
- Humans: 11.0% at 1000 falling steadily to 2.0% at 2200. Every model: 12–17%, nearly
  flat across ratings. The 2200 bot blunders about seven times as often as a 2200 human.
  At 2200, d1 cuts the rate from 14.1% to 11.7%; mix is at 10.9–14.7% across bands.
  One reply of lookahead is not enough.
- So the models are well calibrated in aggregate (ECE 0.004 for v2), but badly
  calibrated *by move quality*. They cannot tell which unclear moves lose material
  two or more moves later, so they spread probability over them. Aggregate calibration
  hid this. It is the clearest single explanation of the user's game: the bot has a
  2200's preferences and a 1000's blunder rate.
- The NLL comparison replicates on this second validation sample: mix is best in every
  band, and d1 beats d0 at 1600 and above (most at 2200) but not at 1000 or 1400.

## 2026-12-16: Blunders are deep; M10 design

- Diagnosis (on the Stockfish-scored validation positions): for each move that loses
  ≥ 300 cp at depth 10, can our own features see the loss? "After the move" means static
  material plus swing drops by ≥ 2.5 pawns. "After the reply" means the worst reply does.
  - At 2200, d1 puts 11.7% on blunders: 1.2% visible after the move, 0.1% after the reply,
    and 10.4% deeper. The pattern is the same at every band.
  - Humans' deeper blunders fall from 7.9% (1000) to 1.7% (2200).
  - About 14 of the roughly 31 legal moves in a position are blunders by this definition.
  So better weights cannot fix the bot. It needs calculation deeper than one reply.
- Design (design.md §3.5, H10–H13 written before fitting): add the verdict of a depth-k
  search (Stockfish depth k: pawns lost vs best, and a ≥ 3 pawn indicator) as features,
  with weights per band. The MLE score equations match the model's expected blunder rate
  to the observed one in training, so calibration by move quality is targeted directly.
  Then measure playing strength in games.
- The user asked to push. The push was blocked by the permission classifier, consistent
  with the standing "never push" rule, so commits stay local.

## 2026-12-16: M10 results, calculation features (validation)

Train 10,500 / validation 7,000 Stockfish-scored positions, weights per band
(`results/m10/summary.md`).

| Model | NLL | Top-1 | Gain vs v1 [90%] |
| --- | --- | --- | --- |
| v1 | 2.2488 | 34.2% | – |
| + depth 1 | 2.0941 | 39.0% | 0.155 [0.140, 0.169] |
| + depth 2 | 2.0587 | 39.5% | 0.190 [0.176, 0.205] |
| + depth 4 | 2.0588 | 39.9% | 0.190 [0.173, 0.206] |
| + depth 6 | 2.0561 | 40.3% | 0.193 [0.176, 0.208] |
| + depth 10 | 2.0542 | 40.4% | 0.195 [0.179, 0.213] |

- **H10 partly supported.** Every depth helps a lot, but the gain saturates at depth 2.
- **Depth 10 vs depth 2 by band** (exploratory): about zero or negative for 1000–1200
  (−0.013, −0.020) and largest at 2200 (+0.049 [−0.007, 0.102]). The trend is suggestive;
  no single band is significant.
- **H11 mostly supported.** Aversion per pawn lost rises with rating at every depth, from
  about 0.4 at 1000 to 0.9–1.3 at 2200, with a jump between 1400 and 1600. The depth-1
  weight levels off above 1800 (0.79 → 0.89) while depth ≥ 2 keeps rising (to 1.24–1.34).
  The 2200/1000 ratio is 2.2 at depth 1 and 3.0–3.6 at depth ≥ 2. Strong players act on
  what a deeper search shows.
- **H12 mostly supported.** Expected blunder rate of a depth-10 bot vs humans: 2200 2.8%
  vs 2.0%, 2000 3.2% vs 3.4%, 1600 4.4% vs 5.8%; within 1.5 points in five of seven
  bands. It fails at 1000 (9.1% vs 11.0%) and 1200 (6.0% vs 7.6%), where the bot is now
  *too careful*. The feature and the blunder label both come from depth 10, so in-sample
  matching is by construction. The validation numbers are the real test.
- Caveat on interpretability. The calculation module is a black-box engine. What stays
  interpretable is its *role*: a named feature ("loses N pawns against best play"), a
  per-band weight, and a refutation line that can be shown. The principle features keep
  their meaning.

## 2026-12-16: M10 results, playing strength (games)

- First pilot: v1 at 2200 lost 4 of 4 to Stockfish UCI_Elo 1320 (its minimum). With
  anchors only, the weak bots cannot be rated. Changed the design before the main run:
  every bot also plays every other bot, and ratings come from a joint Bradley–Terry fit
  with the Stockfish anchors fixed (tested on a synthetic chain).
- 1,080 games (`results/m10/elo.md`). Elo on the nominal Stockfish scale:
  - v1: 884 / 1037 / 898 for the 1000 / 1600 / 2200 bands. Flat: the label does not matter.
  - depth 1: 1007 / 1118 / 1224. Depth 2: 1047 / 1294 / 1484. Depth 4: 1118 / 1379 / 1469.
    Depth 10: 1076 / 1411 / 1558.
- **H13 supported.** The interaction is the interesting part: depth 1 → 10 is worth
  about +70 Elo with 1000 weights and +330 with 2200 weights.
- Per-move quality of the depth-10 bot is close to human (2200: 13.2% of moves lose ≥ 1
  pawn vs 11.2%; 45 vs 41 cp mean loss), yet it rates about 1560 nominal. I cannot
  separate the rating-scale offset (Lichess vs engine-calibrated Elo; 0.1 s anchors) from
  clustering of human errors that a per-move model ignores. Human anchors would settle it.
- Decided *not* to put the calculation bots in the browser demo yet. It needs a WASM
  Stockfish whose scores match Stockfish 19's (the weights were fitted on those), plus GPL
  attribution. That is a decision for the user.

## 2026-12-19: Feature review, drop-one ablation (validation)

- Prompted by the user's review of the features. TPx (band × phase MLE, L2 = 1e-4) refitted
  without one feature at a time; the cost is the rise in validation NLL, with a 90% game bootstrap.
  One-off analysis; the script was not added to the repo.

| Dropped feature | Validation NLL cost |
| --- | --- |
| `threat_value` | +0.0294 [0.0268, 0.0322] |
| `mobility` | +0.0240 [0.0219, 0.0261] |
| `opp_mobility` | +0.0026 [0.0019, 0.0033] |
| `king_exposure` | +0.0022 [0.0016, 0.0029] |
| `king_pressure` | +0.0018 [0.0010, 0.0026] |
| `simplify_when_ahead` | +0.0018 [0.0011, 0.0025] |
| `king_activity` | +0.0012 [0.0006, 0.0018] |

- `threat_value` and `mobility` carry real signal. The king-safety features, the material
  interaction and `king_activity` are each worth about 0.001–0.003 nats.
- Concern: does `threat_value` reward hanging material to threaten material? Per pawn
  (middlegame), threat is +0.19 against hanging −0.54 (1000) and −1.18 (2200), so no. Moves
  that hang ≥ 3 pawns while threatening ≥ 3 get 0.81% of model mass vs 1.24% of human moves:
  the model plays them *less* often than humans.
- `king_exposure` is worth only 0.002 nats, yet it is the top driver of 1.5% of rating
  contrasts, rendered as "more drawn to letting enemy pieces bear on the king". That text
  misleads, so for a v2 feature set it should be redefined or dropped.

## 2026-12-22: Maia comparison and Lichess-scale Elo (next-iteration plan, step 1)

- **Maia-1 on our test split** (`scripts/run_maia.py`, `results/maia/summary.md`). Each band
  is scored by the Maia net nearest its centre (capped at 1900), with real game history, one
  node and policy temperature 1. Maia was trained on games up to 2019 and ours are from
  November 2026, so there is no overlap. This is a comparison, not tuning.

| Model (test, n = 26,890) | NLL | Top-1 | Top-3 |
| --- | --- | --- | --- |
| Maia-1, matched nets | 1.509 | 51.7% | 79.7% |
| M7 hybrid mixture, K = 8 | 2.065 | 38.8% | 65.8% |
| HIER_v2 | 2.186 | 36.0% | 63.9% |

  - Gap: 13–16 points of top-1 and 0.56–0.68 nats. On average Maia gives the played move
    about twice the probability (e^0.68 ≈ 2).
  - By phase (top-1, Maia vs HIER_v2): opening 51.4% vs 31.3%, middlegame 51.3% vs 38.1%,
    endgame 55.8% vs 42.6%. The gap is largest in openings, where Maia can memorise
    rating-typical theory.
  - Maia-1 matches best near its own rating, and tops out at 1900, which weakens it for the
    2200 band.
- **Bot Elo anchored on Maia's Lichess bots** (`scripts/play_maia.py`, `results/maia/elo.md`).
  540 new games: every M10 bot and Stockfish level against the 1100, 1500 and 1900 nets.
  These are refitted jointly with the 1,080 M10 games, with the nets fixed at the Lichess
  rapid ratings of maia1, maia5 and maia9 (1533, 1617, 1727, fetched 2026-12-22).
  - Stockfish's nominal levels at 0.1 s per move on the Lichess rapid scale: 1320 → 1465,
    1600 → 1747, 2000 → 1995. M10's Elos were therefore about 150 too low at the bottom
    and about right at the top.
  - Lichess rapid Elo of the bots: v1 1060–1210 at every band. calc_10: 1000 → 1267,
    1600 → 1585, 2200 → 1693. So the bots are still compressed: too strong for the 1000
    band and about 600 too weak for the 2200 band.
  - Caveats: the anchors span only 1533–1727, so the bots' ratings outside that range are
    extrapolated. Maia's bots are rated against humans who chose to play them, and we
    assume they play the one-node top policy move.

## 2026-12-23: v3 data, phase cells, feature and data lift (next-iteration plan, steps 1–6)

- **Top-move Elo** (`scripts/play_maia.py play-top|rate-top`, `results/maia/top.md`). 1,800
  games: every M10 bot plays each Maia-1 net from 10 openings (first 8 plies of random training
  games) × 2 colours, once sampling and once playing its top move. These are fitted jointly
  with the M10 games, and Maia is anchored at its Lichess rapid ratings. lc0 now gets
  `ucinewgame` per game; before this it carried state across games, but refitting with the
  540 games from 2026-12-22 moves nothing by more than about 20 points.
  - Top-move play adds +177 to +423 Elo for every bot, so "sampling bot vs Maia" understated
    the model by 200–400 points.
  - v1 top-move bots: 1365 / 1410 / 1393 for the 1000 / 1600 / 2200 bands, still flat across
    bands. calc_10 top-move: 1718 / 1916 / 1927. calc_2 and above beat all three Maia nets
    with top-move play.
- **New data** (`scripts/collect_v3.py`, `scripts/build_v3.py`, `data/v3/`). Lichess
  November 2026, 95M games scanned, 10+0 and 10+5 only, both players in the same band.
  - Players are split 80/10/10 by a hash of the username. A game is test if either player is
    test, else val if either is val; val/test positions are moves by val/test players only.
  - Per band: 15,000 train, 2,000 val and 2,000 test games, 4 positions per game, with
    endgames oversampled ×10. `w` reweights to the natural phase mix, about 0.65 for
    endgames and 1.2 for middlegames.
  - 532k positions in all (train 420k, val 56k, test 56k); 19% endgames; 17% in book.
  - Opening popularity tables come from the first 16 plies of 9.7M train-only games, with
    leave-one-out for training positions.
- **Phase cells** (`scripts/run_v3.py phase`; dnll vs three cells, 90% game-clustered
  interval):

| Data, features | none (1 cell) | six cells |
| --- | --- | --- |
| old data, v2 features (`phase_old_v2.md`) | +0.048 [0.044, 0.051] | −0.0058 [−0.0073, −0.0040] |
| new data, v3 features (`phase_new_v3.md`) | +0.029 [0.027, 0.030] | −0.0080 [−0.0090, −0.0070] |

  Six cells (opening, middlegame with/without queens, queen/rook/minor-piece endgames) win
  on both datasets. The gain is in middlegames (2.151 → 2.140) and endgames (1.764 → 1.748).
  The smallest training cell is end_queen with 5,191 positions; pooling handles it.
- **Feature lift** (`run_v3.py compare`, six cells, new validation, dnll vs v2):

| Set | Features | NLL | Top-1 | Top-3 | dnll |
| --- | --- | --- | --- | --- | --- |
| v2 (move-model features) | 34 | 2.151 | 36.6% | 65.0% | — |
| v3base (evaluator depth-0 features) | 35 | 2.165 | 36.6% | 64.6% | +0.014 [0.011, 0.016] |
| v3 (v3base + 12 new) | 47 | 2.045 | 40.2% | 67.6% | −0.106 [−0.111, −0.102] |

  - The evaluator's wording alone is slightly worse than v2's (+0.014), as on the old data
    (+0.013).
  - The 12 new features give −0.12 over v3base. Most of it is in openings (2.325 → 1.978);
    the middlegame gain is 0.025 and the endgame gain 0.026. On the old data the lift was −0.088.
  - Against Maia (test, not comparable until the test run): top-1 is now 40% vs 52%.
- **Data lift** (`run_v3.py datalift`; the same features fitted on the old 225k training
  positions vs the new 420k, both scored on the new validation set):
  - v2: −0.0017 [−0.0025, −0.0009]. v3: −0.0062 [−0.0073, −0.0052].
  - Nearly doubling the data and adding endgames is worth under 0.01 nats, against 0.12 for
    features. The model is limited by what it can express, not by data. This is the main
    input to the latent-style discussion.
  - Caveat: the old v3 fit's popularity weights were learned with tables from the old games
    but are scored with the new tables.
- **Counter-intuitive weights** (v3, six cells, posterior means on standardised features;
  "cells" = band × phase cells whose 90% interval excludes 0, of 42):
  - `m_underpromotes`: negative in 34 cells, so the v2 bug (underpromotion favoured) is gone.
  - `s_isolated`: negative in 39. `s_doubled`: negative in 25, positive in 9. It is positive
    only in middlegames (+0.04 to +0.09), where doubling usually comes from a recapture
    towards the centre.
  - `s_king_exposure` (enemy attacks on own king zone): positive in 32. It is about 0 in
    middlegames with queens and +0.26 to +0.52 in endgames, where it measures an active
    king, overlapping `king_centre_end`. The explanation text "lets enemy pieces bear on
    the king" misleads, so restrict it to queens-on positions or rename it.
  - `s_bad_bishop`: positive in endgames (+0.19 to +0.33). The sign is coded correctly, but the
    count isn't divided by the number of pawns and is zero without a bishop, so it mostly
    measures keeping a bishop and pawns. Redefine as a fraction or drop it.
- **Ablation** (`run_v3.py ablate`, 400 SVI steps per fit, six cells; dnll = cost of dropping,
  positive = the feature helps; `ablate_old.md`, `ablate_new.md`):

| Dropped | Old data | New data |
| --- | --- | --- |
| popularity (both) | 0.070 | 0.090 [0.087, 0.093] |
| `pop_band` alone | 0.014 | 0.034 |
| `pop_strong` alone | 0.000 | 0.0005 |
| reactive (`responds_last`, `is_recapture`) | 0.016 | 0.018 |
| `responds_last` alone | 0.008 | 0.009 |
| mobility (own, opponent) | 0.021 | 0.015 |
| king safety (shield, exposure, pressure) | 0.007 | 0.008 |
| `knight_rim` | 0.010 | 0.006 |
| minor pieces (pair, B vs N, bad bishop, outposts) | 0.003 | 0.004 |
| `outposts` | 0.003 | 0.003 |
| `king_pawn_dist_end` | 0.002 | 0.002 |
| `king_exposure` | 0.0015 | 0.002 |
| `pins` | 0.001 | 0.002 |
| `rook_seventh`, `bishop_pair`, `doubled`, `underpromotes` | 0.0005–0.001 | 0.0007–0.001 |
| `creates_fork` | 0.000 | 0.0005 |
| `bishop_vs_knight`, `bad_bishop` | 0.000 | 0.000 |

  - The two datasets agree. `pop_band` carries the popularity gain once `pop_strong` is gone;
    `pop_strong` alone adds nothing on top of `pop_band`.
  - Candidates to cut: `bishop_vs_knight` and `bad_bishop`, which add nothing.
    `creates_fork` and `pop_strong` add ≤ 0.0005. `creates_fork` is near zero because
    `swing`/`threat` already price tactics.
  - Pruning is left for the latent-style discussion. Nothing has been dropped, and the test
    set is untouched.
- **v3 vs depth-10 calculation on the same positions** (`scripts/compare_calc_v3.py`,
  `results/v3/calc_m10.md`; M10's subsample and recipe, 10.5k train / 7k val):
  - v3 alone is +0.100 over v2. Of that, +0.076 is popularity and only +0.024 comes from
    the other new features.
  - Depth-10 calculation is +0.195 on v2 and +0.169 on v3, so the two are mostly additive.
  - v3 + calc_10: NLL 1.980, top-1 43.0%, against M10's v2 + calc_10 at 2.054 and 40.4%.
  - Calculation wins in middlegames (2.17 → 1.97) and endgames. Popularity wins in openings.
  - Outside the opening, the new principle features add little (middlegame 2.197 → 2.176).

## 2026-12-24: feature pruning round 2

Reasoning and full results: `docs/feature-decisions.md`. Code: `v3features.REDEFINED_*`,
`scripts/add_v3r.py` (adds the new columns in place) and `run_v3.py drivers`.

- **Dropped:** `bad_bishop` and `creates_fork`.
- **Redefined:**
  - `pop_strong` → `pop_gap`
  - `bishop_vs_knight` → `minor_balance` × openness (central locks, pawn count)
  - `rook_seventh` → `rook_seventh_active`
  - `king_exposure` → `king_exposure_q` (queens on only)
- **Result:** v3r is +0.002 worse than v3, all in endgames, because gating `king_exposure`
  removed an endgame king-activity signal.
  - The minor-piece/openness features add nothing (0.0002 as a group).
  - `pop_gap` takes credit from `pop_band` much less often than `pop_strong` did
    (top-3 in 0.7% vs 2.9% of positions).
  - The `pop_band` opening weight rises with rating, from 1.72 to 2.64.
- **Final candidate v3f** (44 features): v3r without the minor-piece/openness features and with
  `king_engaged_end` (enemy attacks on our king zone, endgames only) in place of
  `king_exposure_q`.
  - Versus v3: +0.0007 [0.0003, 0.0012], a tie with 3 fewer features; the endgame is
    recovered.
  - `king_engaged_end` costs 0.0017 to remove and is a top-3 reason in 4.8% of positions.
  - Frozen as the feature set (`docs/feature-decisions.md`).

## 2026-12-24: our own search, variant A vs Stockfish (C)

Design: `docs/design.md` §3.6–3.7. Code: `src/ecp/search.py`, `scripts/own_search.py`,
`scripts/compare_search.py`. Results: `results/v3/search_A.md`. M10 subsample, validation NLL,
each model = v3f + (pawns lost vs best at depth k, blunder flag).

- **A (material-only search) recovers little of Stockfish's gain.** Gain over v3f: A d1 +0.019,
  d2 +0.039, d3 +0.045; Stockfish d1 +0.137, d2 +0.169, d10 +0.169.
  - A recovers 14% of Stockfish's gain at depth 1, 23% at 2, 28% at depth 3 (vs SF d4).
  - **H14 rejected** (expected at least half at depth 1).
  - **H15 holds:** A grows d1 → d2 (+0.020) and barely d2 → d3 (+0.006). Stockfish is flat
    after depth 2 (d2 1.978, d10 1.977).
  - **H16 holds broadly:** aversion per pawn lost rises from about −0.3 (1000) to −1.2 (2200),
    noisy in the 1200–1800 bands.
- **Reading:** Stockfish's gain is mostly its evaluation, not its depth. Depth 1 already gives
  80% of depth 10's gain, and a deeper material-only search does not close the gap. Stockfish's
  "loss" encodes positional judgement that v3f's depth-0 principles do not fully capture.
  This is the case for B: leaves scored with our own principles rather than material.
- A at depth 3 got worse in endgames than depth 2 (1.849 vs 1.799), the one non-monotone cell.
- Cost: A d3 took 2.4 h for 17.5k positions with 7 workers.
- B search fixed before running: A's quiescence exploded on capture–check chains (~700 nodes per
  leaf, 15 s per position at depth 1). B uses the lean `search.resolve_pv` (≤ 6 plies, evasions only
  in the first 2), about 10× faster; A keeps its original quiescence.

## 2026-12-25: variant B at depths 1 and 2, the two-stage check, and the Rust search core

Design: `docs/design.md` §3.7–3.8. Code: `src/ecp/search_b.py`, `scripts/b_search.py`,
`scripts/fit_b.py`, `rust/ecp_core`. Results: `results/v3/search_B.md`, `m9_twostage.md`,
`rust_parity.md`, `rust_parity_full.md`. M10 subsample, validation NLL, gain over v3f (2.1467).

- **B beats A clearly, and depth 2 adds over depth 1.**

  | Model | Gain over v3f [90%] |
  |:--|:--|
  | A d1 / d2 / d3 | +0.019 / +0.039 / +0.045 |
  | B d1 full width, additive / mixture | +0.061 / +0.097 [0.086, 0.108] |
  | B d1 candidates, additive / mixture | +0.064 / +0.088 |
  | B d2 candidates, additive / mixture | +0.083 / +0.109 [0.098, 0.121] |
  | B d1 + d2 candidates, mixture (π_0, π_1, π_2) | +0.113 [0.102, 0.125] |
  | Stockfish d1 / d2 / d10 | +0.137 / +0.169 / +0.169 |

  - **H17 holds strongly:** B at depth 1 recovers 57% of Stockfish's best gain (A: 11%).
    B d1 + d2 recovers 67%.
  - The mixture beats the additive form at every depth (by 0.024–0.036).
  - Depth 2 adds +0.021 over depth 1 with candidates (mixture). Full width was worth +0.009
    at depth 1, so a full-width depth 2 would probably add a little more.
- **H19 holds** (d1 + d2 mixture): π_0, the share playing on habit alone, falls from 0.58 (1000)
  to 0.25 (2200); π_2 rises from 0.32 to 0.54. π_1 stays small (0.10–0.21): with depth 2 in
  the mixture, the depth-1 component carries little. Both trends are noisy in the middle bands
  (π_2 = 0.50 at 1600; π_0 = 0.49 at 1800).
  - In the depth-1-only mixture, π_1 rises from 0.42 to 0.77.
- **H18 not supported:** τ_b has no clear trend with rating at any depth (0.6–1.4 in the mixtures).
- **H21 mixed:** candidates cost 0.009 nats for the mixture (limit 0.005) and nothing for the
  additive form. Depth 2 used candidates anyway; the cost is small next to depth 2's gain.
- **H20 holds narrowly (M9 data):** two-stage loses 0.019 nats against the joint fit for the
  mixture (joint +0.073, two-stage +0.055 over d0; limit 0.02). For pure depth 1 it loses 0.065
  (joint +0.022, two-stage −0.043). The two-stage mixture's τ collapses to 0.07, almost a hard
  min.
  - Dropping swing, threat and mate_threat at M9's unresolved leaves is much worse (mixture
    +0.018, depth 1 −0.32): without line resolution, the proxies are the only tactical signal.
    B resolves captures at its leaves first, so this does not carry over, but it shows the
    resolution matters.
  - So a joint fit of the evaluator could add about 0.02 to B.
- **Rust search core** (`rust/ecp_core`, §3.8): a line-by-line port of python-chess move
  generation, φ̃, ψ, `resolve_pv`, candidate selection and `b_values`, with move order and numpy's
  argsort tie-breaking reproduced exactly.
  - Parity: 3,017 positions (edge cases, validation FENs, random-play positions) match at every
    level (moves, features, resolve, candidates, b_values); largest differences 4e-16 (φ̃) and
    2e-14 (leaf values).
  - Full subsample output identical to Python for d1full (18.2M leaves), d1cand and d2cand
    (4.8M leaves each): 0 mismatching rows, largest difference exactly 0. Refitting on the Rust
    output gives the same NLLs and parameters.
  - Speed (8 threads): d1 full width 37 s, d1 candidates 11 s, d2 candidates 45 s for 17.5k
    positions. Python took 9,020 s for d2 candidates: about 200× faster.
- **Next:** the joint fit is now feasible (resolved lines depend only on material, so leaf
  features can be stored once and the evaluator refitted without searching again), as are
  full-width depth 2 and the full data set.

## 2026-12-25: controls for the B mixture

`scripts/fit_controls.py`, `results/v3/search_controls.md`. Same subsample and recipe as
`search_B.md`; every model is a mixture, gains over v3f, 90% intervals resampling games.

| Model (mixture) | Depth 1 | Depth 2 | Depth 3 | Depth 4 | Depth 6 | Depth 10 |
|:--|--:|--:|--:|--:|--:|--:|
| Shape only (v3f + flattened copies) | +0.022 (2 comp.), +0.026 (3 comp.) | | | | | |
| A, material search | +0.065 | +0.082 | +0.095 | | | |
| B, principles (d1 full, d2 cand.) | +0.097 | +0.109 | | | | |
| B, d1 + d2 candidates | | +0.113 | | | | |
| Stockfish | +0.180 | +0.199 | | +0.201 | +0.206 | +0.218 |

- **The shape effect is small:** a mixture with no lookahead gains +0.022–0.026. B beats it
  by 0.075 [0.064, 0.086] at depth 1 and 0.087 at depth 2 (d1 + d2 vs the 3-component control).
  Most of B's gain is lookahead.
- **Correction to the entry above: most of B's lead over A was the model form.** A was only
  fitted additively (+0.019 at depth 1). Fitted as a mixture, A gains +0.065 at depth 1 and
  +0.095 at depth 3.
  - At equal depth B still wins: by 0.032 [0.020, 0.043] at depth 1 and 0.027 [0.017, 0.039]
    at depth 2. H17 holds, but the advantage of principles over material is about 0.03, not 0.08.
  - B at depth 1 ties A at depth 3 (+0.002 [−0.010, 0.014]); B d1 + d2 beats A d3 by 0.018
    [0.007, 0.029].
- **The comparison with Stockfish is fairer now, and lower:** B d1 + d2 reaches 52% of
  Stockfish's depth-10 mixture (+0.218), not "67% of Stockfish's best". As mixtures, Stockfish
  beats B by 0.086–0.090 at depth 2.
- **As a mixture, Stockfish keeps gaining with depth:** d2 → d10 +0.019 [0.005, 0.033]. The
  depth-2 plateau seen additively was partly the additive form. This supports looking deeper
  with our own search too.
- **Reading:** the gap to Stockfish is mainly evaluation: at depth 1, Stockfish's mixture beats
  B's by 0.083. Better leaf evaluation is the bigger lever, which is why the joint fit now comes
  before the depth ladder (`docs/plan-next.md`).

## 2026-12-25: depth 2 at full width (step 2): candidates fall short

`scripts/b_search.py --engine rust --modes d2full`, `scripts/fit_b.py ... --mixture-only --out _d2full`,
`results/v3/search_B_d2full.md`. Mixtures, gain over v3f on the M10 subsample.

| Mixture | Candidates (k = 6) | Full width | Gap |
|:--|--:|--:|--:|
| Depth 1 | +0.088 | +0.097 | 0.009 |
| Depth 2 | +0.109 | +0.134 [0.123, 0.147] | 0.026 |
| Depths 1 + 2 | +0.113 | +0.137 [0.123, 0.150] | 0.024 |

- **The pre-set bar fails:** at depth 2 the candidate gap is 0.026 (limit 0.01). Pruning both the
  opponent's replies and our follow-ups to forcing + 6 quiet moves loses too much. Candidates
  are not a fair stand-in for full width beyond depth 1, so the depth ladder by candidates
  (step 4) needs rethinking.
- Full width at depth 2 adds +0.037 over depth 1 (mixtures), against +0.021 with candidates. Most
  of the gain is in middlegames (NLL 2.037 → 1.993). With depth 2 in the mixture, adding the
  depth-1 component gains little (+0.002).
- B d1 + d2 full width reaches 63% of Stockfish's depth-10 mixture (+0.218).
- Cost: 651 s in Rust (8 threads) for 17.5k positions, 18.2M leaves (each the best of our
  follow-ups).
- **A crash, and why the output is trusted:** the first full-width run aborted (SIGABRT, the macOS
  allocator detected heap corruption inside the Rust search's allocations; the crate has no
  `unsafe` code, and the machine was also running a long Python check and a Rust compile). The
  rerun, in chunks of 1,000 positions, completed. Checks: v0 and leaf counts equal the depth-1
  file; 2,000 positions rerun bit-identical; 15 random positions equal Python exactly; 40 other
  positions matched Python before the run (max difference 7e-15).

## 2026-12-25: joint fit with tied weights (step 3)

`scripts/fit_joint.py --sets d1full d1d2full --rounds 5 --threads 8`, `results/v3/search_joint.md`
(design §3.9). New: `b_leaf_phi` in Python and Rust (leaf φ̃ instead of leaf values, so leaf
values are linear in v); Rust matches Python to 4e-16 on 582 positions. M10 subsample, mixtures,
validation NLL and gain over v3f (2.1467).

| Model | Depth 1 full | Depths 1 + 2 full |
|:--|--:|--:|
| 1 current B (frozen full-data evaluator, phase cells) | 2.0499 (+0.097) | 2.0100 (+0.137) |
| 2 tied two-stage (v frozen at the subsample's v3f fit) | 2.0559 (+0.091) | 2.0226 (+0.124) |
| 3 joint (r, p, v, τ, π together, β = 1) | 2.0520 (+0.095) | 2.0137 (+0.133) |
| 4 joint, free β | 2.0538 (+0.093) | 2.0131 (+0.134) |

Paired, joint minus tied two-stage: +0.004 [−0.003, 0.009] at depth 1, +0.009 [0.002, 0.016] at
depths 1 + 2. Joint minus current B: −0.002 [−0.010, 0.004] and −0.004 [−0.011, 0.004].

- **H22 fails** as pre-set (joint beats tied two-stage by more than 0.01): +0.004 and +0.009. At
  depth 2 the gain is real but under the bar. Fitting the evaluator jointly does not buy much.
- **H23 holds only as a tie:** the joint fit is not significantly worse than current B, but not
  better. Caveat: the comparison is not like for like. Current B's evaluator was fitted on the
  full data with phase cells; the joint fit has 10,500 training positions and per-band weights.
  The fair two-stage baseline (model 2, same data) is the one H22 uses; the joint fit closes
  about 70% of model 2's gap to current B, so more data may matter more than joint fitting.
- **Alternating rounds converge:** joint training NLL 1.9606 → 1.9586 over 4 rounds (stop at
  Δ < 1e-4); free β 1.9561 → 1.9529, with a tiny rise in round 5 (re-search is not guaranteed
  to be monotone). Most of the gain comes in round 1.
- Free β adds nothing (−0.002, +0.001). β is fitted at 0.8–2.8, larger in low bands, with
  correspondingly smaller depth-2 shares: it trades off against τ and π.
- **H24 (descriptive), partly:** the joint fit raises the material weight a lot (+0.74 and +0.99
  standardised, mean over bands), and passed pawns (+0.23, +0.36); king safety only a little
  (shield +0.04/+0.07, pressure +0.05/+0.15). With depth 2, mobility also rises (+0.29). So the
  evaluator looked ahead wants to be more materialist than the depth-0 one, as expected.
- Per the agreed stop rule, this result (joint not clearly better than two-stage) and step 2's
  (candidates fail at depth 2) go to the user before step 4.

## 2026-12-25: better candidate selection at depth 2 (design §3.10)

`scripts/b_search.py --engine rust --parity 20 --modes d2_r<sel>_f<sel> ...`, `scripts/fit_b.py --out _sel/_sel2`,
`scripts/compare_sel.py`, `scripts/diag_sel.py`; `results/v3/search_sel.md`, `results/v3/search_sel_diag.md`.
Selections for the opponent's replies (r) and our follow-ups (f) set separately, in Python and
Rust (every mode matched Python exactly on 20 real positions). Mixture of depth 0 and depth 2,
gap to full width (2.0124) on the validation half, bar 0.01.

| Mode | Replies | Follow-ups | Gap [90%] | Rust s |
|:--|:--|:--|--:|--:|
| d2full | all | all | 0 | 651 |
| **F3** d2_rd6c_ff | danger 6, calibrated reductions | all | **0.004** [0.002, 0.007] | 181 |
| **F2** d2_rd6_ff | danger 6 | all | **0.006** [0.002, 0.010] | 163 |
| F1 d2_rf_fv6 | all | value 6 | 0.013 [0.007, 0.018] | 264 |
| F4 d2_rd6c_fv6 | danger 6, calibrated | value 6 | 0.018 | 92 |
| E1 d2_rf_fh6 | all | habit 6 | 0.019 | 172 |
| E2 d2_rh6_ff | habit 6 | all | 0.023 | 146 |
| E3 d2_rp6_fp6 | policy 6 | policy 6 | 0.025 | 70 |
| E4 d2_rh6r_fh6 | habit 6, reductions | habit 6 | 0.025 | 55 |
| F5 d2_rd6c_fv3 | danger 6, calibrated | value 3 | 0.025 | 80 |
| E5 d2_rh12_fh12 | habit 12 | habit 12 | 0.025 | 115 |
| d2cand | habit 6 | habit 6 | 0.026 | |

All selections keep every forcing move (captures, promotions, checks).

- **Round 1 (habit-based variants) failed everywhere.** Policy ranking, plain reductions and
  doubling k each moved the gap by at most 0.001. H25 holds only nominally (opponent side 0.023
  vs our side 0.019, intervals overlap); H26 and H27 fail.
- **The diagnostic** (400 positions, every move searched) found why. Habits rank our best quiet
  follow-up near the middle (median 17 of 29; top 6 in 18% of cases), while the static value
  after the move ranks it first (top 6: 83%). For the opponent, ranking quiet replies by their
  depth-1 value captures 71% of the softmin weight (habit: 54%). Depth-1 values track depth-2
  values (r = 0.93 within a root move) but sit 0.65 lower, so plain reductions made the reduced
  replies look too good for the opponent and dominate the softmin.
- **Round 2: the opponent's side is solved.** Ranking replies by danger passes the bar (F2, 0.006),
  and calibrated reductions (unsearched replies at depth 1 + the searched replies' mean
  depth-2 − depth-1 shift, no fitted parameter) do better (F3, 0.004). H29 holds.
- **Our side is not.** Value ordering finds the same best follow-up for 90% of replies (habit: 61%),
  yet still costs 0.013 (H28 fails), and combined with the opponent-side fix 0.018 (H30 fails).
  Three follow-ups instead of six: 0.025. So the hard max over our follow-ups is sensitive to the
  last 10% of misses; the full-width max carries information that pruning loses. Our own moves
  seem to need full width (or a much wider net) at depth 2.
- **Best selection: F3, d2_rd6c_ff**, 0.004 off full width at 28% of its time (181 s vs 651 s on
  17.5k positions, 8 threads). The saving is on the opponent's plies only; our plies stay full.

## 2026-12-25: round 3 of candidate selection, and the rule for the depth ladder

`results/v3/search_sel.md` (all rounds). Our follow-ups by static value with K = 12:

| Mode | Replies | Follow-ups | Gap [90%] | Rust s |
|:--|:--|:--|--:|--:|
| F6 d2_rf_fv12 | all | value 12 | 0.005 [0.001, 0.010] | 357 |
| **F7 d2_rd6c_fv12** | danger 6, calibrated | value 12 | **0.009** [0.005, 0.014] | 133 |
| F4 d2_rd6c_fv6 (round 2) | danger 6, calibrated | value 6 | 0.018 | 92 |

- **H31 holds, narrowly:** F7 passes the bar (0.009 < 0.01), with value-ranked follow-ups finding
  the full max for 95% of replies (F6). Our side needs about 12 quiet follow-ups, not 6.
- **Rule for the ladder: F7** (`rd6c_fv12`), the best fully pruned selection, chosen as agreed
  (the user delegated the choice). Fully pruned so that depth 4 stays feasible.
- The user's framing for the ladder (agreed): candidates probe the depth trend; the 0.01 bar was
  stricter than that question needs. Gains with candidates are a lower bound on full width's;
  a flat curve would be checked with full width on a slice (design §3.11).

**Ladder setup.** `b_values_sel` is now one recursion for any depth (design §3.11), in Python and
Rust. Checks: depths 1 and 2 reproduce the earlier outputs bit for bit (90 cases); Rust equals
Python at depths 3 and 4 on the test positions (small selections) and at depth 3 on 5 real
positions with F7; with F7, depth 1 equals d1full exactly (every reply gets its exact depth-1
value). Timing on random slices (8 threads): depth 3 about 67 min, depth 4 about 7 h for the
17.5k positions.

**A stuck run.** The first depth-3 run finished its first chunk of 1,000 positions in 210 s and
then spent over 2 hours on the second, still busy in search code (stack samples: move generation,
quiescence). The same 1,000 positions took 247 s as one batch in a fresh process, and 1,780 s
one at a time on one thread. With the earlier heap-corruption abort (step 2), this points to a
rare nondeterministic fault in long batch runs, cause unknown (the crate has no `unsafe` code).
Mitigation, not a fix: `b_search.py --isolate` runs every chunk in a fresh process with a
watchdog and retries, and `--verify N` recomputes N random positions alone and requires exact
equality. The isolated path reproduces the depth-2 F7 file bit for bit.

## 2026-12-25: depth ladder with candidates, depths 1–3 (design §3.11)

`b_search.py --isolate --verify 30 --modes d3_rd6c_fv12` (4,275 s, 8 threads; 30 random positions
identical when rerun alone), `fit_b.py --out _ladder3 ... --combine ...`, `report_ladder.py`;
`results/v3/search_ladder3.md`. Selection F7 (`rd6c_fv12`) at every depth; mixtures with depth 0.

| Model | NLL | Gain over v3f | Gain over previous depth |
|:--|--:|--:|--:|
| Depth 1 (= full width) | 2.0499 | +0.097 | |
| Depth 2 | 2.0217 | +0.125 | +0.028 [0.020, 0.036] |
| Depth 3 | 2.0126 | +0.134 | +0.009 [0.004, 0.015] |
| Depths 1 + 2 + 3 in one mixture | **2.0007** | **+0.146** [0.133, 0.158] | +0.012 over depth 3 |
| Full width, depth 2 (reference) | 2.0124 | +0.134 | |

- **H32 fails narrowly:** depth 3 beats depth 2 by 0.009 (bar 0.01), but the gain is clearly above
  zero. Depth still pays, with diminishing returns (0.028, then 0.009). Read as a lower bound
  for full width (§3.11).
- Depth 3 with candidates matches depth 2 at full width (2.0126 vs 2.0124) at about 6.5× its
  time (4,275 s vs 651 s).
- **Mixing depths helps:** the mixture over depths 0–3 beats depth 3 alone by 0.012 [0.008, 0.016],
  the best model so far (+0.146 over v3f; Stockfish's depth-10 mixture: +0.218).
- **H34 (descriptive) supported:** the weight on no lookahead falls with rating (π_0 0.51 at 1000,
  0.12 at 2200), and the depth-3 weight rises (0.16 at 1000, 0.54 at 2200; 1600 is an outlier at
  0.56). Stronger players look like they calculate deeper.
- Depth 4 was started (estimated 7–8 h, chunks of 100 in fresh processes); see the next entry.

## 2026-12-25: depth 4 stopped; the ladder ends at depth 3

The depth-4 run (`d4_rd6c_fv12`) died at 5,100/17,500 positions after 1 h 56 min of search, about
1.4 s per position on 8 threads, so roughly 7 h in all. The cause was the same malloc abort as
before. Three crash reports today (08:24, 13:04, 18:05) all abort inside `ecp_core` while
allocating or freeing (`resolve_pv`, `RawVec::grow`): "pointer being freed was not allocated" and
a nano-zone guard corruption. The crate is safe Rust with owned data across the pyo3 boundary,
so the cause is still unknown. The isolation code had two gaps, both now fixed in `b_search.py`:
- a dead child raised `EOFError` instead of counting as a failed attempt, so nothing retried;
- finished chunks were not saved, so the crash lost all 5,100 positions.

`--isolate` now retries after a child dies, saves each chunk under
`data/v3/search/chunks/<mode>_<n>_<chunk>/` and resumes from them, and sets `MallocNanoZone=0`
in the children (all three aborts went through the nano allocator, so this is a mitigation, not a
diagnosis).

**Decision (with the user): depth 4 is not run, and H33 is not tested.** The ladder already
answers the question it was for: depth pays, with diminishing returns (+0.028, then +0.009 per
ply). Mixing depths 0–3 is the best model (+0.146 over v3f). Depth 4 would take another 7 h
locally, only to show how fast the curve flattens, and it would not change the product: the
browser demo cannot afford depth 4 anyway. Full width at depth 3 or more, or a cloud run, stays an
optional later check, not a blocker. The project moves on to latent states.

## 2026-12-25: full width at depths 3–6 by exact alpha-beta, on the cloud (design §3.12)

The user asked for full-width numbers for the write-up, run on Google Cloud ($300 trial credit),
with the depth-3 candidate ladder kept as the model going forward. Below the first opponent reply
the full-width tree is a plain max/min tree, so `ecp_core.b_values_ab` computes each reply's
value by fail-soft alpha-beta with the window (−∞, ∞). Root moves also run in parallel. This
was not considered when depth 3 at full width was called infeasible (§3.11 ruled alpha-beta out
for the calibrated candidate rule, rightly, but full width was never re-costed with it).

**Checks** (`scripts/check_ab.py`, `data/v3/check_ab.log`; `tests/test_search_rs.py::test_b_values_ab`):
- Alpha-beta == plain full width bit for bit: depth 2 and 3 on 30 real positions × 4 move
  orderings (120/120 each), depth 4 on 4 positions × 4 orderings (16/16). Plain full width at depth 3
  matches the Python reference (2/2).
- On the cloud VM (`t2a-standard-32`, ARM, Ubuntu 24.04), `d2ab` on the first 200 positions
  equals the local `d2full` file bit for bit, and `d3ab` equals a local `d3ab` run bit for bit (the
  evaluator uses only +, ×, ÷).
- Failure paths, locally: a chunk's child aborted with SIGABRT is retried; a job killed and
  restarted resumes from its saved chunks; the output equals an uninterrupted run bit for bit.

**Speed.** On the M1 (8 threads), depth 3 alpha-beta takes 0.15 s per position, against 6.5 s for
plain full width single-threaded (5.6 s vs 195 s for 30 positions, about 4.4× from pruning per
core). Move ordering 2 (static value at nodes with ≥ 2 plies left, captures first below) is the
fastest of 1/2/3/none at depths 3 and 4 (depth 4: 2.2 s vs 4.0 s per position). On the VM (32
cores, about 4.3× the M1), per position: depth 4 0.33 s, depth 5 1.3 s (64 random positions), depth 6
13.6 s (16). Full runs: about 10 min, 1.6 h, 6.3 h and 66 h; about $95 of credit in all.

**Run.** `cloud/start.sh` creates the VM, uploads code and data (15 MB), builds the Rust core and
starts `cloud/run_all.sh` as a systemd service: `d3ab d4ab d5ab d6ab` in order, chunks of 50 in
fresh processes, saved and resumable, watchdog 20× the median chunk (at least 30 min), `--verify
5` per depth. The VM powers off when everything is done. Started 2026-12-25 17:01 UTC. How to
check on it: `docs/cloud-run.md` (`bash cloud/status.sh`). The cloud's isolation fix also went into
`b_search.py` (the crash-and-resume changes in the entry above).

## 2026-12-25: top-1 accuracy of the best model

`scripts/topk_b.py` refits v3f and the mixtures exactly as `fit_b.py` (NLL reproduces to four
decimals) and scores every legal move with the full mixture probability;
`results/v3/search_B_topk.md`. M10 subsample, validation 7,000 positions:

| Model | NLL | Top-1 | Top-3 |
|:--|--:|--:|--:|
| v3f | 2.1467 | 37.5% | 65.2% |
| B, depth 3 with candidates (mixture with depth 0) | 2.0126 | 40.8% | 69.2% |
| B, depths 0–3 with candidates (best) | **2.0007** | **41.0%** | **69.2%** |

Lookahead adds 3.5 points of top-1 and 4 of top-3. Most of the NLL gain (0.146) comes from better
calibrated probabilities, not from more first-choice hits. For reference on the same positions,
v3 + Stockfish depth-10 calculation features reached 43.0% (`results/v3/calc_m10.md`, slightly
different recipe).

## 2026-12-25: a free latent as a yardstick for variant B (design §3.13, report only)

`scripts/fit_latent.py`, `results/v3/latent.md`. M10 subsample, validation 7,000 positions; two
seeds per fit. Latent *styles* were closed for the model beforehand (a player-level latent
cannot help anonymous positions; per-decision latents are explainable only with named
mechanisms, which B is). This measures what an unnamed latent finds, as a report item. The plain
B fit reproduces the best model (2.0007).

| Model (K = 8 unless noted, mean of 2 seeds) | NLL | Gain over v3f | Top-1 |
|:--|--:|--:|--:|
| v3f | 2.1467 | | 37.5% |
| Temperature mixture (control) | 2.122 | +0.025 | 38.2% |
| Free latent (K classes of weights) | 2.069 | +0.078 | 39.0% |
| **B (named: depths 0–3)** | **2.0007** | **+0.146** | **41.0%** |
| B + temperature mixture | 1.977 | +0.169 (+0.023 over B) | 41.1% |
| B + free latent | 1.950 | +0.197 (+0.051 [0.041, 0.060] over B) | 42.0% |

- **H38 fails:** the free latent gains 0.073 and 0.083 over v3f at K = 8 (seeds 0.011 apart,
  above the 0.005 flag; both hit the 500-iteration cap), below the predicted 0.10–0.15. K = 2, 4,
  8 give 0.04, 0.06, 0.08, still rising.
- **The named mechanism is worth about twice what an unnamed latent finds:** B gains 0.146
  against 0.078. Lookahead brings in information a reweighting of the same principles cannot
  reach. The two overlap only a little (0.146 + 0.078 − 0.197 ≈ 0.03).
- **H39 fails:** after B, a free latent still gains 0.051 (prediction: under 0.03), about 1 point
  of top-1. That is the honest size of "unexplained variation between decisions left on the
  table" within our principles.
- **H40 fails narrowly:** the temperature mixture recovers 0.023 of that 0.051 (46%; the bar was
  half). Roughly half the remainder is choosing more or less carefully (on B, one component has
  κ ≈ 0.15, a loose one); the other half is reweighting of principles that changes from decision
  to decision with no name we can give it. Caveat: several κ hit their upper bound (e²), so the
  temperature control is slightly constrained.
- Without lookahead, the temperature mixture's second component is *sharp* (κ ≈ 4), not loose:
  without B, the sharp decisions are those B explains as calculated ones.
- For the report: within a linear model on our principles, a named lookahead mechanism explains
  0.146 nats; an unnamed latent adds 0.05 more, half of it plain carefulness. For scale, Stockfish's
  depth-10 verdict fitted the same way (as a mixture, `search_controls.md`) scores 1.9286 (+0.218):
  B is 0.072 behind it and B + free latent (1.950) still 0.021 behind. *Corrected 2026-12-25:
  this line first compared with the additive Stockfish fit (1.9774), which is not like for like.*

## 2026-12-25: candidate final model; the bot still blunders too often

**Decision (with the user): the candidate final model is v3f + variant B (depths 0–3 with
candidates) + a careless component** (the temperature mixture with K = 2: each move comes from B
or from B with utilities × 0.18). Validation NLL 1.984 (+0.017 [0.012, 0.023] over B), top-1
41.0%. Chosen on validation after the §3.13 yardstick, not pre-registered; the test split judges
it. The careless share is 6–12% per band (1000: 7.0%, 1200: 11.7%, 1400: 11.4%, 1600: 8.0%,
1800: 6.8%, 2000: 8.9%, 2200: 6.1%), not cleanly falling with rating, so the report claims a
careless component, not that weaker players are more careless. K = 4 and 8 were not taken (extra
components sit at the scale bounds and cannot be named).

**Blunder rates** (`scripts/blunders_final.py`, `results/v3/blunders_final.md`; the M9 question
with Lichess's rule: a drop of ≥ 0.3 in winning chances from the best move, Stockfish depth 10,
7,000 validation positions). Rate for a bot sampling from each model, against humans:

| Band | Human | v3f | B | B + careless |
|--:|--:|--:|--:|--:|
| 1000 | 10.4% | 17.0% | 14.7% | 14.2% |
| 1600 | 6.9% | 16.0% | 12.5% | 12.3% |
| 2200 | 3.3% | 17.7% | 12.4% | 12.2% |

- Lookahead removes about a quarter of the excess (v3f 16–18% → B 12–15%), but the bots'
  blunder rates stay nearly flat across ratings while humans' fall threefold. A 2200 bot still
  blunders almost four times as often as a 2200 human. Same picture for mistakes (2200: 19.3% vs
  7.1%).
- The careless component does not add blunders (12.2% vs 12.4% at 2200): its main component
  becomes slightly sharper.
- M9's diagnosis stands: most blunders are deep (visible only beyond the first reply), and our
  evaluator with candidates to depth 3 sees few of them. The full-width runs at depths 4–6 will
  show how much deeper principled search closes the gap.

**Diagnosis** (`scripts/diag_blunders.py`, `results/v3/blunders_diag.md`; the user doubted that
1600s out-calculate a depth-3 search this often and suggested the sampling tail, top-k play and
win-% loss):
- **About half the excess is the sampling tail.** Of the sampling bot's 12.9% blunders (all
  bands), 2.2 points come from about 12 blunder moves per position with probability < 1% each,
  and 4.4 from about 2 per position at 1–5%. Moves the model rates at ≥ 5% give the other 6.2.
  About 15 of 31 legal moves are blunders by this rule; humans almost never play the obvious
  ones, and a softmax gives each a little mass.
- **Top-k play removes most of the excess on average, but not the flatness.** Blunder rate, all
  bands: human 6.8%, sampling bot 12.9%, top-3 bot 8.1%, top-move bot 6.1%. By band, the top-move
  bot is 5.3% at 1000 (human 10.4%) and 6.2% at 2200 (human 3.3%): too careful at the bottom,
  still about twice too careless at the top.
- **Win-% lost per move:** humans 5.4 (1000) → 2.5 (2200); sampling bot 6.0–6.8 and top-move bot
  3.0–3.6 at every band.
- **Calibration by move quality:** blunder moves get a mean model probability of 0.9% and are
  played 0.5% of the time; the overweight grows with rating (1000: 1.0% vs 0.7%; 2200: 0.8% vs
  0.2%). Other moves are slightly underweighted (5.4% vs 5.7%).
- So two things: a diffuse tail (a property of sampling from a softmax over all legal moves; humans
  do not consider obviously bad moves) and, the real limitation, a model whose avoidance of bad
  moves barely changes with rating while humans' improves fourfold. Strong players do not need
  more than three plies of calculation for this; they avoid plausible-looking bad moves that our
  principles and shallow search rate as fine.
- Clustered errors cannot explain a per-position rate, so they are not pursued for this.

**Clustered errors** (`scripts/cluster_blunders.py`, `results/v3/cluster_blunders.md`; the user's
suggestion that weaker players' blunders may cluster). Among players with ≥ 2 sampled positions
in one game (17,500 non-test engine positions), the blunder rate when another of their sampled
positions in that game was a blunder vs when none was: pooled ratio 1.55 [1.2, 1.9]. By band:
1000 2.0, 1200 0.8, 1400 1.7, 1600 1.6, 1800 1.05, 2000 0.75, 2200 0.7 (each band has 87–280
conditioning cases, so the per-band ratios are noisy). Suggestive: clustering at 1000–1600 and
none from 1800 up. Not temporal, and positions in a game share difficulty, so this is an upper
bound on tilt.
- It cannot fix the flat blunder rate. Game history is the same for every legal move in a
  position, so in the softmax it can only change how careless a decision is (the careless share,
  6% at 2200), not which moves are bad. B without the careless component already puts 12.4% on
  blunders at 2200 against the humans' 3.3%; that mass sits in the main component, which game
  history cannot reach. It could sharpen predictions where the history is known, a separate and
  smaller question.

**What kind of blunders the model finds plausible** (`scripts/blunder_types.py`,
`results/v3/blunder_types.md`; step 2 of the blunder discussion; the Stockfish refutation check,
step 3, was ruled out by the user: no black box added at the end). "Excess" blunders: blunder
moves with model probability ≥ 5% where the human played a non-blunder; 40 per band, against 40
human blunders per band. Stockfish depth 16 on the position after the blunder; material from the
blunderer's side along the refutation line.

| How the punishment arrives | Excess, 1000–1600 | Excess, 1800–2200 | Human, 1000–1600 | Human, 1800–2200 |
|:--|--:|--:|--:|--:|
| Material lost at ply 1 (the reply) | 15% | 9% | 14% | 4% |
| Material lost at plies 2–3 | 5% | 2% | 11% | 4% |
| Material lost at ply 4 or later | 28% | 40% | 28% | 34% |
| Mate | 1% | 5% | 2% | 3% |
| No lasting material loss | 51% | 44% | 44% | 55% |

- **No single missing principle.** Forks are about 10% (humans' own blunders: 9–15%), the reply is a
  capture in about half the cases, and no motif dominates. The model's plausible blunders look
  like human blunders, not like a blind spot of one feature.
- **Most are beyond our search's reach.** At 1800–2200 only about 11% land within 3 plies (where
  our search looks); 40% lose material later and 44% lose no material at all along the line
  (king safety, piece activity, a worse ending: Stockfish's judgement, not a tactic). The
  ply-1 cases (9–15%) are visible to depth 1 and come mostly from the no-lookahead and careless
  components.
- So the flat blunder rate is about deep and positional judgement that strong players have and a
  materialistic three-ply search over our principles does not. Deeper full-width search (the
  cloud runs) can at best reach the "material at ply 4+" share; the "no material" half is out of
  reach of the leaf evaluation by construction. Verdict, pending the depth 4–6 check: a stated
  limitation of the model.

## 2026-12-26: final evaluation, preview with B fitted on 20,000 training positions (design §3.14)

`scripts/final_overnight.sh` → `scripts/final_eval.py`; `results/v3/final_check.md`, `final_test.md`.
Searches on 83,000 new-data positions (5/5 verify per depth; depth 3 took 5.5 h). This run is a
preview: the user asked for B to be fitted on the full training split, which follows on the cloud.
Test split, 56,000 positions, weighted by `w`:

| Model | NLL | Top-1 | Top-3 |
|:--|--:|--:|--:|
| Official v3f (full training split, hierarchical, six cells) | 2.0502 | 39.9% | 67.4% |
| v3f refit on 20k | 2.0912 | 38.9% | 66.1% |
| v3f + B (weights refit on 20k) | 1.9495 | 41.9% | 70.0% |
| v3f + B + careless (weights refit on 20k) | **1.9254** | 42.3% | 70.2% |
| Official v3f + B (weights fixed) | 1.9496 | 42.6% | 70.5% |
| Official v3f + B + careless (weights fixed) | 1.9356 | **42.8%** | 70.5% |
| Maia-1 (matched net) | 1.4875 | 51.9% | 80.1% |

- Lookahead is worth about 0.10–0.12 nats and 2.5–3 points of top-1 over the official v3f on test,
  in every band; the gain grows with rating (NLL 2.083 → 2.020 at 1000, 2.027 → 1.853 at 2200
  for the fixed-weights model). Check positions agree (official v3f 2.0228, fixed-weights final
  1.9181).
- **With weights fixed, the "careless" component is not careless:** its scale is κ = 3.14, a
  *sharper* copy, and its share rises with rating (16% at 1000 to 23% at 2200). The official
  weights, fitted without lookahead, are too flat once lookahead is added, and the second component
  corrects the temperature. The named-mechanism reading only holds when the weights are refitted
  jointly (old data: κ = 0.18).
- Refitting the weights jointly with B and careless gives the best NLL even on 20,000 positions
  (1.9254 vs 1.9356), though a lower top-1 (42.3% vs 42.8%).
- Maia stays far ahead (1.49, 51.9%); the gap is largest in openings and endgames.
- For the full-training-split fit, the open choice (for the user): refit the weights jointly with
  B and careless on all 420,000 training positions, or keep the official weights fixed.

## 2026-12-26: final model decided before the full-training-split numbers

Agreed with the user while the cloud search was at 344,000 / 420,000 (design §3.14):
- The careless component is dropped from the final model: about 0.02 nats, no explanatory role,
  unstable meaning (κ = 3.14 with fixed weights). Reported as an ablation.
- Final model: official v3f weights fixed + B fitted on all 420,000 training positions, the model
  agreed on 2026-12-25. The variant with refitted root weights (labelled "joint" in the cloud
  scripts, still two-stage, unrelated to the dropped joint fit of §3.9) replaces it only if it wins
  on the check positions by more than 0.01 nats with the interval above zero.


## 2026-12-26: final evaluation (B fitted on the whole training split)

Searches on all 420,000 training positions on the cloud (depths 1-3 with candidates, 5/5 verify per
depth, 5.3 h); `scripts/fit_final_full.py` on the VM (54 min for all four fits; 30-137 L-BFGS
iterations); `scripts/final_eval.py score`; `results/v3/final_full_check.md`, `final_full_test.md`.

**Check positions (7,000 validation).** Selection rule (design §3.14): refit weights minus fixed =
+0.0025 [-0.0061, +0.0111] nats, under the 0.01 bar, so the final model stays **official v3f
weights fixed + B**. Gate: it beats the official v3f by 0.090 nats (needs 0.05).

**Test split, 56,000 positions** (its second scoring, after the 20,000-position preview), weighted by `w`:

| Model (all fitted on the 420,000 training positions) | NLL | Top-1 | Top-3 |
|:--|--:|--:|--:|
| Official v3f (hierarchical, six cells) | 2.0502 | 39.9% | 67.4% |
| **Final: official v3f fixed + B** | **1.9487** | **42.7%** | **70.6%** |
| Ablation: refit weights + B | 1.9406 | 42.2% | 70.3% |
| Ablation: official v3f fixed + B + careless | 1.9347 | 42.8% | 70.5% |
| Ablation: refit weights + B + careless | 1.9169 | 42.7% | 70.5% |
| Maia-1 (matched net) | 1.4875 | 51.9% | 80.1% |

- **Lookahead is worth 0.101 nats [0.098, 0.106] over the official v3f** (paired, games resampled),
  and 2.8 points of top-1. The gain grows steadily with rating: 0.057, 0.073, 0.085, 0.101, 0.118,
  0.124, 0.152 nats from 1000 to 2200. Biggest in endgames (1.762 → 1.643) and middlegames (2.145 →
  2.020); smallest in openings (1.981 → 1.933).
- **The fitted depth mix tracks rating.** Final model: the share with no lookahead falls from 0.75
  at 1000 to 0.51 at 2200; depth 3 rises from 0.12 to 0.34 (refit-weights fit: 0.20 → 0.49). Nothing
  in the model forces this ordering.
- **The 20,000-position preview was already right** for the fixed model (1.9496 → 1.9487): with ~40
  parameters, B's arm is data-saturated well before 420,000 positions.
- **Ablations, as expected:** refitting the root weights gains 0.008 nats on test but loses 0.5
  points of top-1 and the official hierarchical weights the explanations use; careless adds 0.014
  (fixed) to 0.024 (refit). With refit weights it is careless (κ = 0.26, share about 16%); with fixed
  weights it is a sharper copy (κ = 3.16), as in the preview.
- **Maia-1 stays far ahead** (0.46 nats, 9 points of top-1), in every band and phase.
- Not on test: blunder rates (no Stockfish scores) and the full-width runs (cloud, depth 6 still
  running).

## 2026-12-26: Elo of the final bot (design §3.15)

`scripts/play_final.py` on the cloud VM (3,540 games, 51 min, none failed); `results/v3/elo.md`,
`elo.csv`, `elo_games.csv`. Parity first: on 50 test positions the bot's features and move
log-probabilities match the final evaluation to 6e-7 (both models), after copying one quirk of the
original tables (no counts at the starting position, so every ply-0 position was out of book).

Lichess rapid scale, Maia anchors (selected rows; 60 games each, 90% intervals about ±60):

| Band | Final, top move | Final, top-3 | Final, sampling | v3f, top move | v3f, sampling |
|--:|--:|--:|--:|--:|--:|
| 1000 | 1613 | 1436 | 1144 | 1355 | 1089 |
| 1400 | 1607 | 1524 | 1268 | 1365 | 1155 |
| 1800 | 1758 | 1599 | 1407 | 1519 | 1224 |
| 2200 | 1725 | 1656 | 1407 | 1464 | 1155 |

- **H41 holds:** the top-move final bot at 2200 is rated 112 [27, 181] above its 1000 bot. The rise is
  mostly from 1600 up; 1000-1400 are flat (about 1600).
- **H42 holds, strongly:** lookahead adds 245 [208, 286] Elo in top-move mode, averaged over bands,
  and 200-300 in every band. v3f alone is flat across bands (about 1360-1520).
- **H43 fails:** sampling does not compress the spread here; the sampling final bots spread 263
  (1144 to 1407) against 112 for top move. Unlike M10, where sampling bots were flat. Top-move bots
  play near Maia's strength whatever their band, so band differences show more under sampling.
- **Top-3 (the demo's default):** 1436 at 1000 rising to 1656 at 2200 (spread 219), between top
  move and sampling, as expected.
- **Sampling bots play below their band from 1400 up** (1268 at 1400, 1407 at 2200), in line with
  the flat blunder rate; at 1000-1200 they are about at their label.
- **Anchor check passes:** herohde's bots, rated from the Maia-anchored fit, land at 1243 (Lichess
  1246, sargon-1ply), 1399 (1370, turochamp-1ply) and 1280 (1184, bernstein-2ply): all within 100,
  so the extrapolation below Maia's 1533 is supported. Fixing them at their Lichess ratings moves
  our bots by -15 on average (at most -35).

## 2026-12-26: demo base with the final model (docs/demo.md)

New demo in `web/` (React + Vite; Pyodide runs the research code; the lookahead search is
`rust/ecp_wasm`, the Rust search compiled to WebAssembly). Checks: WebAssembly = native search on
30/30 test positions (82,494 leaf values identical); the demo's Python API = the final model within
9e-7 on 20 test positions × 7 bands; end-to-end in Pyodide a two-band analysis takes 2.6 s and a bot
move 1.4 s. Not yet clicked through in a browser.

**Opening popularity in the browser** (`scripts/pop_trim.py`, `results/v3/pop_trim.md`): the exact
feature needs every opening line of the 10M games (800 MB). Keeping only (pool, line) with at least
k games, final-model NLL on the 7,000 check positions rises by 0.0006 (k = 2), 0.004 (5), 0.008 (10),
0.011 (20), 0.018 (50), against table sizes of 13.5M, 6.1M, 3.7M, 2.2M, 1.1M rows. The base ships
k = 50 in one gzipped file; sharding by opening line would allow k = 5 (open, docs/demo.md).

## 2026-12-26: Maia-2 on the test split, and a review of the report

**Maia-2** (`scripts/run_maia2.py`, rapid model, package maia2 0.11.0 in a separate `.venv-maia2`
so torch stays out of requirements.txt; weights checksum-verified, 280 MB, in `data/maia/maia2/`).
Raw policy masked to legal moves, no search; same 56,000 test positions and weights as
`final_full_test.md`. Checked against the package's own inference on 5 positions (identical).
`results/maia/maia2_test.md`:

| Model | NLL | Top-1 | Top-3 |
|:--|--:|--:|--:|
| Maia-2 rapid, real ratings (mover and opponent) | 1.5261 | 50.5% | 78.9% |
| Maia-2 rapid, band-centre ratings | 1.5257 | 50.6% | 79.1% |
| Maia-1 (matched net) | 1.4875 | 51.9% | 80.1% |
| Final model | 1.9487 | 42.7% | 70.6% |

- Maia-2 trails Maia-1 by 0.039 [0.034, 0.044] nats, in every band. Likely reason: Maia-2 sees only
  the board, Maia-1 also the previous positions. The final model's gap to Maia-2 is 0.423.
- Real ratings and band centres score the same: rating resolution is not what separates the models.

**Review.** An independent read-only check of the report against `results/` found the key tables
correct, and these errors, now fixed in the report and README: "scored once" in three places (the
test split was scored twice); the 3,540 games are not all against Maia (2,100 Maia, 1,260 against
herohde's bots, 180 anchor checks); top-3 and sampling bots played 120 games, not 60; lookahead
removes about a third of the bots' excess blunders, not a quarter; the blunder results come from
the development fits (the diagnosis from B + careless), not the final model; the +245 Elo holds
for most-likely-move bots; depth 3 is three plies, not three moves. Softened: the depth shares
(ordering robust, magnitudes setup-dependent), lookahead vs the free latent (not like for like),
candidates as a "lower bound" on full width (expected, not guaranteed), and the claim about
expected replies (dropped). Open for a paper: a single SVI seed for v3f; recompute the uniform
baseline on the second test split; check that the development subsample's games are not in the
new popularity tables; related work (Anderson et al., McIlroy-Young 2022, Allie, de Groot, Guid &
Bratko, McGrath et al. 2022, Ruoss et al. 2024, consideration-set models).

## 2026-12-27: full width at depths 1-5 (design §3.12), blunders by depth

Depths 3, 4, 5 fetched from the cloud VM (`B_d{3,4,5}ab_rs.npz`, each 5/5 positions identical when
rerun alone); depth 6 still running (21% on 2026-12-26 evening, about 39 h left).
`fit_b.py --suffix _rs --out _fullwidth --mixture-only --modes d1full d2full d3ab d4ab d5ab --combine ...`,
`scripts/report_fullwidth.py`; `results/v3/search_fullwidth.md`. Development subsample, 7,000 validation:

| Full width | NLL | Gain over v3f | Step |
|:--|--:|--:|--:|
| Depth 1 | 2.0499 | +0.097 | |
| Depth 2 | 2.0124 | +0.134 | +0.038 [0.030, 0.045] |
| Depth 3 | 1.9979 | +0.149 | +0.015 [0.008, 0.021] |
| Depth 4 | 1.9801 | +0.167 | +0.018 [0.012, 0.024] |
| Depth 5 | 1.9704 | +0.176 | +0.010 [0.005, 0.015] |
| Depths 1-5, one mixture | **1.9653** | **+0.181** [0.167, 0.196] | +0.005 over depth 5 |

- **H35 holds:** full width beats candidates at depth 3 by 0.015 [0.010, 0.019] (bar 0.005).
- **H36 fails:** 3 → 4 gains more than 2 → 3. Steps ending on our own move (even depths) gain more
  (odd-even effect). Depth still pays at 5.
- **H37 holds** (1600 outlier again): no lookahead 0.50 → 0.09, depth ≥ 3 share 0.38 → 0.85.
- The all-depths mixture closes about half of the candidate ladder's gap to Stockfish's depth-10
  mixture (+0.146 → +0.181, vs +0.218). The final model keeps the depth-3 candidates (browser cost).

**Blunders by depth** (`scripts/blunders_depth.py`, `results/v3/blunders_depth.md`; same rule and
positions as `blunders_final.md`): sampling bots, all bands, v3f 16.8%, depth 3 13.0%, all depths
11.9% (humans 6.8%): the excess halves (10.0 → 5.1 points). All depths 13.9% at 1000 → 9.8% at 2200
(×1.4; humans ×3.2). Most-likely-move bots: all depths 5.1% → 4.2% (humans 10.4% → 3.3%); v3f's top
move gets worse with rating (8.7% → 11.9%).

**Also:** uniform baseline on the second test split 3.271 nats (final model covers 74% of
Maia-1's distance). Leakage check on the development subsample: cannot be verified (the first
dataset kept no player names); its games may be in the popularity counts without leave-one-out.
Affects only development-subsample comparisons, equally for all models; the test split is clean by
construction. Stated as a limitation. Paper draft started in `docs/paper/` (depth 6 marked pending).

## 2026-12-27: top-1 by full-width depth (does lookahead redistribute or change the favourite?)

`scripts/topk_b.py --suffix _rs --out _fullwidth --mixture d1full ... --mixture d1full d2full d3ab d4ab d5ab`;
`results/v3/search_B_topk_fullwidth.md`. Development subsample, 7,000 validation.

| Full width | NLL gain over v3f | Top-1 | Top-1 gain (points) |
|:--|--:|--:|--:|
| v3f | | 37.5% | |
| Depth 1 | 0.097 | 39.7% | 2.2 |
| Depth 2 | 0.134 | 40.3% | 2.8 |
| Depth 3 | 0.149 | 41.1% | 3.5 |
| Depth 4 | 0.167 | 41.0% | 3.5 |
| Depth 5 | 0.176 | 41.6% | 4.1 |
| Depths 1-5 | 0.181 | 41.8% | 4.3 |

- The user's hypothesis (NLL improves faster than top-1, so lookahead mostly redistributes probability
  rather than changing the favourite) is **not supported in aggregate**: NLL and top-1 gains grow in
  proportion (about 0.04 nats per point of top-1 at every depth; on test 0.036). Depth 1 already gives
  about half of both final gains. Single steps differ: 3 → 4 gains 0.018 nats with no top-1 change.

## 2026-12-27: depth 4 with the selection (H33), rerun

Rerun of the depth-4 F7 search stopped on 25 December, after full width showed that deeper search
keeps paying. `b_search.py --engine rust --workers 0 --isolate --chunk 50 --verify 5 --modes
d4_rd6c_fv12` (27,577 s on the laptop, 8 threads, every chunk in a fresh process; 5 random positions
identical when rerun alone; no crashes). `fit_b.py --suffix _rs --out _ladder4 --mixture-only --modes
d1..d4_rd6c_fv12 --combine d1..d4_rd6c_fv12`, `report_ladder.py --tag _ladder4 --depths 1 2 3 4`,
`topk_b.py --mixture d4_rd6c_fv12 --mixture d1..d4_rd6c_fv12 --out sel_d4`; `results/v3/search_ladder4.md`,
`search_B_topksel_d4.md` (and `search_B_topksel_d2.md` for depth 2). Development subsample, 7,000 validation.

| Selection | NLL | Gain over v3f | Step | Top-1 | Top-3 | Cost against full width |
|:--|--:|--:|--:|--:|--:|--:|
| Depth 2 | 2.0217 | 0.125 | 0.028 | 40.3% | 67.9% | 0.009 |
| Depth 3 | 2.0126 | 0.134 | 0.009 [0.004, 0.015] | 40.8% | 69.2% | 0.015 [0.010, 0.019] |
| Depth 4 | 1.9982 | 0.149 | 0.014 [0.009, 0.021] | 41.3% | 69.1% | 0.018 [0.012, 0.024] |
| Depths 0-4 in one mixture | 1.9853 | 0.161 [0.148, 0.176] | 0.013 over depth 4 | 41.6% | 69.5% | |

- **H33 holds:** depth 4 beats depth 3 by 0.014 (bar 0.005). As at full width, the step 3 → 4 is
  larger than 2 → 3: steps ending on the player's own move gain more.
- The selection's cost grows with depth (0.009, 0.015, 0.018). Selective depth 4 matches full-width
  depth 3 (0.149 each).
- Depth shares in the 0-4 mixture: no lookahead 0.51 at 1000 → 0.09 at 2200; depth 4 0.20 → 0.57
  (1600 again an outlier, 0.52).
- The final model stays at depth 3 (fixed before the test split was scored). Selective depths 5 and 6
  were not run (depth 5 about 125 h locally). Paper `tab:ladder` and report `tab:ladder` updated.

## 2026-12-28: second review of the paper, fixes

A fresh agent reviewed the paper as a TMLR reviewer (`docs/paper-review.md`, 43 findings; response at the
end). Headline numbers all matched. Fixed in the paper, and the factual errors also in the report:
- The depth shares have no random-walk prior: `fit_latent.py` and `fit_b.py` fit shares, temperature and
  scale per band by maximum likelihood (L2 only on the weights). The paper and the report said otherwise.
  The ordering by rating therefore emerges with nothing linking the bands.
- The depth shares are now described as mixture weights, with the caveat that any component pointing to
  better moves gains weight with rating (the Stockfish component: 0.57 → 0.72 at depth 1, 0.51 → 0.82 at
  depth 10). Among the lookahead components alone, the depth-3 share rises 0.49 → 0.69.
- The development-sample setup (per-band ML weights refitted with the search, baseline 2.147) is described;
  its gains compare with the test gain over the per-band model (0.135), not 0.101.
- "Moves are equally predictable at every rating" restricted to the principles alone.
- Opening popularity weight 1.71 → 2.62 (official fit; the old 1.72 → 2.64 came from v3r).
- New `scripts/paper_numbers.py` → `results/v3/paper_numbers.md`: uniform baseline (3.271, 5.4%), test
  intervals resampling games and players (identical to three decimals), selected weights, depth-3 share
  among lookahead, selection cost by depth (depth 4: 0.018 [0.012, 0.024], checked: not a copy), the Two
  Knights example (35.5/21.6%, 19.9/48.7%, factors 3.81 and 1.06), Stockfish d10 top-1/top-3 (43.6/71.3).
- Figures regenerated: "principles alone", plies, feature names, intervals on the gain by band.
- Not done: refitting with β and T shared across bands (CL1b); evaluating the explanations (CL3, stated
  as a limitation).
