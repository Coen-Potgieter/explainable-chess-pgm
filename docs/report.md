# Interpretable, Rating-Conditioned Models of Human Chess Move Choice

*A short research report. Code, data pipeline and lab notebook are in this repository;
[`docs/research-log.md`](research-log.md) records every decision, bug and negative result in
the order it happened.*

## Abstract

We model which legal move a human chess player chooses as a conditional logit over 34
named features: 10 cheap tactical signals and 24 human-style principles. The feature
weights vary across seven rating bands (1000–2399) under a hierarchical Bayesian
random-walk prior. On 280,000 positions from Lichess rapid games, it predicts the played move
with test top-1 accuracy of 36.0% and top-3 of 63.9% (Maia reports about 50% top-1 on its own
data), and it is well calibrated (ECE 0.004). It beats an engine-softmax baseline on
log-likelihood (2.28 vs 2.43 nats) but not on top-1 (33.6% vs 37.0%). Three findings stand out.

1. **Principles matter mainly in quiet openings.** Principle features account for about
   70% of the model's unique explanatory gain in quiet opening positions, but only 2% in
   tactical middlegames and none in tactical endgames.
2. **Skill shows up as weights, not as predictability.** Moves are equally predictable at
   every rating. What changes with rating is *how* features are weighted: the penalty for
   leaving material hanging roughly doubles from the lowest to the highest band
   (×1.7–2.2 depending on phase). In the opening, weights on development and centre
   control rise, and weights on checks and early king attacks fall.
3. **Partial pooling and posterior averaging both matter.** The hierarchical model
   reliably beats no-pooling MLE when data per band is scarce. At 250 and 1,000 positions
   per band, its *posterior predictive* beats the tuned MLE on all 10 subsamples, while
   its plug-in posterior mean loses on one. That gap is not explained by calibration.

Because the model is linear, it produces exact contrastive explanations of rating gaps, e.g.
*"a 1200 most likely plays Bxc2+; a 2000 prefers Bg6, chiefly because they are more put off
by checks and by losing material."* These are stable across posterior draws (96%) and
refits (94%). Building them taught us that a faithful model does not guarantee faithful
*sentences*: our first renderer stated about half its explanations backwards.

## 1. Motivation and research questions

Engines search; humans mostly recognise patterns, apply principles and calculate
selectively. Neural models such as Maia (McIlroy-Young et al., 2020) predict human moves
well but give no reasons. We ask what a deliberately simple, interpretable model can say
about human choice, and specifically about how choice changes with skill.

- **RQ1.** How much of human move choice can a small set of interpretable features explain?
- **RQ2.** How do feature weights change with rating, and which changes are credible?
- **RQ3.** Where (phase, quiet vs tactical positions) do principles matter beyond tactics?
- **RQ4.** Are the resulting explanations, including rating contrasts, stable and faithful?

Hypotheses were recorded before any results (design doc): H1, tactics dominate outside
quiet openings; H2, the weight on material and the penalty for hanging pieces rise with
rating; H3, weaker players prefer checks, captures and forward moves and avoid retreats.

## 2. Model

For position *s* with legal moves *A(s)*, mover in rating band *b* and phase *p* (observed:
opening = moves 1–10; endgame = at most 13 pawns of non-pawn material on the board):

    U(a) = w[b, p] · x(s, a),        P(a | s) = exp U(a) / Σ_{a' ∈ A(s)} exp U(a')

This is McFadden's conditional logit. Contributions w_f · x_f are exact explanations of
the model's preferences.

**Hierarchy (v2).** Bands are ordered, so weights follow a Gaussian random walk over
bands, with a per-feature step size τ_f. The first band's phase weights are partially
pooled towards a shared mean:

    w[0, p, f] = μ_f + σ_f z[p, f],    w[b, p, f] ~ N(w[b−1, p, f], τ_f²)

Inference uses mean-field SVI in NumPyro on the full data (225k training positions, 7M
legal-move rows). A first version without phase pooling (v1) failed in sparse cells. The
diagnosis and revision are in §5.

**Features.** All are computed with python-chess, without search beyond static exchange
evaluation and 1-ply mate checks.

- *Tactical*: SEE material gain, is-capture, value left hanging, threat created, piece
  rescued, check, mate, allows mate-in-1, recapture, promotion.
- *Principles*: development, castling, forfeiting castling, centre control and centre
  pawns, own and opponent mobility, king pawn-shield, king exposure, king pressure,
  passed-pawn push, isolated and doubled pawns created, trading when ahead, early queen,
  rook to open file, king activity, retreat, advance, and moved-piece indicators.

## 3. Data and protocol

- **Games.** Lichess, November 2026 dump, streamed from its head: 17.8M games scanned,
  covering UTC 1–6 November.
- **Filters.** Rated rapid/classical, normal or time-forfeit endings, both players in the
  same 200-point band, at least 20 plies.
- **Sample.** 4,000 games per band × up to 10 positions per game, excluding positions where
  the mover had less than 30 s or only one legal move. That gives 280,000 positions with
  31 legal moves on average.
- **Splits.** By game: 80/10/10. Every model choice was made on validation. The test split
  was used once, for §4's final numbers.
- **Engine.** Stockfish 19 at depth 10 with MultiPV over all legal moves, on a stratified
  subsample (1,500 train / 1,000 val / 1,000 test positions per band).

## 4. Results

### 4.1 Predictive adequacy (RQ1), test split

| Model | NLL [90% CI] | Top-1 | Top-3 |
| --- | --- | --- | --- |
| B0 uniform | 3.308 | 0.051 | 0.145 |
| B1 material only (SEE) | 2.885 | 0.175 | 0.303 |
| T tactical features only | 2.448 | 0.302 | 0.522 |
| P principle features only | 2.957 | 0.181 | 0.395 |
| TP all features, per band (MLE) | 2.233 | 0.345 | 0.621 |
| TPx all features, per band × phase (MLE) | 2.188 [2.174, 2.202] | 0.357 | 0.638 |
| Hierarchical v2, plug-in | 2.186 [2.171, 2.201] | **0.360** | **0.639** |
| Hierarchical v2, posterior predictive | **2.186** [2.170, 2.200] | 0.360 | 0.639 |

*Test split, n = 26,890 positions, 31 legal moves on average. With ~32k training
positions per band, the hierarchy matches the best MLE (its advantage is in the
scarce-data regime, §4.4).*

- Top-1 ranges from 0.35 to 0.37 across bands: predictability does not change with skill.
- On the engine test subsample (n = 7,000), engine-softmax (Regan-style) gets NLL 2.431
  and top-1 0.370; our TP model gets 2.280 and 0.336; TP plus engine loss as one more
  feature gets 2.109 and 0.394.
  - The interpretable model ranks *plausible alternatives* better (lower NLL), while the
    engine is better at singling out the move played.
  - The combination beats both, so the features capture human tendencies beyond "how good
    is the move".

### 4.2 Principles vs tactics (RQ3, H1)

This is the unique NLL gain of each feature group (full model vs the model without that
group), as a share of the full model's gain over uniform. Validation split, with 90%
bootstrap intervals in `results/m4/decomposition.csv`.

| Positions | Principles | Tactics |
| --- | --- | --- |
| opening / quiet | **0.71** | 0.28 |
| opening / tactical | 0.10 | 0.68 |
| middlegame / quiet | 0.30 | 0.69 |
| middlegame / tactical | 0.02 | 0.80 |
| endgame / quiet | 0.19 | 0.94 |
| endgame / tactical | −0.01 (n.s.) | 0.86 |

**H1 is supported.** One concern is that quiet opening moves are memorised theory dressed
up as principles. In moves 6–10 alone, principles still carry 63% of the gain (78% in moves
1–5): memorisation inflates the opening figure but does not explain it. The principle share
is flat across rating (0.18–0.21 in every band).

### 4.3 How weights change with skill (RQ2, H2, H3)

![Posterior weights by rating](../results/m3/weights_vs_rating.png)

*Posterior median and 90% interval of each weight, by rating band and phase. Cells where a
feature varies in fewer than 30 positions are omitted.*

- **H2 is supported.** From 1000–1199 to 2200–2399:
  - the weight on SEE material gain rises in every phase (opening 3.0 → 4.2 per s.d.;
    middlegame 2.1 → 3.2);
  - the penalty for leaving material hanging roughly doubles (opening −1.8 → −3.3;
    middlegame −1.0 → −2.2; endgame −1.5 → −2.6);
  - in middlegames and endgames, the penalty for allowing mate in one grows about sixfold
    (−0.07 → −0.43 and −0.47). It is flat in the opening. These features have the largest
  random-walk step sizes τ by a wide margin: rating mostly changes how players see
  material.
- **H3 is partly supported.**
  - Checks lose weight in middlegames (0.25 → 0.10) and become more negative in openings
    (−0.31 → −0.45).
  - Captures lose weight in middlegames and endgames, and knight moves in the opening.
  - In the opening, king pressure turns from neutral to strongly negative (−0.05 → −0.65;
    strong players avoid premature attacks), while development (0.18 → 0.36) and centre
    control (0.67 → 0.93) rise.
  - Contrary to H3, the aversion to retreats *increases* with rating in the opening
    (−0.08 → −0.19) and is flat elsewhere.
- **Feature-validity flags.** Some weights are counter-intuitive and should not be
  over-interpreted:
  - `king_exposure` is positive in openings and endgames (moves that let enemy pieces bear
    on one's own king are preferred). It probably proxies for active, central play.
  - `promotes` is slightly negative, because its value is already counted in SEE gain.

### 4.4 Partial pooling and the posterior predictive (PGM results)

Learning curve on validation, 5 seeds per size. The no-pooling MLE's L2 is tuned on
validation at each size.

| Positions per band | No-pooling MLE | Hierarchical v2, plug-in | Hierarchical v2, predictive |
| --- | --- | --- | --- |
| 250 | 2.415 | 2.342 (4/5 wins) | **2.229** (5/5) |
| 1,000 | 2.259 | 2.207 (5/5) | **2.199** (5/5) |
| 4,000 | 2.203 | 2.194 (5/5) | — |
| all (~32k) | 2.190 | 2.187 | 2.187 |

- Pooling helps most when data is scarce, as expected.
- The posterior predictive's advantage is *not* calibration. An oracle temperature fitted
  on validation itself recovers only 0.025 of the 0.15-nat gap at 250 per band. The
  predictive is a mixture of logits, effectively a random-coefficients logit that relaxes
  IIA. The effect vanishes when the posterior is narrow (full data: T = 1.00).
- This suggests an explicit mixture model (latent plans, or a latent-class logit) is a
  well-motivated next step.

**Calibration.** On the test split, the hierarchical model's expected calibration error
over all legal moves is 0.004 (reliability table in `results/test/reliability.csv`). When
it gives a move probability p, that move is played about a fraction p of the time.

### 4.5 Explanations (RQ4)

The contrast is 1200–1399 vs 2000–2199 on validation. The two bands' most likely moves
differ in 15% of positions.

| Check | Result |
| --- | --- |
| Top feature stable across posterior draws | 96% |
| Top feature stable across refits on 63% game subsamples | 94% (mean Spearman of attributions 0.999) |
| Deletion test: removing the top term flips the predicted move | 55% (random non-zero term: 22%) |
| Top driver of a contrast "credible" (90% interval excludes 0) | 99% with SVI intervals; 98% / 94% with intervals widened to correct for SVI (see §6) |

Most frequent top drivers of rating contrasts, where the stronger player is:

- more put off by leaving material hanging (15%);
- more put off by checks (14%);
- more drawn to winning material (13%);
- more put off by knight moves (12%);
- more put off by king attacks (7%).

A worked example (validation; see `results/m5/examples.md` for more):

Position `r1r2k2/1p2ppb1/1B1p3p/1B1P1bp1/1R4P1/5P2/PPPR3P/1K6 b - - 0 25` (black to move):

```
A 1200-1399 player most likely plays Bxc2+ (p=0.35); a 2000-2199 player prefers Bg6 (p=0.30, vs 0.21 for Bxc2+).
What pushes the stronger player from Bxc2+ towards Bg6 (+) or back (-):
  +0.81 [+0.75, +0.88]  Bxc2+ gives check more than Bg6 (1 vs 0); a 2000-2199 player is more put off by this.
  +0.65 [+0.60, +0.70]  Bg6 wins material (after exchanges) more than Bxc2+ (0 vs -2); a 2000-2199 player is more drawn to this.
  -0.50 [-0.57, -0.43]  Bg6 leaves the opponent more moves more than Bxc2+ (3.8 vs 0.3); a 2000-2199 player is more put off by this.
  +0.20 [+0.16, +0.24]  Bxc2+ is a capture more than Bg6 (1 vs 0); a 2000-2199 player is more put off by this.
```

Bxc2+ is a checking capture that loses the bishop for a pawn after Kxc2. The model says
the 1200 band is drawn to it because it is a check and a capture, and the 2000 band
avoids it because it loses material. That matches what a coach would say. The player in
the game (rated 2385) played Bh7, a third move.

**The renderer bug.** Faithfulness held by construction, yet our first natural-language
renderer merged two signs into one verb: which move has more of a feature, and which band
weights it more. It stated about half its explanations backwards ("prefers O-O because it
values that it is a capture"). It was caught only by reading examples. The fixed renderer
states both facts and shows raw feature values, and a regression test guards it.
Explanation *text* needs its own verification, separate from the model.

## 5. Model criticism: v1 → v2

The first hierarchy (v1) pooled only across bands. At 250 positions per band, it lost
badly to the tuned MLE on one seed (2.642 vs 2.411). The cause: endgame cells held only
about 15 positions per band for 34 weights, and nothing shared strength across phases.
v2 adds phase pooling, chosen before seeing its results. v2 still lost one seed when scored
by the plug-in mean, because a few weights inflated in sparse cells (for example SEE gain
5.4 vs MLE 1.6) and gave confidently wrong predictions on a handful of positions. A
tighter prior did not help, but the posterior predictive did: those inflated weights come
with wide posteriors. We report all variants.

## 6. Limitations

- **Sample.** Six days of one month, mostly 10+0 rapid. Players appear in several positions
  (games are split, players are not). Bands are 200 points wide.
- **Features.** The features are heuristics: "en prise" is approximate, threats and
  mobility use a null move, and some features are collinear (`promotes`/`see_gain`,
  `castles`/`piece_king`). Weights are partial effects given the other features, not
  "importance".
- **Inference.** Mean-field SVI understates posterior uncertainty. Against NUTS on a
  reduced problem (middlegame, 1,000 positions per band; R-hat ≤ 1.024, 4 divergences),
  SVI posterior SDs are 0.82× NUTS's at the median and 0.46× in the worst decile. The
  worst cases are correlated features such as mobility, checks and advance. Posterior
  means agree (median gap 0.30 SD), and τ correlates at 0.98. Widening all intervals by
  1/0.82 or 1/0.46 lowers the credible-driver share of rating contrasts from 99% to 98%
  or 94%. The qualitative claims survive, but per-weight intervals in the figure are too
  narrow by roughly that factor.
- **Plausibility.** Explanations were checked for faithfulness and stability, and by
  reading examples, but not with a human study.
- **Ceiling.** At about 36% top-1, the model is far from Maia's ~50%. Its value is
  interpretability, not accuracy.

## 7. Future work

- An explicit mixed or latent-class logit (latent plans), motivated by §4.4.
- A move-history (Markov) structure over plans within a game.
- Maia-2 run on the same test split for a like-for-like ceiling.
- A small human evaluation of rating-contrast explanations with club players.
- Feature cleanup: SEE-aware promotion, a less ad-hoc king-safety measure.

## References

- McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior.
- Train, K. (2009). *Discrete Choice Methods with Simulation*, 2nd ed.
- McIlroy-Young, R. et al. (2020). Aligning superhuman AI with human behavior: chess as a model system. KDD.
- Tang, Z. et al. (2024). Maia-2: A unified model for human-AI alignment in chess. NeurIPS.
- Regan, K. & Haworth, G. (2011). Intrinsic chess ratings. AAAI.
- Gelman, A. et al. (2013). *Bayesian Data Analysis*, 3rd ed.
- Blei, D., Kucukelbir, A. & McAuliffe, J. (2017). Variational inference: a review for statisticians. JASA.
- Jacovi, A. & Goldberg, Y. (2020). Towards faithfully interpretable NLP systems. ACL.
