> **Superseded.** This short Markdown version covers only the first stage (to 15 December 2026).
> The current report, covering both stages, is [`docs/report/main.pdf`](report/main.pdf)
> (LaTeX source in `docs/report/`).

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
log-likelihood (2.28 vs 2.43 nats) but not on top-1 (33.6% vs 37.0%). Six findings stand out.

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
4. **Skill is a mix of decision styles.** A mixture of conditional logits, with styles
   shared across ratings and only the mix varying by rating, improves test NLL by 0.10
   nats over the per-band model (K = 4; top-1 38.4%). With K = 8 it reaches 38.8%, above
   the engine baseline. Without any ordering imposed, the share of "diffuse",
   loosely guided decisions falls from 20% at 1000 to 6% at 2200, while "careful"
   decisions rise from 36% to 48%. There is no detectable within-game persistence of
   style.
5. **Looking one reply ahead describes strong players, not weak ones.** Rewritten as a
   position evaluator plus move habits, the model can evaluate the position after each
   possible reply with the same weights. On a 28k/7k subsample, this improves validation NLL
   by 0.022 nats overall. The gain is about zero for 1000–1599 players and 0.03–0.05 for
   1600–2399. In tactical positions it is *negative* for the weaker group and positive for
   the stronger one. But a bot sampling from any of our models blunders (loses ≥ 3 pawns)
   on 12–17% of moves at every rating, while humans range from 11% at 1000 down to 2% at
   2200. One reply of lookahead closes little of that gap.
6. **Calculation makes the bots play at different strengths.** Adding a depth-k search's
   verdict ("this move loses N pawns") as a feature, weighted per rating band, improves NLL
   by 0.19 nats (top-1 40.4%). It brings the bots' blunder and mistake rates close to human
   ones (2200: 2.8% vs 2.0% blunders, 45 vs 41 cp mean loss). In 1,080 rated games,
   bots without it play at about 900 Elo whatever rating they imitate. With depth-10
   calculation they rise from about 1080 (1000 band) to 1560 (2200 band). Calculation and
   judgement interact: going from depth 1 to 10 is worth about 70 Elo with a 1000's weights
   and about 330 with a 2200's.

Because the model is linear, it produces exact contrastive explanations of rating gaps, e.g.
*"a 1200 most likely plays Bxc2+; a 2000 prefers Bg6, chiefly because they are more put off
by checks and by losing material."* These are stable across posterior draws (96%) and
refits (94%). Building them taught us that a faithful model does not guarantee faithful
*sentences*: our first renderer stated about half its explanations backwards.

An interactive demo (§7) runs the same Python feature and explanation code in the browser:
pick a rating and a comparison rating, and see what each would play and why. You can also
play against the model sampling moves at a chosen rating.

## 1. Motivation and research questions

Engines search; humans mostly recognise patterns, apply principles and calculate
selectively. Neural models such as Maia (McIlroy-Young et al., 2020) predict human moves
well but give no reasons. We ask what a deliberately simple, interpretable model can say
about human choice, and specifically about how choice changes with skill.

- **RQ1.** How much of human move choice can a small set of interpretable features explain?
- **RQ2.** How do feature weights change with rating, and which changes are credible?
- **RQ3.** Where (phase, quiet vs tactical positions) do principles matter beyond tactics?
- **RQ4.** Are the resulting explanations, including rating contrasts, stable and faithful?
- **RQ5.** Is there structure in choice beyond rating and phase (latent styles), and does it
  persist within a game?
- **RQ6.** If the model is rewritten as a position evaluator, does letting it look one
  reply ahead predict human moves better, and more so for stronger players?
- **RQ7.** How strong are the model bots in actual games, and how much do calculation
  depth and rating-specific judgement each contribute?

Hypotheses were recorded before any results (design doc): H1, tactics dominate outside
quiet openings; H2, the weight on material and the penalty for hanging pieces rise with
rating; H3, weaker players prefer checks, captures and forward moves and avoid retreats.
H4–H6 (latent styles, §4.6) were added before the M7 fits: H4, a per-decision mixture
improves NLL slightly (0.01–0.03 nats); H5, a player's style persists within a game; H6, the
styles are interpretable and their mix shifts with rating. S1 and H7–H9 (lookahead, §4.7)
were added before the M9 fits: S1, the evaluator rewrite loses at most 0.02 nats; H7, one
reply of lookahead improves NLL; H8, the gain and the share of depth-1 decisions grow with
rating; H9, static capture estimates lose weight relative to material once the reply is
played out. H10–H13 (calculation and playing strength, §4.8) were added before the M10 fits:
H10, a depth-k calculation feature improves NLL, more so for larger k; H11, its weight rises
with rating, more steeply at deeper k; H12, it calibrates the bot's blunder rate to within
1.5 points of humans in every band; H13, bots with calculation get stronger with band and
depth, and bots without it do not.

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
  was used once for the M2–M6 numbers, and once more for the two M7 models frozen on
  validation (§4.6).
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
    Because it marks only queen promotions, this makes the model prefer *under*promotion:
    on validation its top move is an underpromotion in 43 of the 117 positions where
    promotion is possible (humans: 1). This was found by playing with the demo. Adding an
    `underpromotes` indicator fixes it (43 → 0; NLL on those positions 2.53 → 1.88), but it
    is not propagated to the reported models (§6).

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
- This suggested an explicit mixture model, which §4.6 confirms: it is worth 0.10–0.12
  nats on test.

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

### 4.6 Latent styles (RQ5, H4–H6)

The positions are about five sampled plies per player per game, not consecutive moves, so
the planned HMM over plans is not identifiable. Instead, a latent class z selects the
weights, P(a | s) = Σ_k π[b, k] softmax(w[k, p] · x). z is either redrawn at each decision
or fixed for one player through one game. In the *styles-only* variant, the weights are
shared by all bands and rating enters only through the mix π[b]. In the *hybrid*
variant, band × phase base weights get shared style offsets. Fits are direct L-BFGS on the
marginal likelihood, on train. K, level and variant were chosen on validation, and the two
frozen models were scored once on test.

| Test split | NLL | Gain vs TPx [90% CI] | Top-1 | Top-3 |
| --- | --- | --- | --- | --- |
| TPx (per band × phase, no mixture) | 2.188 | — | 0.357 | 0.638 |
| Styles-only per-decision mixture, K = 4 | 2.092 | 0.096 [0.091, 0.101] | 0.384 | 0.653 |
| Hybrid per-decision mixture, K = 8 | **2.065** | 0.124 [0.119, 0.129] | **0.388** | **0.658** |

- **H4 holds, at five times the predicted size.** On validation, NLL falls steadily with K
  (2.130, 2.104, 2.089, 2.074, 2.065 for K = 2, 3, 4, 6, 8) with no plateau. This points to
  continuous heterogeneity in how sharply and on what players decide, which a
  random-coefficients logit would model directly. It is the same phenomenon that made the
  posterior predictive beat the plug-in in §4.4.
- **Rating as a mix of shared styles.** Styles-only matches the hybrid (K = 4: 2.091 vs
  2.089 on validation). Band-specific weights *without* a mixture are worth only 0.007
  nats over a rating-blind model. Most of what separates ratings can be stated as how often
  each shared style is used.

![Style mix by rating](../results/m7/mix_by_rating_decision.png)

- **The styles (K = 4, styles-only; labels are ours).** Matched classes correlate at 0.90
  across random starts.
  - *Careful*: the largest material weights (SEE +5.0, hanging −4.4) and restricting the
    opponent's mobility. The most accurate class alone (top-1 0.36).
  - *Diffuse*: small weights everywhere. Its move distribution has 2.47 nats of entropy,
    vs 1.6–1.7 for the others and 3.31 for uniform.
  - *Principled*: centre control, rescuing attacked pieces, threats, no early queen.
  - *Active*: advancing, threats, avoiding captures.
- **How the mix changes with rating.** π is free per band, yet the diffuse share falls
  monotonically (0.20 → 0.06) and the careful share rises (0.36 → 0.48). Class membership
  does not vary with clock time, phase, or tactical vs quiet position.
- **H5 is not supported.** A class fixed per player-game fits worse (validation 2.13–2.15
  vs 2.09 per decision). Conditioning on the player's other moves in the game makes the
  prediction worse than the prior (2.159 vs 2.133), although less so than conditioning on a
  random game (persistence +0.013 [0.007, 0.018] nats). A mixed-membership layer
  (θ_game ~ Dirichlet(α π_b), α fitted on train) picks α = 40 against about 4 other moves,
  effectively no persistence: gain 0.0001 [−0.0004, 0.0002]. With five sampled moves per
  player-game, the honest conclusion is that within-game style is not detectable here.
- **H6 is partly supported.** The classes are interpretable and the mix shifts cleanly with
  rating. But the split is not the "materialist vs positional" one we guessed, and the
  most skill-sensitive class is a diffuse mode.

The mixture is less explainable than the single logit. A mixture's preference between two
moves is not a sum of feature terms, so the demo and the §4.5 explanations still use the
hierarchical v2 model.

### 4.7 Lookahead (RQ6, S1, H7–H9)

*Validation only; a band-stratified subsample. `results/m9/`.*

**Model.** Features are split into move habits ψ(s, a) (piece moved, capture, check,
castling, ...) and position features φ(t) of any position, from the root mover's view
(material, the best capture for the side to move, threats, mate-in-1, and own-minus-opponent
centre control, mobility, king safety, pawn structure, development). With V_b(t) = v_b·φ(t):

    d0:  Q(s, a) = r_b·ψ(s, a) + V_b(s_a)
    d1:  Q(s, a) = r_b·ψ(s, a) + softmin_τ_b { V_b(s_{a a'}) : every legal reply a' }
    mix: P = π_b·P_d0 + (1 − π_b)·P_d1, with the same r_b and v_b at both depths

softmin_τ(x) = −τ log mean exp(−x/τ) interpolates between a best-reply opponent (τ → 0)
and a random one. Replies are full width (about 1,000 reply positions per position), so
no fitted model prunes the tree. This follows van Opheusden et al. (2023), who fitted a
feature-based evaluator plus search to human four-in-a-row play and found planning depth
rising with expertise. Data: 4,000 train and 1,000 validation positions per band (29.2M
reply positions), weights per band, L2 = 1e-4.

| Model | Validation NLL | Top-1 |
| --- | --- | --- |
| v1 features, per band, same positions | 2.234 | 34.6% |
| d0 | 2.244 | 35.0% |
| d1 | 2.222 | 35.9% |
| control: d0 mixed with a rescaled d0 | 2.215 | 35.1% |
| mix | 2.171 | 36.2% |

![Lookahead gain by band](../results/m9/lookahead_by_band.png)

- **S1 holds.** The evaluator rewrite costs 0.010 [0.003, 0.017] nats against v1.
- **H7 is supported.** d1 beats d0 by 0.022 [0.008, 0.038] (90% game bootstrap).
- **H8 is half supported.** The d1 − d0 gain grows with rating, by +0.012 per band [0.005,
  0.020]. It is about zero for 1000–1599 and +0.03 to +0.05 above. The share of depth-1
  decisions in `mix` is flat (0.51–0.60), so stronger players are not deep *more often*.
  When the depth-1 component is used, it fits them better.
- **A control.** In §4.6 any two-component mixture gained about 0.1 nats, largely by
  pairing a sharp and a diffuse component. The control below was added after seeing
  `mix`, as a robustness check. It mixes d0 with a rescaled copy of itself, with the same
  parameter count, and gains 0.029; its diffuse share falls with rating (14% → 3%), as in
  §4.6. `mix` beats the control by 0.044 [0.032, 0.056], and that margin also grows with
  rating: −0.02 at 1000 and +0.08 to +0.09 at 2000–2200.
- **Where.** In tactical positions, lookahead hurts for 1000–1599 (−0.035 [−0.069,
  −0.001]) and helps for 1600–2399 (+0.037 [−0.001, 0.070]). The largest gain is strong
  players in middlegames (+0.073). There is none in openings.
- **H9 (descriptive).** With lookahead the `material` weight grows (3.3 → 4.1
  standardised) while the static `swing` weight barely moves, as predicted.

**Does the bot now play like a human?** No: it still blunders far too often. On the 7,000
validation positions with Stockfish scores for every legal move (`blunders.md`), we
compare how often humans play a move that loses ≥ 3 pawns with the probability each model
puts on such moves:

| Band | Humans | v1 | d0 | d1 | mix |
| --- | --- | --- | --- | --- | --- |
| 1000 | 11.0% | 16.5% | 16.7% | 16.0% | 14.7% |
| 1600 | 5.8% | 13.4% | 13.7% | 12.5% | 11.5% |
| 2200 | 2.0% | 14.1% | 14.1% | 11.7% | 11.6% |

![Blunder rates](../results/m9/blunders.png)

Human blunder rates fall five-fold with rating; every model's is nearly flat. The models
are calibrated in aggregate but not by move quality: they cannot tell which unclear moves
lose material two or more moves later, so they spread probability over them. The NLL
comparison replicates on this second sample (mix best in every band; d1 > d0 from 1600 up).

**Reading.** The data support "stronger players behave more like one-reply calculators",
with the same evaluator. But one reply is a small part of what separates a 2200 from a
1000. A rating-appropriate bot needs deeper or more selective calculation, which full-width
search cannot afford (about 0.4 s per position at depth 1 and about 30× that at depth 2).

### 4.8 Calculation and playing strength (RQ7, H10–H13)

*Validation and games. `results/m10/`.*

§4.7 left the bots blundering as often at 2200 as at 1000. A diagnosis on the
Stockfish-scored positions showed why: of the 11.7% of probability the depth-1 model puts
on moves losing ≥ 3 pawns at 2200, 10.4 points are on losses that neither the move's own
features nor one reply of lookahead can show. Humans avoid exactly those more as rating
rises (7.9% → 1.7%). So we add an explicit calculation module. A Stockfish search of
depth k scores every legal move, and its verdict enters the logit as two named
features, `loss_k` (pawns lost vs the best move, clipped at 15) and `blunder_k`
(≥ 3 pawns), with weights per band:

    U(a) = w_b · x(s, a) + c_b · loss_k(s, a) + d_b · blunder_k(s, a)

The principle features keep their meaning. The calculation module is a black box, but its
role is explicit: one feature, one weight per rating, and a refutation line that can be
shown. Data: 1,500 train and 1,000 validation Stockfish-scored positions per band.
Blunders are always judged at depth 10.

| Model | Validation NLL | Top-1 | Gain vs v1 [90%] |
| --- | --- | --- | --- |
| v1 (same positions) | 2.249 | 34.2% | – |
| + depth 1 | 2.094 | 39.0% | 0.155 [0.140, 0.169] |
| + depth 2 | 2.059 | 39.5% | 0.190 [0.176, 0.205] |
| + depth 4 | 2.059 | 39.9% | 0.190 [0.173, 0.206] |
| + depth 10 | 2.054 | 40.4% | 0.195 [0.179, 0.213] |

![Calculation](../results/m10/calculation.png)

- **H10 partly supported.** Calculation helps a lot at every depth, but the gain
  saturates at depth 2. Depth 10 over depth 2 helps most at 2200 (+0.049 [−0.007, 0.102])
  and not at 1000–1200. That is suggestive, not significant.
- **H11 mostly supported.** Aversion per pawn lost roughly triples from 1000 to 2200 at
  every depth, with a jump between 1400 and 1600. The depth-1 weight levels off above
  1800, while deeper weights keep rising. Strong players act on what deeper search shows.
- **H12 mostly supported.** The blunder rate of a bot sampling from the depth-10 model is
  within 1.5 points of humans in five of seven bands (2200: 2.8% vs 2.0%). At 1000–1200 the
  bot is now slightly *too careful* (9.1% vs 11.0%). Smaller mistakes match too: at 2200,
  13.2% of moves lose ≥ 1 pawn (humans 11.2%; v1 36%), with mean loss 45 vs 41 cp.

**Games.** Fifteen bots (v1 and depths 1, 2, 4, 10, at the 1000, 1600 and 2200 bands)
each played 30 games against Stockfish 19 anchors at UCI_Elo 1320, 1600 and 2000
(UCI_LimitStrength, 0.1 s per move) and 6 against every other bot. That makes 1,080 games;
the bots sample their moves. Ratings come from a joint Bradley–Terry fit with the anchors
fixed. Bot-vs-bot games place the weak bots, which lose almost every game to the
weakest anchor.

| Bot | 1000 band | 1600 band | 2200 band |
| --- | --- | --- | --- |
| v1 | 884 [795, 950] | 1037 [971, 1102] | 898 [818, 964] |
| + depth 1 | 1007 [945, 1065] | 1118 [1048, 1174] | 1224 [1170, 1284] |
| + depth 2 | 1047 [985, 1117] | 1294 [1238, 1361] | 1484 [1416, 1560] |
| + depth 4 | 1118 [1049, 1184] | 1379 [1309, 1437] | 1469 [1407, 1534] |
| + depth 10 | 1076 [998, 1131] | 1411 [1325, 1505] | 1558 [1491, 1630] |

![Elo](../results/m10/elo.png)

- **H13 supported.** Without calculation, the bots are about equally weak whatever band
  they imitate (about 900 Elo). This explains why a 1200 player beat the demo's "2200". With
  calculation, strength rises with band at every depth.
- **Calculation and judgement interact.** With a 1000's weights, depth 1 → 10 is worth
  about 70 Elo. With a 2200's weights it is worth about 330. Conversely, at depth 10, moving
  from 1000 to 2200 weights is worth about 480. A deep search helps only a player who acts
  on it, which here is a fitted, rating-specific weight.
- **Still short of the label.** The "2200" bot rates about 1560 on Stockfish's nominal
  scale, although its per-move quality is close to a 2200 human's. Two explanations
  remain and we cannot separate them. Lichess rapid ratings sit well above
  engine-calibrated Elo at these levels, and anchor Elos at 0.1 s per move are nominal.
  Also, a per-move model treats mistakes as independent, while human errors cluster.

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
- **Ceiling.** At about 36% top-1 (39% for the mixture), the model is far from Maia's ~50%.
  Its value is interpretability, not accuracy.
- **Latent styles.** Most mixture fits stopped at the 300-iteration cap, so the NLLs are
  slight underestimates. K was not pushed beyond 8. Style persistence was tested with only
  about five non-consecutive moves per player-game. Class labels are interpretations.
- **Lookahead.** M9 uses a 28k/7k subsample (memory for reply features), one reply of
  full-width lookahead, weights per band only, and no test-split evaluation yet. The
  `mixscale` control was added after seeing the `mix` result. `swing` and `threat` change
  meaning with the side to move, so weight comparisons across depths are descriptive.
- **Calculation and games.** The calculation module is Stockfish, a black box; only its
  role is interpretable. Stockfish "depth" is nominal (extensions, pruning). Fits use the
  1,500-per-band scored subsample. Elo is on Stockfish's nominal UCI_Elo scale at 0.1 s per
  move, not on the Lichess scale. Bots sample from fixed weights (no posterior draws).
  No test-split evaluation of M9 or M10 yet.
- **Known feature bug.** The underpromotion artefact (§4.3) affects 0.4% of positions and
  about 0.004 nats. It is fixed in a side experiment but not in the reported models.

## 7. Interactive demo

`web/` is a static site that runs `src/ecp/features.py`, `explain.py` and a thin
`web_api.py` in the browser with Pyodide, using 100 posterior draws of the v2 weights
(0.29 MB). There is no JavaScript port of the model, so the demo computes exactly the
features and explanations reported here.

- **Explore.** For any position (board, FEN, or a gallery of validation positions where
  1200 and 2000 disagree for a credible reason), it shows the likely moves at two chosen
  ratings, each move's probability across all ratings, and the rating contrast. Every term
  shows its 90% interval and is flagged when it is not credible or when its weight is set
  mostly by the prior. Clicking a move explains why the comparison rating ranks it above
  or below its top choice.
- **Play the model.** A bot samples moves as a chosen rating would: it draws weights from
  the posterior, then a move from the softmax, so it blunders like the model does. After
  each of your moves, the coach compares it with what the comparison rating would play,
  and says why.

Building the demo was also a test of the model. Its first gallery pick exposed the
underpromotion bug (§4.3), which no aggregate metric had flagged.

## 8. Future work

- **A transparent calculation module.** Replace Stockfish in §4.8 with our own evaluator
  (§4.7) plus a selective search, and see how much of the strength curve survives.
- **A demo bot with calculation.** Ship a WebAssembly Stockfish with the demo so the Play
  mode uses the §4.8 bots, and let the coach show refutation lines. This needs an engine
  build whose scores match those the weights were fitted on.
- **Human anchors.** Rate the bots against human players, or Lichess-rated bots, to tie the
  Elo scale to Lichess ratings.
- **Selective, human-like search.** Fit a depth that depends on the position (deeper
  in forcing lines), as van Opheusden et al. do with best-first search.
- **What wins vs what players value.** Fit the same position features to game *results*
  by rating, and contrast that "true" value with the preferences revealed by choices.

- A random-coefficients (continuous mixed) logit, motivated by §4.4 and §4.6, with
  explanations that account for the mixture.
- Denser, consecutive moves per game to test style persistence and plan dynamics (HMM).
- A v2 feature set: an underpromotion indicator, SEE-aware promotion, and a less ad-hoc
  king-safety measure.
- Maia-2 run on the same test split for a like-for-like ceiling.
- A small human evaluation of rating-contrast explanations with club players.

## References

- McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior.
- Train, K. (2009). *Discrete Choice Methods with Simulation*, 2nd ed.
- McIlroy-Young, R. et al. (2020). Aligning superhuman AI with human behavior: chess as a model system. KDD.
- Tang, Z. et al. (2024). Maia-2: A unified model for human-AI alignment in chess. NeurIPS.
- Regan, K. & Haworth, G. (2011). Intrinsic chess ratings. AAAI.
- Gelman, A. et al. (2013). *Bayesian Data Analysis*, 3rd ed.
- Blei, D., Kucukelbir, A. & McAuliffe, J. (2017). Variational inference: a review for statisticians. JASA.
- Greene, W. & Hensher, D. (2003). A latent class model for discrete choice analysis. Transportation Research B.
- Blei, D., Ng, A. & Jordan, M. (2003). Latent Dirichlet allocation. JMLR.
- van Opheusden, B., Kuperwajs, I., Galbiati, G., Bnaya, Z., Li, Y. & Ma, W. J. (2023). Expertise increases planning depth in human gameplay. Nature 618, 1000–1005.
- Jacovi, A. & Goldberg, Y. (2020). Towards faithfully interpretable NLP systems. ACL.
