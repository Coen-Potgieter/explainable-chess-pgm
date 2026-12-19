---
tags:
  - ai-generated
source: "Project code and docs (scripts/run_m10.py; results/m10/calc_weights.csv; docs/report.md §4.8; docs/design.md §3.5)"
---

> [!summary] Short Version
> - The bots blundered because their features can't see losses more than one move deep; so we add **calculation** as a feature: how many pawns a Stockfish search of depth $k$ says each move loses
> - Model: $U(a) = \mathbf{w}_b \cdot \mathbf{x}(s, a) + c_b\, \ell_k(s, a) + d_b\, \beta_k(s, a)$, with per-band weights on "pawns lost" and "loses ≥ 3 pawns"
> - Because the blunder indicator is a feature, MLE's moment matching makes the bot's blunder rate match humans' **by construction** (on training data)
> - Result: 0.19 nats better, top-1 40.4%, blunder rates near human; aversion per pawn lost roughly triples from 1000 to 2200
> - The search is a black box (Stockfish); only its *role* is interpretable: one feature, one weight per rating

```table-of-contents
```

See [[ECP-Notation]]. Builds on [[ECP-ConditionalLogit]] and [[ECP-Lookahead]].

# Overview

## What Is It?

- Split "playing chess" into two parts a coach would recognise:
    1. **Calculation**: what happens if I play this? (Stockfish provides it, to depth $k$)
    2. **Judgement**: how much do I care about what the calculation says, and about everything else? (the fitted weights)
- A 1000 and a 2200 can be shown the same calculation and still choose differently, because they weight it differently
- That separation is what allows the experiment "same judgement, more calculation" and vice versa

## Why Do We Care?

- At 2200, 10.4 of the depth-1 model's 11.7 points of blunder probability were on losses that no feature and no single reply could reveal; more weight tuning couldn't fix that
- Gives the first bots whose playing strength rises with the rating they imitate (see [[ECP-EloRatings]])

# Method

## The Features

- Stockfish at depth $k$ scores every legal move (MultiPV over all moves)
- $\ell_k(s, a)$ = pawns the move loses compared with the best move, clipped to $[0, 15]$
    - Clipped so that "mate" (huge scores) doesn't dominate the fit
- $\beta_k(s, a) = \mathbb{1}[\ell_k \ge 3]$, a blunder indicator
- Weights $c_b, d_b$ per band; the 34 original features keep their meaning
- Depths $k \in \{1, 2, 4, 6, 10\}$ are fitted as separate models to see how much calculation describes each band
- Note Stockfish "depth" is nominal: its search extends forcing lines and prunes others

## Why the Blunder Rate Is Calibrated

- Recall the conditional logit's gradient from [[ECP-ConditionalLogit]]: at the MLE, for every feature, the model's expected feature value matches the observed average
- With per-band weights, this holds per band, so for the indicator $\beta_k$:

$$\sum_{n \in b} \mathbb{E}_{P}\big[\beta_k(s_n, a)\big] = \sum_{n \in b} \beta_k(s_n, a^*_n)$$

- ie. the bot's expected rate of depth-$k$ blunders equals the human rate in each band, on training data (up to the small L2 penalty)
- The report judges blunders at depth 10, so this is exact for the depth-10 model and approximate for shallower ones; validation rates are then a genuine out-of-sample check
- The same applies to $\ell_k$: the bot's mean pawns lost matches humans', hence mean centipawn loss 45 vs 41 at 2200

## Interpreting the Weights

- Unstandardised depth-10 weights from the fit:

| Band | $c_b$ per pawn lost | $d_b$ for loss $\ge 3$ |
|:--|:--|:--|
| 1000 | −0.44 | +0.57 |
| 1600 | −0.76 | +0.83 |
| 2200 | −1.34 | +2.11 |

- $c_b$: aversion per pawn lost roughly triples with rating, with a jump between 1400 and 1600
- $d_b$ is **positive**: once a move loses 3+ pawns, it's penalised less than the per-pawn rate implies; aversion grows less than linearly with the size of the loss
    - One reading (not tested): moves losing 3+ pawns are often in positions that are already lost or messy, where humans stop discriminating between big losses

> [!warning] Non-Monotone Penalty
> - With the 1000 weights, losing 3 pawns scores $3(-0.44) + 0.57 = -0.75$, better than losing 2 ($-0.87$)
> - So these weights are a good fit, not a coherent "utility of material"; don't read them as a value function

# Project Results

| Model | Validation NLL | Top-1 |
|:--|:--|:--|
| v1 (same positions) | 2.249 | 34.2% |
| + depth 1 | 2.094 | 39.0% |
| + depth 2 | 2.059 | 39.5% |
| + depth 10 | 2.054 | 40.4% |

- Most of the gain arrives by depth 2; depth 10 over 2 helps most at 2200 (suggestive, not significant)
- The depth-1 weight levels off above 1800, while deeper weights keep rising: strong players act on what deeper search shows
- Blunder rate of the depth-10 bot is within 1.5 points of humans in 5 of 7 bands (2200: 2.8% vs 2.0%); at 1000–1200 it's slightly too careful

# Full Worked Example

- A position where the best move loses nothing, and three alternatives lose 1, 3 and 9 pawns at depth 10
- Other features equal, so only the calculation terms differ
- Utility relative to the best move: $c_b \ell + d_b \mathbb{1}[\ell \ge 3]$

| Move loses | 1000 utility | 1000 odds vs best | 2200 utility | 2200 odds vs best |
|:--|:--|:--|:--|:--|
| 0 | 0 | 1 | 0 | 1 |
| 1 pawn | −0.44 | 0.65 | −1.34 | 0.26 |
| 3 pawns | −0.75 | 0.47 | −1.90 | 0.15 |
| 9 pawns | −3.37 | 0.034 | −9.91 | 0.00005 |

- Odds vs best $= e^{\text{utility}}$, eg. $e^{-0.75} = 0.47$
- Reading: a 1000 plays the 3-pawn blunder about half as often as the best move (given equal everything else); a 2200 about a seventh as often
- And the interaction behind the Elo results: deeper calculation only changes the bot's play if $c_b$ is large enough to act on what it reveals; with a 1000's small $c_b$, better calculation changes little
