---
tags:
  - ai-generated
source: "Project code and docs (src/ecp/lookahead.py, src/ecp/depth.py; docs/report.md §4.7; docs/design.md §3.4); van Opheusden et al. (2023), Nature 618, as cited in the report"
---

> [!summary] Short Version
> - To let the model look ahead coherently, we rewrite it as **move habits + a position evaluator**: $Q(s, a) = \mathbf{r}_b \cdot \boldsymbol{\psi}(s, a) + V_b(s_a)$, where $V_b$ scores any position
> - Depth 1 evaluates the position after **every reply** and combines them with a **softmin**, a soft "assume the opponent finds a good reply", with a temperature $T_b$ for how good the opponent is assumed to be
> - The same evaluator weights are used at both depths, so lookahead adds no new judgement, only calculation
> - Result: one reply of lookahead describes 1600+ players better (+0.03 to +0.05 nats) and 1000–1599 players not at all
> - But the bots still blundered at the same rate at every rating: the losses they missed were deeper than one reply (see [[ECP-Calculation]])

```table-of-contents
```

See [[ECP-Notation]]. Builds on [[ECP-ConditionalLogit]], [[ECP-Mixtures]] and [[ECP-Evaluator]] (the full feature lists, fitting and how to explain a depth-1 score).

# Overview

## What Is It?

- The base model scores a move by its features: "wins a pawn", "gives check"
- A human also asks "and then what can they do?"; the base model can only approximate that with fixed features like `hangs_value`
- Lookahead means: play the move, consider every reply, and judge the move by the positions the opponent can reach
- To do that we need a score for **positions**, not just moves; hence the rewrite into a position evaluator

## Why Do We Care?

- Asks a research question directly: does "calculating one move deeper" describe stronger players better?
- Follows van Opheusden et al. (2023), who fitted a feature-based evaluator plus search to human four-in-a-row play and found planning depth rising with expertise
- Interpretable by construction: the evaluator is a weighted sum of named position features, and the reply that drives a move's value can be shown

# Method

## Why the Rewrite

- The original features are *changes caused by a move*; you can't apply them to "the position after the reply" in a consistent way
- Splitting into two parts fixes that:
    - **Move habits** $\boldsymbol{\psi}(s, a)$: properties of the move itself (piece moved, capture, check, castling, retreat, ...)
    - **Position features** $\boldsymbol{\phi}(t)$: properties of any position $t$ (material, best capture available, threats, mate-in-1, and own-minus-opponent centre control, mobility, king safety, pawn structure, development)
- Position features are always from the **root mover's perspective** ("us"), whoever is to move in $t$; so "material +2" always means *we* are 2 up
- $V_b(t) = \mathbf{v}_b \cdot \boldsymbol{\phi}(t)$ is then a rating-specific position evaluator, like a tiny hand-crafted engine evaluation with learned weights

## Depth 0

$$Q_0(s, a) = \mathbf{r}_b \cdot \boldsymbol{\psi}(s, a) + V_b(s_a), \qquad P(a \mid s) = \text{softmax}_a\, Q_0(s, a)$$

- Score the move's habits plus the position it creates
- Nearly the same model as v1 (costs 0.010 nats against v1, the pre-registered check S1)

## Depth 1 and the Softmin

$$Q_1(s, a) = \mathbf{r}_b \cdot \boldsymbol{\psi}(s, a) + \text{softmin}_{T_b} \big\{ V_b(s_{a a'}) : a' \in A(s_a) \big\}$$

$$\text{softmin}_T(x_1, \dots, x_m) = -T \log \frac{1}{m} \sum_{j=1}^{m} e^{-x_j / T}$$

- The opponent moves next, so we care about the *worst* positions they can reach for us
- A hard min assumes a perfect opponent; humans don't assume that, and don't calculate perfectly either
- The **softmin** interpolates:
    - $T \to 0$: the smallest term dominates the sum, so it becomes $\min_j x_j$ (a best-reply opponent)
    - $T \to \infty$: $e^{-x_j/T} \approx 1 - x_j/T$, so $-T \log(1 - \bar{x}/T) \approx \bar{x}$, the **mean** (a random opponent)
- $T_b$ is fitted per band, so how pessimistic each rating is about the opponent's reply is learned
- **Full width**: every legal reply is evaluated, about 1,000 reply positions per position (29M in total), so no fitted model decides which replies to consider

## The Mix and the Control

- **Mix**: $P = \pi_b \, P_{d0} + (1 - \pi_b)\, P_{d1}$, a two-component mixture (see [[ECP-Mixtures]]) where the components differ only in depth, with the **same** $\mathbf{r}_b, \mathbf{v}_b$
    - $\pi_b$ = share of decisions made without looking ahead
- **Control** (`mixscale`, added after seeing `mix`): mixes depth 0 with a rescaled copy of itself, same parameter count
    - Why needed: any sharp + diffuse mixture gained ~0.1 nats in M7, so `mix` beating d0 could be "mixture benefit", not lookahead
    - `mix` beats the control by 0.044, and the margin grows with rating, so the depth-1 component is doing real work

# Project Results

| Model | Validation NLL | Top-1 |
|:--|:--|:--|
| v1 features, same positions | 2.234 | 34.6% |
| Depth 0 | 2.244 | 35.0% |
| Depth 1 | 2.222 | 35.9% |
| Control (`mixscale`) | 2.215 | 35.1% |
| Mix | 2.171 | 36.2% |

- Depth 1 beats depth 0 by 0.022 overall (H7); the gain grows by +0.012 per band, ~0 below 1600 and +0.03 to +0.05 above (H8, half supported)
- The depth-1 share in `mix` is flat across ratings (0.51–0.60): stronger players don't look ahead *more often*, but when they do, depth 1 fits them better
- In tactical positions lookahead *hurts* for 1000–1599 and helps for 1600+
- **Blunders**: humans' rate of moves losing ≥ 3 pawns falls from 11% (1000) to 2% (2200); every M9 model stays at 12–17% at all ratings
    - The models are calibrated overall but not by move quality: most of the missed losses are 2+ moves deep, invisible to one reply

> [!warning]
> - Full-width depth 2 would cost ~30× more than depth 1 (about 0.4 s per position at depth 1), so deeper lookahead with this approach is out of reach; this is what motivated plugging in Stockfish for calculation (see [[ECP-Calculation]])

# Full Worked Example

- Move $a$ has 3 replies, with evaluator values (for us, roughly in pawns) $V = (+1.0, +0.5, -3.0)$
    - Replies 1 and 2 are harmless; reply 3 wins a piece from us
- Hard min $= -3.0$, mean $= -0.5$

---

**$T = 1$**

- $e^{-x/T}$: $e^{-1} = 0.368$, $e^{-0.5} = 0.607$, $e^{3} = 20.09$
- Mean $= 21.06 / 3 = 7.02$
- softmin $= -1 \cdot \log 7.02 = -1.95$

---

**$T = 0.3$** (opponent assumed strong)

- $e^{-x/0.3}$: $0.036$, $0.189$, $e^{10} = 22026$
- Mean $= 7342$, $\log 7342 = 8.90$
- softmin $= -0.3 \cdot 8.90 = -2.67$, close to the hard min

---

**$T = 5$** (opponent assumed weak)

- $e^{-x/5}$: $0.819$, $0.905$, $1.822$
- Mean $= 1.182$, $\log 1.182 = 0.167$
- softmin $= -5 \cdot 0.167 = -0.84$, close to the mean

---

- Thus a low-$T$ band sees move $a$ as about −2.7 (avoids it), a high-$T$ band as about −0.8 (barely worried); $T_b$ is "how much do I fear the refutation?"
