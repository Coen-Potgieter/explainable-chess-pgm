---
tags:
  - ai-generated
source: "Project code and docs (scripts/play_m10.py fit_ratings; docs/report.md §4.8, §6). General points on Elo and Bradley–Terry written from knowledge"
---

> [!summary] Short Version
> - **Elo** models the chance that $i$ beats $j$ as a logistic function of the rating gap: 400 points ≈ 10-to-1 odds
> - That's the **Bradley–Terry** model, ie. logistic regression on pairs (a two-option conditional logit)
> - Ratings are only defined up to a shift, so some players need fixed ratings: the **anchors** (Stockfish at UCI_Elo 1320, 1600, 2000)
> - All 1,080 games are fitted jointly by maximum likelihood, so bot-vs-bot games link bots too weak to ever beat an anchor
> - The scale is Stockfish's nominal one at 0.1 s per move, not Lichess's

```table-of-contents
```

See [[ECP-Notation]]. Related to [[ECP-ConditionalLogit]].

# Overview

## What Is It?

- Each player has one number; the bigger the gap, the more lopsided their results
- Fitting ratings from games is the reverse problem: find the numbers that best explain who beat whom
- The usual Elo is updated game by game; here we fit all games at once, which is cleaner when every game is available

## Why Do We Care?

- NLL says how well a model predicts human moves, not how well it *plays*; games answer the second question
- It's how we found that bots without calculation all play at ~900 Elo, whatever rating they imitate

# Method

## The Model

$$E_{ij} = P(i \text{ beats } j) = \frac{1}{1 + 10^{-(R_i - R_j)/400}} = \sigma\big(\kappa (R_i - R_j)\big), \qquad \kappa = \frac{\ln 10}{400}$$

- $\sigma$ is the logistic function, so this is logistic regression whose only "feature" is the rating gap
- Equivalently a conditional logit over two options ("$i$ wins", "$j$ wins") with utilities $\kappa R_i$ and $\kappa R_j$; only the difference matters, exactly as in [[ECP-ConditionalLogit]]
- Gaps: 0 → 50%, 100 → 64%, 200 → 76%, 400 → 91% (10:1 odds)

## Fitting

- Log-likelihood over games $g$ between $i_g$ and $j_g$, with $i$'s score $y_g \in \{0, \tfrac{1}{2}, 1\}$:

$$\log L = \sum_g \Big[ y_g \log E_{i_g j_g} + (1 - y_g) \log (1 - E_{i_g j_g}) \Big]$$

- Draws count as half a win and half a loss: a simple approximation rather than a separate draw model
- **Anchors**: adding the same constant to everyone leaves every $E_{ij}$ unchanged, so the data only pins down differences; fixing the Stockfish levels at 1320, 1600, 2000 sets the scale's zero
- **Weak prior** $R \sim \mathcal{N}(1500, 1000^2)$: a player who loses every game has an MLE of $-\infty$ (lower is always more likely); the prior keeps it finite while barely affecting anyone with mixed results (see [[ECP-BayesianBasics]] for priors as penalties)
- Optimised with L-BFGS; intervals from 200 bootstrap resamples of the games (see [[ECP-Evaluation]])

## Why the Round Robin

- The first design played bots only against anchors, but no-calculation bots lost every game to the weakest anchor (1320), so their ratings were only "below 1320 by an unknown amount"
- Bot-vs-bot games fix this: weak bot A loses to anchor, but scores 50% against bot B, who scores 20% against the anchor; the chain of comparisons places A
- This only works because the joint fit uses every game at once

> [!warning] What the Numbers Mean
> - Ratings are on Stockfish's nominal `UCI_Elo` scale with 0.1 s per move, which isn't calibrated to Lichess ratings
> - The "2200" bot rating ~1560 might be a scale offset, or a real gap from human mistakes clustering in bad positions (a per-move model treats errors as independent); we can't separate the two without human opponents
> - Bradley–Terry assumes one number captures strength (if A beats B and B beats C, A beats C); style matchups can break that

# Full Worked Example

- A bot scores 4 out of 30 against the 1320 anchor and plays no one else
- MLE: set the predicted score equal to the observed one, $E = 4/30 = 0.133$
    - Why: the derivative of $\log L$ w.r.t. $R$ is $\kappa \sum_g (y_g - E)$, which is zero when $E$ equals the average score
- Invert the Elo curve: $R_{\text{bot}} - 1320 = -400 \log_{10}\frac{1 - 0.133}{0.133} = -400 \log_{10} 6.5 = -400 \cdot 0.813 = -325$
- So $R_{\text{bot}} \approx 995$
- With 0 out of 30, the same formula gives $-400 \log_{10}(\infty) = -\infty$, which is the case the prior and the round robin handle
