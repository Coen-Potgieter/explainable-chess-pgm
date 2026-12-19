---
tags:
  - ai-generated
source: "Project docs (docs/report.md §4.4, §4.6; docs/design.md §3.3; src/ecp/mixture.py). General theory written from knowledge, not checked against a text: cross-check with Train, Discrete Choice Methods with Simulation (2nd ed.), ch 6 (mixed and latent class logit), and Bishop, Pattern Recognition and Machine Learning, ch 9"
---

> [!summary] Short Version
> - A **mixture of conditional logits**: each decision is made in one of $K$ hidden "styles", each with its own weights, and we never observe which
> - The likelihood sums over the styles: $P(a \mid s, b) = \sum_k \pi_{b,k} \, P(a \mid s, \mathbf{w}_k)$
> - In the **styles-only** model the styles are shared by all ratings, and rating only changes **how often** each style is used ($\pi_b$)
> - Result: 0.10–0.12 nats better than the per-band model on test; the "diffuse" style falls from 20% of decisions at 1000 to 6% at 2200
> - Costs: classes can be unidentifiable, and a mixture's preferences aren't a sum of feature terms, so explanations still use the single logit

```table-of-contents
```

See [[ECP-Notation]]. Builds on [[ECP-ConditionalLogit]].

# Overview

## What Is It?

- Think of one player at different moments: sometimes calculating carefully, sometimes playing on autopilot, sometimes "just making a move"
- A single logit forces one set of weights to cover all those moments, so it ends up as a blurry average
- A mixture says: each decision comes from one of $K$ modes, each a full conditional logit with its own weights; we don't know which mode was active, so we average over them weighted by how common each is
- It's a **latent variable model**: the style $c$ is a hidden node in the graph (see [[ECP-GraphicalModels]])

## Why Do We Care?

- The posterior predictive beat the plug-in in M3 (see [[ECP-HierarchicalPrior]]); that predictive *is* a mixture of logits, which hinted that real heterogeneity was being missed
- It gives a new reading of skill: "rating is a mix of shared decision styles"
- It's the project's stretch goal (latent plans), cut down to what the data can identify

# Method

## The Model

$$P(a \mid s, b) = \sum_{k=1}^{K} \pi_{b,k} \, \frac{\exp(\mathbf{w}_{k} \cdot \mathbf{x}(s, a))}{\sum_{a' \in A(s)} \exp(\mathbf{w}_{k} \cdot \mathbf{x}(s, a'))}$$

- $\pi_{b,k} \ge 0$ with $\sum_k \pi_{b,k} = 1$: how often band $b$ uses style $k$
- Each style $k$ has its own weights $\mathbf{w}_k$ (per phase in practice, $\mathbf{w}_{k,p}$)
- **Styles-only**: $\mathbf{w}_k$ shared by all bands, so rating enters only through $\pi_b$
- **Hybrid**: $\mathbf{w}_{k,b,p} = \mathbf{w}_{b,p} + \delta_{k,p}$, band-specific base weights plus shared style offsets

## Per-Decision vs Per-Game

- **Per-decision**: a fresh style for every move; the likelihood of a player-game's moves is $\prod_t \sum_k \pi_{b,k} \, p_k(a_t)$
- **Per-player-game**: one style for all of a player's moves in a game: $\sum_k \pi_{b,k} \prod_t p_k(a_t)$
    - Note where the sum and product sit: summing *outside* the product means the same $k$ explains every move
- If players really had a persistent style within a game, per-game should fit better; it didn't (validation 2.13–2.15 vs 2.09), so no within-game style was detectable with ~5 sampled moves per player-game
- Why not an HMM over plans: the sampled positions aren't consecutive moves, so transitions between plans can't be identified

## Fitting

- Maximise the **marginal likelihood**, ie. the likelihood with $c$ summed out, using L-BFGS on JAX gradients, from several random starts
- The classic alternative is **EM**: alternate (E) computing each decision's class responsibilities and (M) refitting each class's weights with those responsibilities as case weights; it reaches the same optimum, direct optimisation was just simpler code
- The log-likelihood is no longer concave: different starts can land in different optima, hence several starts and the stability check below

## Responsibilities

- After seeing the move, Bayes' rule gives the posterior over styles for that decision:

$$P(c = k \mid a^*, s, b) = \frac{\pi_{b,k}\, P(a^* \mid s, \mathbf{w}_k)}{\sum_j \pi_{b,j}\, P(a^* \mid s, \mathbf{w}_j)}$$

- This is how one can ask "which style was this move played in?", and the E-step of EM

## Why Mixtures Help: Relaxing IIA

- Recall IIA from [[ECP-ConditionalLogit]]: in a single logit, the odds of $a$ vs $b$ don't depend on which other moves exist
- In a mixture they do, because removing a move renormalises each style differently, then the styles are reweighted
- Practically: a mixture can be sharp in some decisions and loose in others, which a single logit (one fixed sharpness) can't; pairing a sharp and a diffuse component is where much of the gain comes from (this became the M9 `mixscale` control, see [[ECP-Lookahead]])

## Identifiability and Label Switching

- **Label switching**: relabelling the classes ($1 \leftrightarrow 2$) gives the same likelihood, so class numbers mean nothing; compare classes across runs by matching them
- **Identifiability**: different weight settings could fit equally well, making the classes arbitrary
- The check used: refit from different random starts, match classes, and correlate their weights; 0.90 here, so the styles are stable enough to interpret
- Labels ("careful", "diffuse") are our interpretations of the weights, not something the model knows

# Project Results

| Test split | NLL | Gain vs per-band × phase |
|:--|:--|:--|
| Per band × phase, no mixture | 2.188 | — |
| Styles-only, per decision, $K = 4$ | 2.092 | 0.096 |
| Hybrid, per decision, $K = 8$ | 2.065 | 0.124 |

- The four styles-only classes (K = 4):
    - **Careful**: largest material weights, restricting the opponent's mobility; most accurate alone
    - **Diffuse**: small weights everywhere, near-uniform choice (entropy 2.47 nats vs 3.31 uniform)
    - **Principled**: centre control, rescuing attacked pieces, threats, no early queen
    - **Active**: advancing, threats, avoiding captures
- With rating: diffuse share 0.20 → 0.06, careful share 0.36 → 0.48, even though $\pi_b$ was free per band
- NLL keeps falling with $K$ up to 8, suggesting continuous variation in how sharply players decide rather than a few discrete types
- A mixture's preference between two moves isn't a sum of feature contributions, so the demo and explanations still use the single hierarchical logit

# Full Worked Example

- 3 legal moves, 2 styles, with each style's move probabilities already computed by its own softmax

| | $a$ (blunder) | $b$ | $c$ (best) |
|:--|:--|:--|:--|
| Careful, $p_1$ | 0.05 | 0.15 | 0.80 |
| Diffuse, $p_2$ | 0.30 | 0.35 | 0.35 |

- Mixing weights: 1000 band $\pi = (0.6, 0.4)$, 2200 band $\pi = (0.9, 0.1)$

---

**Mixture probabilities of the blunder $a$**

- 1000: $0.6 \cdot 0.05 + 0.4 \cdot 0.30 = 0.03 + 0.12 = 0.15$
- 2200: $0.9 \cdot 0.05 + 0.1 \cdot 0.30 = 0.045 + 0.03 = 0.075$
- Same two styles, different mix, half the blunder rate

---

**Responsibility** after a 1000 plays $a$

- $P(\text{careful} \mid a) = 0.03 / 0.15 = 0.2$, so the blunder shifts belief towards diffuse (0.8, from a prior of 0.4)

---

**Per-game**: the same 1000 plays $a$ twice in one game

- Per-game style: $0.6 \cdot 0.05^2 + 0.4 \cdot 0.30^2 = 0.0015 + 0.036 = 0.0375$, and $P(\text{careful} \mid a, a) = 0.0015 / 0.0375 = 0.04$
- Per-decision: $0.15^2 = 0.0225$
- The per-game model gives the pair of blunders a higher probability (0.0375 vs 0.0225) because it lets one diffuse game explain both; if real games looked like this, per-game would fit better

---

**IIA broken**: remove move $c$

- Renormalise each style over $\{a, b\}$: careful $(0.25, 0.75)$, diffuse $(0.462, 0.538)$
- 1000 mixture: $P(a) = 0.6 \cdot 0.25 + 0.4 \cdot 0.462 = 0.335$, $P(b) = 0.665$, odds $a{:}b = 0.50$
- With $c$ present the odds were $0.15 / (0.6 \cdot 0.15 + 0.4 \cdot 0.35) = 0.15 / 0.23 = 0.65$
- The odds changed, which a single logit can never do
