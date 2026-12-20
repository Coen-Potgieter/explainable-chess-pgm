---
tags:
  - ai-generated
source: "Written from general knowledge, not checked against a text: cross-check with Gelman et al., Bayesian Data Analysis (3rd ed.), ch 11–12, and McElreath, Statistical Rethinking (2nd ed.), ch 9. Project numbers from docs/research-log.md 2026-12-15 'Posterior calibration, SVI vs NUTS'. Figures: docs/theory/img/make_mcmc_figures.py"
---

> [!summary] Short Version
> - **MCMC** (Markov chain Monte Carlo) draws samples *from* the posterior; it doesn't climb to the optimum. A histogram of the samples is the posterior
> - It only needs likelihood × prior up to a constant: $p(\mathcal{D})$ cancels in the accept/reject rule, yet the samples still come out normalised
> - Unlike a point estimate, samples can cover several modes, but a chain can get stuck in one, so we run several chains
> - Main samplers: Metropolis, Gibbs, HMC/NUTS; NUTS is the default for continuous parameters
> - Trust the samples only after diagnostics: trace plots, $\hat{R}$, ESS, divergences

```table-of-contents
```

See [[ECP-Notation]]. Why we need it: [[ECP-ApproximateInference]].

# Overview

## What Is It?

- Think of a hiker in fog who can only feel the altitude where they stand, wandering so that they spend time in each valley in proportion to its depth; their footprints map the landscape
- A **Markov chain** over $\theta$: each step proposes a move and accepts or rejects it, with a rule chosen so that in the long run the chain visits $\theta$ with frequency $\propto p(\theta \mid \mathcal{D})$
- **Approximates the posterior, doesn't optimise**:

| | Optimiser (MLE / MAP) | MCMC |
|:--|:--|:--|
| Output | One point $\hat{\theta}$ | Thousands of draws of $\theta$ |
| Uncertainty | None (or a local curvature approximation) | Full: intervals, correlations, any function of $\theta$ |
| Several modes | Finds one, depending on the start | Can visit all, in proportion to their mass (see the caveat below) |
| Gradients | Used to climb uphill | HMC/NUTS use them to *move around*, not to stop at the top; Metropolis and Gibbs don't use them |

# Method

## Why $p(\mathcal{D})$ Cancels

- **Metropolis** rule: from $\theta$, propose $\theta'$ by a symmetric random step, accept with probability $\min(1, r)$, else stay at $\theta$:

$$r = \frac{p(\theta' \mid \mathcal{D})}{p(\theta \mid \mathcal{D})} = \frac{p(\mathcal{D} \mid \theta')\, p(\theta') \,/\, \color{red}{p(\mathcal{D})}}{p(\mathcal{D} \mid \theta)\, p(\theta) \,/\, \color{red}{p(\mathcal{D})}} = \frac{p(\mathcal{D} \mid \theta')\, p(\theta')}{p(\mathcal{D} \mid \theta)\, p(\theta)}$$

- So we only ever evaluate likelihood × prior, never the impossible integral
- Yet we still get the **posterior**, not some unnormalised thing
    - $p(\mathcal{D} \mid \theta)\,p(\theta)$ has exactly the posterior's *shape*; $p(\mathcal{D})$ only rescales it
    - The chain's visit frequencies follow that shape, and frequencies automatically sum to 1: normalising comes for free when we count samples
- Why the rule targets the posterior: in the long run, the flow from $\theta$ to $\theta'$ equals the flow back (**detailed balance**)
    - Say $p(\theta') < p(\theta)$ and the proposal density is $q$ both ways: flow forward $= p(\theta)\, q \cdot \frac{p(\theta')}{p(\theta)} = p(\theta')\, q$; flow back $= p(\theta')\, q \cdot 1$; equal
- Warm-up: the start is arbitrary, so the first draws (before the chain reaches the high-probability region) are discarded

## Multiple Modes

- In principle the samples cover every mode, weighted by its mass; an optimiser reports one and mean-field VI hugs one
- In practice a chain must cross the low-probability valley between modes, which local proposals (Metropolis, HMC) almost never do
    - A chain stuck in one mode looks perfectly healthy on its own
- So: run **several chains from spread-out starts**; if they settle in different modes, $\hat{R}$ flags it
    - That *detects* the problem, it doesn't fix the relative weights of the modes; fixes include tempering methods, which flatten the landscape so chains can cross

![[ECP-MCMC-modes.png | center | 1200]]

## Common Samplers

| | Metropolis(–Hastings) | Gibbs | HMC | NUTS |
|:--|:--|:--|:--|:--|
| How it moves | Random step, accept/reject | Updates one parameter (or block) at a time by drawing from its exact conditional | Simulates a ball rolling on $-\log p$ with a random kick; long, directed moves | HMC that picks the path length itself (stop when the path starts to U-turn) |
| Needs | Only the unnormalised density | Conditionals you can sample (eg. conjugate, see [[ECP-ConjugatePriors]]) | Gradient of $\log p$; continuous parameters | Same as HMC |
| Tuning | Step size | None | Step size and path length | Step size, tuned automatically in warm-up |
| Weak at | High dimensions: random steps mostly go downhill and get rejected | Strongly correlated parameters: one-at-a-time moves zig-zag slowly | Discrete parameters; badly tuned path length | Discrete parameters; sharp curvature (divergences) |

- **Use Metropolis when** the model is small or gradients aren't available
- **Use Gibbs when** conditionals are conjugate or parameters are discrete (eg. classic topic models)
- **Use NUTS when** parameters are continuous and gradients are available: the default in Stan and NumPyro, and what the project uses
- Metropolis–Hastings is Metropolis with asymmetric proposals allowed, by multiplying $r$ by $q(\theta \mid \theta') / q(\theta' \mid \theta)$

## Diagnostics

- **Trace plot**: each parameter's draws against iteration; a healthy chain looks like a "hairy caterpillar" (fast, flat wiggling); trends or long flat stretches mean poor mixing
- **$\hat{R}$** (R-hat): compares the variance between chains to the variance within them; $\approx 1$ means they agree
    - Current guidance is $\hat{R} < 1.01$ (an older rule was 1.1)
    - The stuck chains above give $\hat{R} = 8.7$
- **ESS** (effective sample size): consecutive draws are correlated, so $N$ draws are worth fewer independent ones; aim for at least ~100 per chain
- **Acceptance rate**: high isn't good by itself; tiny steps are almost always accepted but barely move (see the example below)
    - NUTS targets about 0.8 by default
- **Divergences** (HMC/NUTS only): the simulated ball flew off because the landscape curves too sharply; any divergence means some region wasn't explored properly
- **Project**: NUTS check on 7,000 positions, max $\hat{R}$ 1.024, min ESS 218, 4 divergences; "acceptable for a calibration check, but not perfect" (research log), ie. above the strict 1.01 threshold

# Full Worked Example

- A player blunders in 3 of 10 games; uniform prior on blunder rate $\theta$
- Likelihood × prior: $f(\theta) = \theta^3 (1 - \theta)^7$
    - The exact posterior is Beta(4, 8) with mean $1/3$ (see [[ECP-ConjugatePriors]]), so we can check the sampler

---

**Two Metropolis steps by hand**

1. At $\theta = 0.5$: $f = 0.5^{10} = 0.000977$; propose $\theta' = 0.4$: $f = 0.4^3 \cdot 0.6^7 = 0.00179$
    - $r = 1.83 > 1$, accept
2. At $\theta = 0.4$; propose $\theta' = 0.6$: $f = 0.6^3 \cdot 0.4^7 = 0.000354$
    - $r = 0.000354 / 0.00179 = 0.198$: accept with probability 0.20
    - Draw $u = 0.55 > 0.20$: reject, record $0.4$ again (repeats are part of the sample)
- We never computed the Beta normaliser

---

**Running it for 5,000 steps** (starting at 0.9, proposal s.d. 0.2)

- Acceptance 0.59; after discarding 500 warm-up draws, mean 0.336 vs exact 0.333
- With proposal s.d. 0.01 instead: acceptance 0.98, but the chain drifts slowly and, after 1,500 steps, still hasn't covered the posterior

![[ECP-MCMC-metropolis.png | center | 1200]]

# Videos

- [Statistical Rethinking 2023, Lecture 8: Markov Chain Monte Carlo](https://www.youtube.com/watch?v=rZk2FqX2XnY) (McElreath): MCMC and HMC intuition, and diagnostics
