---
tags:
  - ai-generated
source: "Written from general knowledge, not checked against a text: cross-check with Särkkä, Bayesian Filtering and Smoothing (Kalman filter and Rauch–Tung–Striebel smoother chapters). Project link: docs/design.md §3.2"
---

> [!summary] Short Version
> - A **Gaussian random walk prior** says each band's weight is the previous band's weight plus a random Gaussian step: $w_b = w_{b-1} + \varepsilon_b$, $\varepsilon_b \sim \mathcal{N}(0, \tau^2)$
> - "The previous band is the centre of this band's prior" and "the previous band plus a step" are the same statement
> - $\tau$ is the typical step size, ie. the **strength** of the prior: small $\tau$ ties bands tightly, large $\tau$ lets them move freely
> - All bands are fitted **jointly**, not one after another, so information flows both up and down the rating ladder

```table-of-contents
```

See [[ECP-Notation]]. Applied to the project in [[ECP-HierarchicalPrior]].

# Overview

## What Is It?

- Picture walking up the rating ladder: at each rung the weight takes a small random step from where it was
- The prior doesn't say *which way* weights move with rating, only that **neighbouring bands are similar** and bands far apart can differ more
- One feature at a time here, so every $w$ is a single number

## Why Do We Care?

- It's how the project ties the 7 rating bands together without forcing them to be equal (see [[ECP-HierarchicalPrior]])

# Method

## The Prior

$$w_0 \sim \text{(some wide prior)}, \qquad w_b \mid w_{b-1} \sim \mathcal{N}(w_{b-1}, \tau^2), \quad b = 1, \dots, 6$$

- Equivalently $w_b = w_{b-1} + \varepsilon_b$ with $\varepsilon_b \sim \mathcal{N}(0, \tau^2)$
- **Each step is not a separate learned parameter.** The steps are just $w_b - w_{b-1}$, so they're determined by the weights; what we add is $\tau$, the size steps typically have
    - In the project $\tau$ is learned from the data, which is what makes it hierarchical
- **Example (simulating the prior):** $\tau = 0.3$, start at $w_0 = -1.0$, draw steps $+0.2, -0.4$ → $w_1 = -0.8$, $w_2 = -1.2$
- Steps add up, so $w_b - w_0 \sim \mathcal{N}(0, b\,\tau^2)$: neighbours are close, distant bands can drift apart

## Joint, Not Sequential

- Tempting reading: fit band 0, use its posterior as band 1's prior, fit band 1, and so on
    - This is **filtering** (what a Kalman filter does): information only flows upwards, so band 0 never hears about band 2's data
- The model instead writes one joint posterior over all bands, $p(w_0, \dots, w_6 \mid \text{all data})$
    - This is **smoothing**: each band is pulled by the bands on *both* sides
    - The top band comes out the same both ways, since it has nothing above it; every other band differs

# Full Worked Example

- 3 bands, one feature, $\tau = 0.3$ fixed; each band's own data summarised as an estimate and standard error

| Band | Own estimate $\hat{w}_b$ | Standard error |
|:--|:--|:--|
| 0 | −1.0 | 0.2 (lots of data) |
| 1 | −2.0 | 0.6 (little data) |
| 2 | −1.4 | 0.2 (lots of data) |

---

**Sequential (filtering)**, one step shown

- Band 0 alone: $-1.0$, variance $0.2^2 = 0.04$
- Band 1's prior: centre $-1.0$, variance $0.04 + \tau^2 = 0.13$ (band 0's uncertainty plus one step's)
- Combine with band 1's data (variance $0.36$) by precision weighting: $\frac{-1.0/0.13 + (-2.0)/0.36}{1/0.13 + 1/0.36} = -1.27$
- Repeating for band 2 gives $-1.38$

---

**Joint (smoothing)**, solved exactly since everything is Gaussian

| Band | Own estimate | Sequential | Joint |
|:--|:--|:--|:--|
| 0 | −1.00 | −1.00 | −1.10 |
| 1 | −2.00 | −1.27 | −1.32 |
| 2 | −1.40 | −1.38 | −1.38 |

- Band 1's noisy $-2.0$ is pulled hard towards its well-measured neighbours
- Band 0 moves to $-1.10$ in the joint fit only: bands 1 and 2 say "weights get more negative up the ladder", and that reaches back down
- Band 2 matches, as expected

---

**Effect of $\tau$** (joint fit)

| $\tau$ | Band 0 | Band 1 | Band 2 |
|:--|:--|:--|:--|
| 0.1 | −1.20 | −1.25 | −1.28 |
| 0.3 | −1.10 | −1.32 | −1.38 |
| 1.0 | −1.03 | −1.67 | −1.41 |

- Small $\tau$: nearly one shared value (complete pooling); large $\tau$: close to each band's own estimate (no pooling)
