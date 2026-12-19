---
tags:
  - ai-generated
source: "Project docs (docs/report.md §2, §4.4, §5; docs/design.md §3.2; src/ecp/hier.py). General theory written from knowledge, not checked against a text: cross-check with Gelman et al., Bayesian Data Analysis (3rd ed.), ch 5 and McElreath, Statistical Rethinking (2nd ed.), ch 13"
---

> [!summary] Short Version
> - We fit a separate weight vector per rating band, but bands with little data give noisy weights
> - **Hierarchical**: the band weights aren't independent; they're tied together by a prior whose own parameters are learned from the data
> - **Random walk**: bands are ordered, so each band's weight is the previous band's weight plus a small Gaussian step, $w_b \sim \mathcal{N}(w_{b-1}, \tau_f^2)$
> - The step size $\tau_f$ is learned per feature: small $\tau_f$ means "this feature's weight is flat across ratings", large means "it changes with skill"
> - **Bayesian**: we get a full posterior over weights, so every weight comes with an interval, and "a 2000 weights this more than a 1200" can be checked for credibility

```table-of-contents
```

See [[ECP-Notation]]. Builds on [[ECP-ConditionalLogit]].

# Overview

## What Is It?

- Think of estimating how hard players at each rating avoid hanging pieces, band by band
    - With lots of games per band, just fit each band on its own
    - With few games, a single band's estimate bounces around, eg. the 1600 band comes out *more* careful than the 1800 band purely by chance
- But we know something before seeing any data: **neighbouring ratings should behave similarly**; a 1600 and a 1800 are closer than a 1000 and a 2200
- The random-walk prior encodes exactly that belief: walking up the rating ladder, each weight takes a small random step from the band below
- Each band's estimate then borrows strength from its neighbours: a noisy band gets pulled towards what the bands around it say, a well-estimated band mostly keeps its own value

## Why Do We Care?

- Gives each weight a posterior **interval**, so rating contrasts in explanations can be checked ("is this difference real or noise?")
- Helps most when data per band is scarce: at 250 positions per band it beats the separately fitted (no-pooling) MLE on all 5 subsamples (report §4.4)
- $\tau_f$ is itself a finding: in the fits, the largest step sizes by far belong to material features (SEE gain, hanging material, allowing mate), ie. **rating mostly changes how players see material**
- This is the "PGM" in the project: a graphical model over weights across skill levels, on top of the conditional logit

# Method

## Three Ways to Handle Groups

| | No pooling | Complete pooling | Partial pooling (hierarchical) |
|:--|:--|:--|:--|
| Model | Separate $w_b$ per band, fitted independently | One $w$ for everyone | $w_b$ separate, but tied by a learned prior |
| Sparse bands | Noisy, overfits | Fine, but ignores rating | Pulled towards neighbours |
| Rating differences | Captured, plus noise | Lost entirely | Captured where the data supports them |
| Who decides | — | — | The data, through $\tau_f$ |

- **Use no pooling when** every group has plenty of data (the project's full-data MLE and hierarchical fits end up within 0.003 nats)
- **Use partial pooling when** some groups are small, or you need uncertainty on group differences
- Complete pooling and no pooling are the two limits of partial pooling: $\tau_f \to 0$ and $\tau_f \to \infty$

## What Makes It "Hierarchical"

- Ordinary Bayesian model: parameters get a fixed prior, eg. $w_b \sim \mathcal{N}(0, 3^2)$
- Hierarchical model: the prior has its own unknown parameters (**hyperparameters**), which get their own prior and are learned jointly with everything else
- Here the hyperparameter is $\tau_f$: we don't choose how similar neighbouring bands are, the data does
    - If bands really do differ, the steps $w_b - w_{b-1}$ are big, which makes a large $\tau_f$ likely
    - If they don't, the steps are small and $\tau_f$ shrinks, pulling bands together even harder
- Three levels: data (moves) ← band weights $w_{b,p}$ ← hyperparameters ($\tau_f$, $\mu_f$, $\sigma_f$)

## The Random Walk

- Why a random walk and not "all bands drawn around one shared mean"?
    - The shared-mean version treats bands as exchangeable: 1000 is as similar to 2200 as to 1200
    - Bands are ordered, so the random walk shrinks each band towards its **neighbours** instead, which lets weights trend smoothly with rating
- Prior, per phase $p$ and feature $f$:

$$w_{0,p,f} = \mu_f + \sigma_f \, z_{p,f}, \qquad z_{p,f} \sim \mathcal{N}(0, 1)$$

$$w_{b,p,f} \sim \mathcal{N}\big(w_{b-1,p,f}, \; \tau_f^2\big), \qquad b = 1, \dots, 6$$

$$\tau_f \sim \text{HalfNormal}(0.5), \quad \mu_f \sim \mathcal{N}(0, 2^2), \quad \sigma_f \sim \text{HalfNormal}(0.5)$$

- First line: the lowest band's weights in the 3 phases are pulled towards a shared mean $\mu_f$ (phase pooling, added in v2 after v1 failed on sparse endgame cells, report §5)
- Second line: the random walk up the bands
- Third line: hyperpriors; HalfNormal because a step size can't be negative
- It's a **linear-Gaussian state-space model** with rating playing the role of time, ie. the same structure as a Kalman filter's hidden state, so the posterior smooths each band using bands on both sides (not in source, beyond design.md's "state-space" remark)

### Diagram

```mermaid
graph LR
    H["μ_f, σ_f"] --> W0["w_0"]
    W0 --> W1["w_1"]
    W1 --> W2["w_2"]
    W2 --> D["..."]
    D --> W6["w_6"]
    T["τ_f"] -.-> W1
    T -.-> W2
    T -.-> W6
    W0 --> M0["moves, band 0"]
    W1 --> M1["moves, band 1"]
    W2 --> M2["moves, band 2"]
    W6 --> M6["moves, band 6"]
```

- One chain like this per phase and feature; $\tau_f$ is shared by the 3 phase chains of feature $f$
- Each "moves" node is the conditional logit likelihood of that band's positions

## Why Shrinkage Happens

- For an interior band, the random walk implies (given its two neighbours) a prior $w_b \mid w_{b-1}, w_{b+1} \sim \mathcal{N}\big(\tfrac{w_{b-1} + w_{b+1}}{2}, \tfrac{\tau^2}{2}\big)$ (not in source)
    - Why: $w_b$ appears in two Gaussian steps, $(w_b - w_{b-1})^2$ and $(w_{b+1} - w_b)^2$; adding the two quadratics gives a Gaussian centred on the neighbours' average with half the variance
- The band's own data says roughly $w_b \approx \hat{w}_b$ with standard error $\text{se}_b$
- Combining two Gaussians: the posterior mean is a **precision-weighted average**

$$\mathbb{E}[w_b] \approx \frac{\hat{w}_b / \text{se}_b^2 + \bar{w}_{\text{nbr}} / (\tau^2/2)}{1/\text{se}_b^2 + 1/(\tau^2/2)}$$

- Thus: lots of data (small $\text{se}_b$) → trust the band; little data or small $\tau$ → trust the neighbours

## Bayesian Inference

- We want the **posterior** $p(w, \tau, \dots \mid \text{data})$, not just one best $w$
- No closed form (the softmax likelihood isn't conjugate to a Gaussian), so we approximate:
    - **SVI** (stochastic variational inference): fit a simple distribution (independent Gaussians, "mean-field") to the posterior by optimisation; fast, used on the full 225k training positions
    - **NUTS** (MCMC): draws exact posterior samples, slow, used on a subsample to check SVI's intervals are honest
- **Non-centred parametrisation**: instead of sampling $w_b$ directly, sample $\varepsilon_{b,p,f} \sim \mathcal{N}(0,1)$ and build $w_b = w_0 + \sum_{k \le b} \tau_f \, \varepsilon_k$ (a cumulative sum)
    - Same model, but removes the "funnel" where small $\tau_f$ forces all the $w_b$ into a narrow region, which samplers handle badly (`src/ecp/hier.py`)

## Plug-In vs Posterior Predictive

- **Plug-in**: average the posterior into one weight vector $\bar{w}$, then predict $P(a \mid s, \bar{w})$
- **Posterior predictive**: average the *predictions* over posterior draws, $P(a \mid s) = \frac{1}{S} \sum_{i=1}^{S} P(a \mid s, w^{(i)})$
- These differ because the softmax is non-linear: an average of softmaxes isn't the softmax of the average
- When data is scarce the predictive wins clearly (2.229 vs 2.342 nats at 250 positions per band, report §4.4)
    - Weights inflated in sparse cells come with wide posteriors, so averaging over draws tempers their confidently wrong predictions
    - A mixture of logits also relaxes IIA (see [[ECP-ConditionalLogit]]), which a single plug-in logit can't

# Full Worked Example

- Feature: `hangs_value` (more negative = stronger aversion to hanging material), one phase
- Suppose the per-band fits give, for three neighbouring bands:

| Band | Own estimate $\hat{w}_b$ | Standard error |
|:--|:--|:--|
| 1400 | −1.8 | 0.1 (lots of data) |
| 1600 | −2.5 | 0.5 (little data) |
| 1800 | −2.0 | 0.1 (lots of data) |

- The 1600 band claims more caution than the 1800 band, which looks like noise
- Treat the neighbours as known for simplicity; their average is $\bar{w}_{\text{nbr}} = -1.9$

---

**Small step size, $\tau = 0.2$** (the data says this feature changes slowly with rating)

- Neighbour prior variance $\tau^2 / 2 = 0.02$, precision $50$
- Own-data precision $1 / 0.5^2 = 4$
- Posterior mean $= \frac{4 \cdot (-2.5) + 50 \cdot (-1.9)}{4 + 50} = \frac{-10 - 95}{54} = -1.94$
- The 1600 estimate is pulled almost all the way to its neighbours, removing the implausible bump

---

**Large step size, $\tau = 1$** (the data says this feature changes fast with rating)

- Neighbour prior variance $0.5$, precision $2$
- Posterior mean $= \frac{4 \cdot (-2.5) + 2 \cdot (-1.9)}{4 + 2} = \frac{-10 - 3.8}{6} = -2.30$
- Now the band keeps most of its own estimate, because big jumps between bands are plausible

---

- In the real model none of this is done by hand: $\tau_f$, all band weights and their uncertainty are inferred jointly, and the neighbours are themselves being pulled by *their* neighbours

# Videos

- [Statistical Rethinking 2023, Lecture 12: Multilevel Models](https://www.youtube.com/watch?v=iwVqiiXYeC4) (Richard McElreath): the best intuition for partial pooling and shrinkage
- [Statistical Rethinking 2023, Lecture 13: Multilevel Adventures](https://www.youtube.com/watch?v=sgqMkZeslxA): follow-up with more multilevel examples
