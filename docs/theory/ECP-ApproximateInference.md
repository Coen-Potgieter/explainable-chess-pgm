---
tags:
  - ai-generated
source: "Project code and docs (src/ecp/hier.py; docs/report.md §2, §6; docs/research-log.md 2026-12-15 'Posterior calibration, SVI vs NUTS'). General theory written from knowledge, not checked against a text: cross-check with Blei, Kucukelbir & McAuliffe (2017), 'Variational Inference: A Review for Statisticians', and Hoffman & Gelman (2014), 'The No-U-Turn Sampler'"
---

> [!summary] Short Version
> - The posterior's normalising constant is an integral over hundreds of parameters, so we can't compute the posterior exactly; we approximate it
> - **MCMC (NUTS)**: build a random walk through parameter space that visits regions in proportion to their posterior probability, then use the visited points as samples; accurate but slow
> - **Variational inference (SVI)**: pick a simple family of distributions and optimise one member to be close to the posterior, by maximising the **ELBO**; fast but biased
> - Mean-field SVI **underestimates uncertainty**, especially for correlated parameters: in the project, SVI's posterior s.d.s are 0.82× NUTS's at the median and 0.46× in the worst decile
> - The project uses SVI on the full data and NUTS on a subsample to measure how wrong SVI's intervals are

```table-of-contents
```

See [[ECP-Notation]]. Assumes [[ECP-BayesianBasics]].

# Overview

## What Is It?

- Recall $p(\theta \mid \mathcal{D}) = p(\mathcal{D} \mid \theta) p(\theta) / p(\mathcal{D})$, where $p(\mathcal{D}) = \int p(\mathcal{D} \mid \theta) p(\theta) \, d\theta$
- We can evaluate the numerator at any $\theta$, but the integral over $\theta$ is impossible: the hierarchical model has $7 \times 3 \times 34 = 714$ weights plus hyperparameters
    - A grid with just 10 points per dimension would need $10^{714}$ evaluations
- Two ways out:
    1. **Sample** from the posterior without ever computing $p(\mathcal{D})$ (MCMC)
    2. **Approximate** the posterior with something tractable and fit it by optimisation (VI)

## Why Do We Care?

- Every interval in the report's weight figure and every "credible contrast" comes from one of these
- Knowing SVI's bias tells us how much to trust those intervals (report §6)

# MCMC and NUTS

## The Idea

- Think of a hiker in fog who can only feel the altitude where they stand, wandering so that they spend time in each valley in proportion to its depth; their footprints map the landscape
- A **Markov chain** that proposes moves and accepts or rejects them so that, in the long run, it visits $\theta$ with frequency $\propto p(\theta \mid \mathcal{D})$
- Only ratios of posterior densities are needed, so $p(\mathcal{D})$ cancels:

$$\frac{p(\theta' \mid \mathcal{D})}{p(\theta \mid \mathcal{D})} = \frac{p(\mathcal{D} \mid \theta')\, p(\theta')}{p(\mathcal{D} \mid \theta)\, p(\theta)}$$

- The draws are correlated and the start is arbitrary, so we discard a warm-up phase and run several chains

## Hamiltonian Monte Carlo and NUTS

- Random-walk proposals are hopeless in hundreds of dimensions: almost every random step goes downhill and is rejected
- **HMC** uses the gradient: treat $-\log p(\theta \mid \mathcal{D})$ as a landscape and simulate a frictionless ball rolling across it with a random initial kick; it travels far along the posterior's shape before we stop it and propose where it landed
- **NUTS** (No-U-Turn Sampler) picks the trajectory length automatically: roll until the path starts doubling back
- This is what NumPyro runs when "NUTS" is mentioned

## Diagnostics

- **$\hat{R}$** (R-hat): compares the spread within each chain to the spread between chains; near 1.00 means the chains agree, the project's run got at most 1.024
- **ESS** (effective sample size): correlated draws are worth fewer independent ones; minimum 218 here
- **Divergences**: the simulated ball flew off because the landscape curved too sharply; a few (4 here) is tolerable, many means biased results

## The Funnel and Non-Centring

- In a hierarchical model, small $\tau_f$ forces all band weights close together; large $\tau_f$ lets them spread
- So the posterior is a **funnel**: wide at the top, needle-thin at the bottom; a step size that suits the top flies off the walls at the bottom (divergences)
- **Non-centred** fix: sample standard normals $\varepsilon_{b,p,f}$ and *build* the weights deterministically:

$$w_{b,p,f} = w_{0,p,f} + \sum_{j=1}^{b} \tau_f\, \varepsilon_{j,p,f}$$

- Same model, but the sampler now explores $(\tau, \varepsilon)$, which are roughly independent, instead of the funnel-shaped $(\tau, \mathbf{w})$
- The project writes the random walk this way (`assemble_W` in `src/ecp/hier.py`), and it helps SVI too

# Variational Inference and SVI

## The Idea

- Choose a family of simple distributions $q(\theta)$, eg. independent Gaussians for every parameter (**mean-field**)
- Find the member closest to the true posterior, measured by $\text{KL}(q \,\|\, p(\theta \mid \mathcal{D}))$
- Inference becomes optimisation, which scales to the full 7M legal-move rows

## The ELBO

- We can't compute that KL directly (it involves the unknown posterior), but:

$$\log p(\mathcal{D}) = \underbrace{\mathbb{E}_q[\log p(\mathcal{D}, \theta)] - \mathbb{E}_q[\log q(\theta)]}_{\text{ELBO}(q)} + \text{KL}\big(q \,\|\, p(\theta \mid \mathcal{D})\big)$$

- Why: expand $\text{KL}(q \| p(\theta \mid \mathcal{D})) = \mathbb{E}_q[\log q(\theta) - \log p(\mathcal{D}, \theta) + \log p(\mathcal{D})]$ and rearrange
- The left side doesn't depend on $q$ and KL $\ge 0$, so **maximising the ELBO = minimising the KL**, and the ELBO is a lower bound on $\log p(\mathcal{D})$ (hence the name: evidence lower bound)
- Reading the two ELBO terms:
    - $\mathbb{E}_q[\log p(\mathcal{D}, \theta)]$: put $q$'s mass where likelihood × prior is high
    - $-\mathbb{E}_q[\log q]$: the entropy of $q$, ie. stay spread out

## Stochastic

- The expectation over $q$ has no closed form with a softmax likelihood, so we estimate it with a few random draws from $q$ per step
- **Reparameterisation**: draw $\theta = m + s \odot \epsilon$ with $\epsilon \sim \mathcal{N}(0, I)$, so the gradient flows through $m$ and $s$
- Then follow these noisy gradients with Adam: that's **SVI** (stochastic variational inference), what NumPyro's `SVI` with an `AutoNormal` guide does
    - In the project the data isn't minibatched (full-batch Adam); the "stochastic" is only the random draws from $q$

## Why Mean-Field Underestimates Uncertainty

- $\text{KL}(q \| p)$ heavily penalises $q$ putting mass where $p$ has little, but barely penalises $q$ missing some of $p$; so $q$ stays inside $p$ (it's "mode-seeking")
- Mean-field $q$ can't represent correlations, so for correlated parameters it fits the narrow *conditional* width instead of the full marginal width
- Thus the correlated features (mobility, checks, advance) are where SVI was worst in the project

# Comparison

| | NUTS (MCMC) | Mean-field SVI |
|:--|:--|:--|
| Output | Samples from the exact posterior (asymptotically) | A fitted approximation $q$ |
| Accuracy | Gold standard, with diagnostics | Biased; intervals too narrow |
| Correlations | Captured | Ignored (mean-field) |
| Speed | 54 min for 7,000 positions; the full data is 32× larger | 800 full-batch Adam steps on the full data |
| Used in the project for | Checking SVI on 7,000 middlegame positions | All reported hierarchical fits |

- **Use NUTS when** the problem fits in time and you need trustworthy intervals
- **Use SVI when** the data is large, then check it against NUTS on a smaller version
- The project's check: posterior means agree (median gap 0.30 NUTS s.d.s), $\tau$ correlates at 0.98, but s.d.s are too small; widening every interval by 1/0.82 or 1/0.46 lowers the share of credible rating contrasts from 99% to 98% or 94%, so the qualitative claims survive

# Full Worked Example

- Why a mean-field fit to a correlated posterior is too narrow, in two dimensions
- True posterior: $\theta = (\theta_1, \theta_2)$ Gaussian, both variances 1, correlation $\rho = 0.9$

$$\Sigma = \begin{pmatrix} 1 & 0.9 \\ 0.9 & 1 \end{pmatrix}, \qquad \Lambda = \Sigma^{-1} = \frac{1}{1 - 0.81} \begin{pmatrix} 1 & -0.9 \\ -0.9 & 1 \end{pmatrix}$$

---

- For a Gaussian target, the mean-field $q$ that minimises $\text{KL}(q \| p)$ has the right means and variances $1 / \Lambda_{jj}$ (not in source)
    - Why: the KL's quadratic term only sees the diagonal of the precision once $q$'s components are independent
- $\Lambda_{11} = 1/0.19 = 5.26$, so $q$'s variance is $0.19$, s.d. $\sqrt{0.19} = 0.44$
- True marginal s.d. is 1, so $q$'s s.d. is **0.44× the truth**

---

- That's the width of $\theta_1$ *if $\theta_2$ were known*, not the actual uncertainty about $\theta_1$
- With $\rho = 0.5$: variance $1 - 0.25 = 0.75$, s.d. ratio $0.87$; mild correlations cost little
- Compare the project: median ratio 0.82, worst decile 0.46, ie. most weights mildly correlated, a few strongly

# Videos

- [Statistical Rethinking 2023, Lecture 8: Markov Chain Monte Carlo](https://www.youtube.com/watch?v=rZk2FqX2XnY) (McElreath): MCMC and HMC intuition, and the diagnostics above
- [Evidence Lower Bound (ELBO), Clearly Explained](https://www.youtube.com/watch?v=IXsA5Rpp25w): step-by-step derivation of the ELBO
