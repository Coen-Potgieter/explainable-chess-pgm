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

- How MCMC works, the main samplers (incl. HMC and NUTS) and the diagnostics: see [[ECP-MCMC]]
- The project runs NumPyro's NUTS on a 7,000-position subsample: 2 chains × 400 warm-up + 400 draws, 54 min
- Diagnostics: max $\hat{R}$ 1.024, min ESS 218, 4 divergences; acceptable for a calibration check, but not perfect

## The Funnel and Non-Centring

- In a hierarchical model, small $\tau_f$ forces all band weights close together; large $\tau_f$ lets them spread
    - **Example:** at $\tau = 1$ a step between bands is typically within $\pm 2$; at $\tau = 0.01$, within $\pm 0.02$, a region 100× narrower
- So the posterior is a **funnel**: wide at the top, needle-thin at the bottom (left plot below)
- Why that breaks inference:
    - NUTS uses one step size; one that suits the top flies off the walls at the bottom (divergences), so the neck is under-explored and small $\tau$ is under-represented
    - A step size small enough for the neck explores the top painfully slowly
    - Mean-field SVI can't represent "the spread of $\mathbf{w}$ depends on $\tau$" at all
- **Non-centred** fix: sample standard normals $\varepsilon_{b,p,f}$ and *build* the weights deterministically:

$$w_{b,p,f} = w_{0,p,f} + \sum_{j=1}^{b} \tau_f\, \varepsilon_{j,p,f}$$

- This is **not adding noise**: $\tau \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, 1)$ is exactly $\mathcal{N}(0, \tau^2)$, so the model and the posterior over $\mathbf{w}$ are unchanged
- What changes is the **coordinates** the sampler moves in: $(\tau, \varepsilon)$ instead of $(\tau, \mathbf{w})$
    - $\varepsilon$'s prior is $\mathcal{N}(0, 1)$ whatever $\tau$ is, so the funnel becomes a flat band (right plot)
    - The sampler moves $\varepsilon$; the narrowing happens in the multiplication by $\tau$, outside the sampler's view
- Each band pair still has its own step $\tau_f \varepsilon_{b}$; $\tau_f$ only sets their shared typical size
- The project writes the random walk this way (`assemble_W` in `src/ecp/hier.py`), and it helps SVI too
- Caveat: when a group has lots of data, the data pins $\mathbf{w}$ down, which makes $\varepsilon$ depend on $\tau$ again; centred can then be better

### Diagram

- One random-walk step drawn from the prior, $\tau \sim \text{HalfNormal}(0.5)$; the same draws in both plots

![[ECP-ApproximateInference-funnel.png | center | 1200]]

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
