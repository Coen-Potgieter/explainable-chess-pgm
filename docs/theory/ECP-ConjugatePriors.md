---
tags:
  - ai-generated
source: "Written from general knowledge, not checked against a text: cross-check with Gelman et al., Bayesian Data Analysis (3rd ed.), ch 2–3, or Bishop, Pattern Recognition and Machine Learning, §2.1–2.3"
---

> [!summary] Short Version
> - A prior is **conjugate** to a likelihood if the posterior comes out in the same family as the prior; updating is then just arithmetic on the prior's parameters
> - Beta prior + Bernoulli data → Beta posterior: $\text{Beta}(\alpha, \beta) \to \text{Beta}(\alpha + \text{successes}, \beta + \text{failures})$
> - The prior's parameters read as **pseudo-counts**: imaginary observations made before the real data; their total is how strongly we hold the prior
> - Conjugacy is a convenience, not a belief about the world; the project's softmax likelihood has no usable conjugate prior, which is why it needs approximate inference

```table-of-contents
```

See [[ECP-Notation]]. Assumes [[ECP-BayesianBasics]].

# Overview

## What Is It?

- Recall posterior $\propto$ likelihood $\times$ prior; usually that product is some new, messy function of $\theta$ with no name, and we can't compute its normalising constant
- For some pairs of likelihood and prior, the product has the **same functional form** as the prior, just with updated parameters
- Then the posterior is known exactly, with no integral to compute: we recognise its shape and read off its parameters

## Why Do We Care?

- Closed-form posteriors: exact means, intervals and predictions, no sampling
- Makes the prior interpretable as "data we've already seen", which is the cleanest way to see how prior strength trades off against evidence
- The shrinkage formula in [[ECP-HierarchicalPrior]] is the Normal–Normal conjugate update
- Shows by contrast why the project's model *can't* be done this way (see [Limits](#limits))

# Method

## How to Spot a Conjugate Prior

1. Write the likelihood as a function of $\theta$, ignoring factors without $\theta$ (its **kernel**)
2. Pick a prior family whose density has the same kernel shape
3. Multiply: exponents add, and the result has the same shape again

- **Example:** Bernoulli likelihood kernel $\theta^{h}(1-\theta)^{m-h}$ (for $h$ successes in $m$ trials); the Beta density is $\propto \theta^{\alpha-1}(1-\theta)^{\beta-1}$, the same shape, so the product is $\theta^{\alpha+h-1}(1-\theta)^{\beta+m-h-1}$, another Beta

> [!info] Is the Beta Chosen Because We Believe It?
> - No: the **likelihood** (Bernoulli) comes from how the data is generated, ie. each move is blunder or not
> - The **prior** family is our choice; Beta is picked because it lives on $[0, 1]$ (like a probability), is flexible enough to express most beliefs about $\theta$, and is conjugate
> - Any other prior on $[0, 1]$ is equally valid; it just needs numerical integration or sampling instead of addition

## Common Pairs

| Data (likelihood) | Parameter | Conjugate prior | Update |
|:--|:--|:--|:--|
| Bernoulli / Binomial | Success probability $\theta$ | $\text{Beta}(\alpha, \beta)$ | $\alpha + h$, $\beta + (m - h)$ |
| Categorical / Multinomial | Probabilities $(\theta_1, \dots, \theta_K)$ | $\text{Dirichlet}(\alpha_1, \dots, \alpha_K)$ | $\alpha_k + \text{count}_k$ |
| Poisson | Rate $\lambda$ | $\text{Gamma}(a, b)$ | $a + \sum y_i$, $b + m$ |
| Normal, known variance $s^2$ | Mean $\mu$ | $\mathcal{N}(m_0, v_0)$ | Precisions add (see below) |

- The Dirichlet is the Beta generalised to $K$ outcomes; it appears in the project's mixed-membership check in M7 (see [[ECP-Mixtures]])

## Pseudo-Counts and Prior Strength

- For $\text{Beta}(\alpha, \beta)$:
    - Mean $= \frac{\alpha}{\alpha + \beta}$: the best guess
    - $\alpha + \beta$: the **concentration**, how many observations the prior is "worth"
    - $\text{Beta}(1, 1)$ is uniform on $[0, 1]$: no preference, worth 2 pseudo-observations
- The posterior mean is a weighted average of the prior mean and the MLE:

$$\frac{\alpha + h}{\alpha + \beta + m} = \underbrace{\frac{\alpha + \beta}{\alpha + \beta + m}}_{\text{prior weight}} \cdot \frac{\alpha}{\alpha + \beta} + \underbrace{\frac{m}{\alpha + \beta + m}}_{\text{data weight}} \cdot \frac{h}{m}$$

- Why: multiply out each term; the denominators cancel to leave $\frac{\alpha}{\alpha+\beta+m} + \frac{h}{\alpha+\beta+m}$
- Thus the data's weight grows with $m$ and the prior's fades, which is the "data dominates" result from [[ECP-BayesianBasics]] made exact

## Sequential Updating

- Today's posterior is tomorrow's prior: updating on batch 1 then batch 2 gives the same answer as updating on both at once
- Why: the counts just add, and addition doesn't care about order

> [!info] Is This a Training Method?
> - No: it's a **property** of Bayesian updating, not a procedure to choose; batching gives exactly the same posterior as using all the data at once, so it can't make the answer better or worse
> - It doesn't favour the data either: the prior's counts are still inside the final posterior, eg. the $2$ and $18$ in $\text{Beta}(6, 44)$; the data only dominates once it far outweighs them, which happens with or without batches
> - Its value is in when the data **arrives in pieces**, not in splitting data we already have

- **Online use**: the data arrives over time, eg. a player's games one by one
    - Update after each game; the current posterior's two numbers are all we need to keep, never the old games
    - Thus "everything learned so far" fits in $(\alpha, \beta)$, and the estimate is always up to date
- **What a prior is**: yesterday's posterior *is* today's prior; this is the cleanest justification for priors, since a prior is just a summary of earlier evidence
- **Coherence check**: any sensible learning rule should give the same belief however the evidence was chunked; Bayes does, exactly
- **Contrast with non-conjugate models** (like the project's softmax): the posterior after batch 1 has no closed form, so we'd have to approximate it before using it as the next prior, and those approximation errors build up batch after batch; this is why the project fits all data at once
- Rating systems run on this idea: Elo updates a rating after every game instead of refitting from the full history, and Glicko additionally tracks a rating deviation, ie. an approximate Bayesian update of both a guess and its uncertainty (see [[ECP-EloRatings]])

## Normal–Normal

- Prior $\mu \sim \mathcal{N}(m_0, v_0)$; $m$ observations with known noise variance $s^2$ and sample mean $\bar{y}$
- Work with **precisions** (inverse variances), because they add:

$$\frac{1}{v_{\text{post}}} = \frac{1}{v_0} + \frac{m}{s^2}, \qquad m_{\text{post}} = v_{\text{post}} \left( \frac{m_0}{v_0} + \frac{m\, \bar{y}}{s^2} \right)$$

- The posterior mean is a precision-weighted average of the prior mean and the data mean
- This is the formula behind the shrinkage example in [[ECP-HierarchicalPrior]], with the neighbouring bands playing the prior

## Limits

- The conditional logit's likelihood is a product of softmaxes, $\prod_n \frac{e^{\mathbf{w} \cdot \mathbf{x}(s_n, a^*_n)}}{\sum_{a'} e^{\mathbf{w} \cdot \mathbf{x}(s_n, a')}}$
- No standard prior on $\mathbf{w}$ combines with that to give a named distribution, and the Gaussian prior we actually want isn't conjugate to it
- So the posterior has no closed form, and we approximate it (see [[ECP-ApproximateInference]])

# Examples

## Beta–Bernoulli, Sequentially

- Prior $\text{Beta}(2, 18)$ (mean 0.10, worth 20 moves), as in [[ECP-BayesianBasics]]
- **Game 1**: 3 blunders in 10 moves → $\text{Beta}(2 + 3, 18 + 7) = \text{Beta}(5, 25)$, mean $0.167$
- **Game 2**: 1 blunder in 20 moves → $\text{Beta}(5 + 1, 25 + 19) = \text{Beta}(6, 44)$, mean $6/50 = 0.12$
- All at once: 4 blunders in 30 moves → $\text{Beta}(2 + 4, 18 + 26) = \text{Beta}(6, 44)$, the same
- Weighted-average check after game 1: prior weight $\frac{20}{30}$, data weight $\frac{10}{30}$, so $\frac{2}{3}(0.10) + \frac{1}{3}(0.30) = 0.167$

## Prior Strength

- Same data (3 in 10), two priors with the same mean 0.10:

| Prior | Worth | Posterior | Posterior mean |
|:--|:--|:--|:--|
| $\text{Beta}(2, 18)$ | 20 moves | $\text{Beta}(5, 25)$ | 0.167 |
| $\text{Beta}(20, 180)$ | 200 moves | $\text{Beta}(23, 187)$ | 0.110 |

- The confident prior barely moves; ten moves are small against 200 imaginary ones

## Dirichlet–Categorical

- Which of 3 openings a player picks, with probabilities $(\theta_1, \theta_2, \theta_3)$
- Prior $\text{Dirichlet}(1, 1, 1)$: uniform over all probability vectors
- Observed counts $(5, 2, 0)$ → posterior $\text{Dirichlet}(6, 3, 1)$
- Posterior mean $= \frac{\alpha_k}{\sum_j \alpha_j} = (0.6, 0.3, 0.1)$
    - Note the unseen third opening still gets 0.1, where the MLE $(5/7, 2/7, 0)$ would call it impossible
