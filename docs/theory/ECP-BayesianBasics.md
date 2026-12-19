---
tags:
  - ai-generated
source: "Written from general knowledge, not checked against a text: cross-check with McElreath, Statistical Rethinking (2nd ed.), ch 2–4, or Gelman et al., Bayesian Data Analysis (3rd ed.), ch 1–2. Project links: src/ecp/clogit.py, docs/report.md §4.4"
---

> [!summary] Short Version
> - **Maximum likelihood (MLE)**: pick the parameters that make the observed data most probable; one best guess, no uncertainty
> - **Bayesian**: treat parameters as unknown quantities with a **prior**, and use Bayes' rule to get a **posterior** distribution over them after seeing data
> - Posterior $\propto$ likelihood $\times$ prior: the data sharpen what we believed before
> - **MAP** = the posterior's peak; with a Gaussian prior it's exactly MLE plus an L2 penalty
> - Predicting by averaging over the posterior (**posterior predictive**) is different from plugging in one best estimate, because predictions are non-linear in the parameters

```table-of-contents
```

See [[ECP-Notation]].

# Overview

## What Is It?

- Think of guessing how often a friend is late
    - MLE: "late 3 of the last 10 times, so 30%"
    - Bayesian: "most people are late about 10% of the time; 3 of 10 nudges me up, but 10 meetings isn't much evidence, so maybe 15–20%, and I'm not very sure"
- The Bayesian answer is a full distribution: a best guess *and* how unsure we are
- With lots of data both approaches agree; they differ when data is scarce, which is exactly the case for small rating bands

## Why Do We Care?

- The project's "hierarchical Bayesian" model (see [[ECP-HierarchicalPrior]]) only makes sense on top of this
- Gives intervals on every weight, so a rating contrast like "2000s avoid checks more than 1200s" can be checked against noise
- Explains why the L2 penalty in the MLE fits works, and why the posterior predictive beat the plug-in on small data

# Method

## Likelihood and MLE

- **Likelihood** $p(\mathcal{D} \mid \theta)$: how probable the observed data is under parameters $\theta$, viewed as a function of $\theta$
- For independent observations it's a product, so we work with the log (a sum):

$$\log p(\mathcal{D} \mid \theta) = \sum_n \log p(y_n \mid \theta)$$

- **MLE**: $\hat{\theta} = \arg\max_\theta \log p(\mathcal{D} \mid \theta)$
- In the project: $\log p(\mathcal{D} \mid w) = \sum_n \log P(a^*_n \mid s_n)$, see [[ECP-ConditionalLogit]]
- MLE overfits when parameters outnumber the evidence, eg. 34 weights from 15 endgame positions in a band (report §5)

## Bayes' Rule

$$p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta)\, p(\theta)}{p(\mathcal{D})} \propto p(\mathcal{D} \mid \theta)\, p(\theta)$$

- **Prior** $p(\theta)$: what we believe before the data, eg. "weights are probably within a few units of 0"
- **Posterior** $p(\theta \mid \mathcal{D})$: what we believe after
- **Evidence** $p(\mathcal{D}) = \int p(\mathcal{D} \mid \theta) p(\theta) \, d\theta$: just a normalising constant, but an integral over all parameters, which is usually impossible to compute
    - This is why we need approximate inference (see [[ECP-ApproximateInference]])
- In log form: $\log \text{posterior} = \log \text{likelihood} + \log \text{prior} + \text{const}$, ie. the prior is an extra term that the data must outweigh

## MAP and Why L2 Is a Gaussian Prior

- **MAP** (maximum a posteriori): $\arg\max_\theta \big[\log p(\mathcal{D} \mid \theta) + \log p(\theta)\big]$, the posterior's peak
- With prior $w_f \sim \mathcal{N}(0, \sigma^2)$ independently:

$$\log p(w) = -\sum_f \frac{w_f^2}{2\sigma^2} + \text{const}$$

- So MAP = maximise log-likelihood minus $\frac{1}{2\sigma^2} \|w\|^2$, which is **exactly L2-regularised MLE** with $\lambda = 1/\sigma^2$ (in the $\frac{\lambda}{2}\|w\|^2$ convention)
- Thus the small L2 penalty in the project's MLE fits is a weak Gaussian prior pulling weights towards 0
    - Note it only makes sense if features are on comparable scales, which is one reason features are standardised (see [[ECP-Features]])
- MAP is still a point estimate: it gives the peak, not the width

## The Full Posterior

- Bayesian inference keeps the whole distribution, so we can report:
    - **Posterior mean or median**: a best guess
    - **Credible interval**: eg. a 90% interval contains the parameter with 90% posterior probability
    - **Probabilities of claims**: $P(w_{2000,f} - w_{1200,f} > 0 \mid \mathcal{D})$, computed by counting posterior draws where it holds
- A contrast is called "credible" in the report when its 90% interval excludes 0

## Plug-In vs Posterior Predictive

- **Plug-in**: predict with one estimate, $p(y \mid \bar{\theta})$
- **Posterior predictive**: average predictions over the posterior

$$p(y \mid \mathcal{D}) = \int p(y \mid \theta)\, p(\theta \mid \mathcal{D}) \, d\theta \approx \frac{1}{S} \sum_{i=1}^S p(y \mid \theta^{(i)})$$

- They differ whenever $p(y \mid \theta)$ is non-linear in $\theta$, since the average of a function isn't the function of the average
- The predictive accounts for parameter uncertainty: if the posterior is unsure, its predictions are less confident
- The project result (predictive wins by a lot at small data) is in [[ECP-HierarchicalPrior]]

# Full Worked Example

- Estimate $\theta \equiv$ the probability a particular 1000-rated player blunders on a given move
- Data: 3 blunders in 10 moves

---

**MLE**

- Likelihood: $p(\mathcal{D} \mid \theta) = \theta^3 (1 - \theta)^7$ (up to a constant)
- Maximised at $\hat{\theta} = 3/10 = 0.30$

---

**Bayesian, with a prior**

- Prior: $\theta \sim \text{Beta}(2, 18)$, mean $2/20 = 0.10$ ("1000s blunder about 10% of the time"; the human rate in the data is 11%)
- The Beta prior is **conjugate** to this likelihood: posterior $\propto \theta^{3}(1-\theta)^{7} \cdot \theta^{1}(1-\theta)^{17} = \theta^{4}(1-\theta)^{24}$
- So the posterior is $\text{Beta}(2 + 3, 18 + 7) = \text{Beta}(5, 25)$
    - Why: Beta$(\alpha, \beta)$ has density $\propto \theta^{\alpha-1}(1-\theta)^{\beta-1}$, so we just add the counts to the exponents
- Posterior mean $= 5/30 = 0.167$, MAP $= (5-1)/(5+25-2) = 4/28 = 0.143$
- Thus the prior pulls the estimate from 0.30 to about 0.15–0.17; with 1,000 moves at the same 30% rate the posterior mean would be $302/1020 = 0.296$, ie. the data would dominate

---

**Plug-in vs predictive** for "no blunder in the next 2 moves"

- Plug-in with the posterior mean: $(1 - 0.167)^2 = 0.694$
- Posterior predictive: $\mathbb{E}[(1-\theta)^2]$ under Beta$(5, 25)$ $= \frac{25 \cdot 26}{30 \cdot 31} = 0.699$
    - Why: $\mathbb{E}[(1-\theta)^2] = \text{Var}(\theta) + (\mathbb{E}[1-\theta])^2 = 0.0045 + 0.833^2$
- A small gap here, because the posterior is fairly narrow and the function is nearly linear; with wide posteriors and a softmax over 31 moves the gap gets large

# Videos

- [StatQuest: Maximum Likelihood, clearly explained](https://www.youtube.com/watch?v=XepXtl9YKwc): the starting point, if MLE isn't already comfortable
- [3Blue1Brown: Bayes theorem, the geometry of changing beliefs](https://www.youtube.com/watch?v=HZGCoVF3YvM): intuition for Bayes' rule itself
