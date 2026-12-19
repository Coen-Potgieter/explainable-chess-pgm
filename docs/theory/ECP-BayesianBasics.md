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
- With lots of data, MLE and the Bayesian answer converge to the same value; they differ when data is scarce, which is exactly the case for small rating bands
    - The prior itself never changes; it just becomes one fixed term against an ever-growing pile of evidence, so its influence fades
    - This holds whether or not the prior was "correct", with one exception: if the prior gives the true value zero probability (eg. a prior that says $\theta < 0.2$ when it's really 0.3), no amount of data can recover it
- A useful way to read a prior: **two numbers**, a best guess and how much we trust that guess
    - **Example:** $\text{Beta}(2, 18)$ and $\text{Beta}(20, 180)$ both have mean 0.10, but the second is as confident as having already seen 200 moves, so the data needs far more evidence to move it (see [[ECP-ConjugatePriors]])
    - Thus a prior encodes both *what* we believe about the system and *how well* we know it, before any observations

## Why Do We Care?

- The project's "hierarchical Bayesian" model (see [[ECP-HierarchicalPrior]]) only makes sense on top of this
- Gives intervals on every weight, so a rating contrast like "2000s avoid checks more than 1200s" can be checked against noise
- Explains why the L2 penalty in the MLE fits works, and why the posterior predictive beat the plug-in on small data

# Method

## Likelihood and MLE

- **Likelihood** $p(\mathcal{D} \mid \theta)$: how probable the observed data is under parameters $\theta$, viewed as a function of $\theta$
- Given we have IID (independent and identically distributed) observations, we choose to work with the log of $p(\mathcal{D} \mid \theta)$ because it collapses to a sum, something much easier to work with:

$$
\begin{aligned}
    p(\mathcal{D} \mid \theta) &= p(y_1, y_2, y_3, \dots, y_n \mid \theta) \\
    &= p(y_1 \mid \theta) \cdot p(y_2 \mid \theta) \cdots p(y_n \mid \theta) && \text{[conditional independence]} \\
    &= \prod_{i=1}^{n} p(y_i \mid \theta) \\[6pt]
    \implies \log p(\mathcal{D} \mid \theta) &= \log \left(\prod_{i=1}^{n} p(y_i \mid \theta) \right) && \text{[take $\log$ of both sides]} \\
    &= \sum_{i=1}^{n} \log p(y_i \mid \theta) && \text{[log product rule]}
\end{aligned}
$$


> [!insight]- Why Log is Okay
> - The reason this is okay is because $\log$ is a strictly monotonically increasing function.
> - This means that finding the $\theta$ that maximizes $\log p(\mathcal{D} \mid \theta)$ gives the exact same $\theta$ that maximizes $p(\mathcal{D} \mid \theta)$, i.e.
> $$
> \arg \max_{\theta} \log p(\mathcal{D} \mid \theta) = \arg \max_{\theta}p(\mathcal{D} \mid \theta)
> $$

- **MLE**: $\hat{\theta} = \arg \max_{\theta} \log p(\mathcal{D} \mid \theta)$
- In the project: $\log p(\mathcal{D} \mid \mathbf{w}) = \sum_n \log P(a^*_n \mid s_n)$, see [[ECP-ConditionalLogit]]
- MLE overfits when parameters outnumber the evidence, eg. 34 weights from 15 endgame positions in a band (report §5)

## Bayes' Rule

$$p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta)\, p(\theta)}{p(\mathcal{D})} \propto p(\mathcal{D} \mid \theta)\, p(\theta)$$

- **Prior** $p(\theta)$: what we believe before the data, eg. "weights are probably within a few units of 0"
- **Posterior** $p(\theta \mid \mathcal{D})$: what we believe after
- **Evidence** $p(\mathcal{D}) = \int p(\mathcal{D} \mid \theta) p(\theta) \, d\theta$ (law of total probability; marginalisation): just a normalising constant, but an integral over all parameters, which is usually impossible to compute
    - This is why we need approximate inference (see [[ECP-ApproximateInference]])
    - Why it's a constant: $\theta$ has been integrated out and the data is fixed (already observed), so $p(\mathcal{D})$ is the same number for every $\theta$ we consider
    - Why "normalising": it's exactly the number that makes the posterior integrate to 1 over $\theta$; it rescales the curve but never changes its shape, so it doesn't affect which $\theta$ is most probable
- In log form: $\log p(\theta \mid \mathcal{D}) = \log p(\mathcal{D} \mid \theta) + \log p(\theta) - \log p(\mathcal{D})$, ie. the prior is an extra term that the data must outweigh
    - We usually write the last term as "$+\,\text{const}$": it doesn't depend on $\theta$, so it drops out of any $\arg\max$ or gradient
    - In general "$+\,\text{const}$" means "terms that don't depend on the parameter we're solving for"; other such terms get absorbed into it too (see the derivation below)

## MAP and Why L2 Is a Gaussian Prior

- **MAP** (maximum a posteriori): $\arg\max_\theta \big[\log p(\mathcal{D} \mid \theta) + \log p(\theta)\big]$, the posterior's peak
- With prior $w_f \sim \mathcal{N}(0, \sigma^2)$ independently for each of the $F$ weights, and $\sigma$ fixed:

$$
\begin{aligned}
    p(\mathbf{w}) &= \prod_{f=1}^{F} \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{w_f^2}{2\sigma^2}\right) && \text{[independent Gaussians]} \\
    \implies \log p(\mathbf{w}) &= \sum_{f=1}^{F} \left[ -\tfrac{1}{2}\log(2\pi\sigma^2) - \frac{w_f^2}{2\sigma^2} \right] && \text{[log product rule, } \log e^x = x \text{]} \\
    &= -\frac{1}{2\sigma^2} \sum_{f=1}^{F} w_f^2 \; \underbrace{- \tfrac{F}{2}\log(2\pi\sigma^2)}_{\text{const}} \\
    &= -\frac{1}{2\sigma^2} \|\mathbf{w}\|^2 + \text{const}
\end{aligned}
$$

- Here the constant is the log of the Gaussian's normalising factor $\frac{1}{\sqrt{2\pi\sigma^2}}$; it has no $\mathbf{w}$ in it, so it doesn't move the $\arg\max$
- This is a different constant from the $-\log p(\mathcal{D})$ above; in the MAP objective both get lumped into one "$+\,\text{const}$"
- Every prior has some such term, but what's left over depends on the prior:
    - **Laplace** prior $p(w_f) \propto e^{-|w_f|/b}$ gives $-\frac{1}{b}\sum_f |w_f|$, ie. **L1** (lasso) instead of L2
    - **Flat** prior ($p(\mathbf{w})$ the same everywhere): $\log p(\mathbf{w})$ is *entirely* constant, so MAP = MLE
- "Constant" is relative to what we optimise: if $\sigma$ were also learned, $-\tfrac{F}{2}\log(2\pi\sigma^2)$ would depend on it and could no longer be dropped; that's exactly the situation in the hierarchical model, where $\tau_f$ is learned (see [[ECP-HierarchicalPrior]])

- So MAP = maximise log-likelihood minus $\frac{1}{2\sigma^2} \|\mathbf{w}\|^2$, which is **exactly L2-regularised MLE** with $\lambda = 1/\sigma^2$ (in the $\frac{\lambda}{2}\|\mathbf{w}\|^2$ convention)
    - **Recall:** $\|\mathbf{w}\|$ is the Euclidean (L2) norm, that are applied for vectors: 
        $$
        \begin{aligned}
            \|\mathbf{w}\| &= \sqrt{(w_1^2 + w_2^2 + w_3^2 + \dots + w_n^2)} \\
            &= \sqrt{\sum_n w_n^2}
        \end{aligned}
        $$
        - For scalers, $\|w\| = |w|$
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

> [!info]
> - Neither of these learns $\theta$: learning is done, and we have the posterior $p(\theta \mid \mathcal{D})$
> - This is about the next step, **using** the posterior to predict a new, unseen observation $y$ (eg. the move played in a new position)

- Think of asking several forecasters for tomorrow's rain chance: either trust your single best forecaster (plug-in), or average all of them, weighting each by how much you trust them (predictive)
- **Plug-in**: summarise the posterior by one value $\bar{\theta}$ (its mean or MAP), then predict with $p(y \mid \bar{\theta})$
    - $p(y \mid \bar{\theta})$ is the same model as the likelihood, just evaluated for the new $y$ at one fixed parameter value
    - Ignores how unsure we are about $\theta$
- **Posterior predictive**: every $\theta$ the posterior finds plausible gets a say, weighted by its posterior probability
    - Derivation, the same marginalisation as the evidence:

$$
\begin{aligned}
    p(y \mid \mathcal{D}) &= \int p(y, \theta \mid \mathcal{D}) \, d\theta && \text{[marginalise over } \theta \text{]} \\
    &= \int p(y \mid \theta, \mathcal{D})\, p(\theta \mid \mathcal{D}) \, d\theta && \text{[product rule]} \\
    &= \int p(y \mid \theta)\, p(\theta \mid \mathcal{D}) \, d\theta && \text{[given } \theta \text{, the new } y \text{ is independent of the old data]}
\end{aligned}
$$

- The integral is intractable for real models, so we approximate it with **posterior draws** $\theta^{(1)}, \dots, \theta^{(S)}$
    - A draw is a random sample from the posterior distribution, like sampling from any other distribution; it is not an observation, and not a per-observation fit
    - Plausible values of $\theta$ get drawn often, implausible ones rarely, so averaging over draws automatically weights by posterior probability
    - MCMC produces these draws directly; with SVI we sample from the fitted approximation (see [[ECP-ApproximateInference]])

$$p(y \mid \mathcal{D}) \approx \frac{1}{S} \sum_{i=1}^S p(y \mid \theta^{(i)})$$

- They differ whenever $p(y \mid \theta)$ is non-linear in $\theta$, since the average of a function isn't the function of the average
- The predictive accounts for parameter uncertainty: if the posterior is unsure, its predictions are less confident
- The project result (predictive wins by a lot at small data) is in [[ECP-HierarchicalPrior]]


# Full Worked Example

**Setup**

- Estimate $\theta \equiv$ the probability a particular 1000-rated player blunders on a given move
    - $\theta$ is a single scalar parameter here, not a vector
- Each move is a **Bernoulli** trial: $y_i = 1$ for a blunder, $0$ otherwise, with $p(y_i \mid \theta) = \theta^{y_i}(1 - \theta)^{1 - y_i}$
    - ie. $p(y_i = 1 \mid \theta) = \theta$ and $p(y_i = 0 \mid \theta) = 1 - \theta$
- Data: 10 moves, 3 blunders, assumed IID

---

**MLE**

> Once again, no prior here, working exclusively with the data

- Likelihood, by the product over IID moves from above:

$$p(\mathcal{D} \mid \theta) = \prod_{i=1}^{10} \theta^{y_i}(1-\theta)^{1-y_i} = \theta^{\sum y_i} (1-\theta)^{10 - \sum y_i} = \theta^3 (1-\theta)^7$$

- Log-likelihood: $\log p(\mathcal{D} \mid \theta) = 3 \log \theta + 7 \log(1 - \theta)$
- Set the derivative to zero:

$$\frac{d}{d\theta}\Big[3 \log \theta + 7 \log(1-\theta)\Big] = \frac{3}{\theta} - \frac{7}{1 - \theta} = 0 \implies 3(1 - \theta) = 7\theta \implies \hat{\theta} = \frac{3}{10} = 0.30$$

- In general $\hat{\theta} = \frac{\text{blunders}}{\text{moves}}$, the observed frequency

---

**Bayesian, with a prior**

- Prior: $\theta \sim \text{Beta}(2, 18)$, mean $2/20 = 0.10$ ("1000s blunder about 10% of the time"; the human rate in the data is 11%)
    - Beta is a distribution over $[0, 1]$, so it suits a probability; it's also **conjugate** to the Bernoulli, which makes the maths below exact (see [[ECP-ConjugatePriors]])
    - Density: $p(\theta) = \frac{1}{B(\alpha, \beta)} \theta^{\alpha - 1}(1-\theta)^{\beta - 1}$, where $B(\alpha, \beta)$ is a normalising constant
- Posterior $\propto$ likelihood $\times$ prior:

$$
\begin{aligned}
    p(\theta \mid \mathcal{D}) &\propto \underbrace{\theta^3 (1-\theta)^7}_{\text{likelihood}} \cdot \underbrace{\tfrac{1}{B(2, 18)}\, \theta^{1} (1-\theta)^{17}}_{\text{prior, Beta}(2, 18)} \\
    &\propto \theta^{3 + 1} (1-\theta)^{7 + 17} && \text{[drop the constant } \tfrac{1}{B(2,18)} \text{, add exponents]} \\
    &= \theta^{5 - 1} (1-\theta)^{25 - 1}
\end{aligned}
$$

- That's exactly the shape of a $\text{Beta}(5, 25)$ density, and since a density's shape fixes its normalising constant, the posterior **is** $\text{Beta}(5, 25)$
    - General rule: $\text{Beta}(\alpha, \beta)$ prior + $h$ blunders in $m$ moves → $\text{Beta}(\alpha + h, \beta + m - h)$, here $\text{Beta}(2 + 3, 18 + 7)$
- The posterior is a whole distribution over $\theta$; to get one estimate we summarise it:
    - **Posterior mean**: for $\text{Beta}(\alpha, \beta)$ it's $\frac{\alpha}{\alpha + \beta} = \frac{5}{30} = 0.167$
    - **MAP**: maximise $\log p(\theta \mid \mathcal{D}) = 4 \log \theta + 24 \log(1-\theta) + \text{const}$, the same calculus as the MLE: $\frac{4}{\theta} = \frac{24}{1-\theta} \implies \theta = \frac{4}{28} = 0.143$
    - MAP is just the MLE calculation with the prior's exponents added, ie. the prior acts like 1 extra blunder and 17 extra clean moves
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
