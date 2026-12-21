---
tags:
  - ai-generated
source: "Project docs (docs/report.md §2, docs/design.md §3.1, src/ecp/clogit.py). General theory written from knowledge, not checked against a text: cross-check with Train, Discrete Choice Methods with Simulation (2nd ed.), ch 3"
---

> [!summary] Short Version
> - A conditional logit picks one item from a **menu of options**: give every option a score, then softmax the scores into probabilities
> - The score is a weighted sum of the option's features, $U(a) = \mathbf{w} \cdot \mathbf{x}(s, a)$, with **one weight vector shared by all options**
> - "Conditional" because the menu changes every time (each position has its own legal moves) and the features describe the options, not the chooser
> - In this project: options = legal moves, features = tactics and principles, weights = how much a player of a given rating cares about each
> - Each move's score splits exactly into per-feature contributions, which is what makes the explanations faithful

```table-of-contents
```

See [[ECP-Notation]]. Features are defined in [[ECP-Features]]; NLL and top-1 in [[ECP-Evaluation]].

# Overview

## What Is It?

- Think of choosing a dish off a menu: you look at each dish's properties (price, spice, size), mentally score each dish with your own tastes, and usually pick the best scoring one, but not always
- The conditional logit is exactly that, made probabilistic:
    1. Describe every legal move with the same list of features, eg. "wins 1 pawn", "leaves 3 pawns hanging", "gives check"
    2. Score each move: $U(a) = \sum_f w_f \, x_f(s, a)$
    3. Turn the scores into probabilities with a softmax over the legal moves
- High-scoring moves are likely, low-scoring moves are unlikely, nothing is impossible
- It's the same maths as the final softmax layer of a classifier, but the "classes" are the legal moves of this particular position

## Why Do We Care?

- We want a model of *human* choice, not best play: humans pick the "obvious" move most of the time and something else sometimes, and a probability distribution captures that
- The weights are readable: $w_{\texttt{hangs\_value}} = -3.3$ for 2200s vs $-1.8$ for 1000s (opening) literally says "strong players avoid hanging material about twice as hard"
- Explanations are exact, not post-hoc (see [Explanations](#explanations))
- The log-likelihood is concave in $\mathbf{w}$, so fitting has one optimum and no local-minima drama

# Method

## The Model

$$U(a) = \mathbf{w} \cdot \mathbf{x}(s, a)$$

- **Bold means vector**, here and in every note: $\mathbf{w}$ and $\mathbf{x}(s, a)$ both have length $F$ (34), one entry per feature; plain $w_f$, $x_f$ are single entries
- The dot product turns two vectors into one number, so the score $U(a)$ is a scalar:

$$U(a) = \mathbf{w} \cdot \mathbf{x}(s, a) = \sum_{f=1}^{F} w_f \, x_f(s, a) = w_1 x_1(s, a) + w_2 x_2(s, a) + \dots + w_F x_F(s, a)$$

- $\mathbf{w}$ is the same for every move; only $\mathbf{x}(s, a)$ changes from move to move
- The softmax then takes the vector of all the position's scores, $\mathbf{U} = \big(U(a)\big)_{a \in A(s)}$, one entry per legal move, and returns a vector of probabilities of the same length; $P(a \mid s)$ is its entry for move $a$

$$
\begin{aligned}
    P(a \mid s) &= \text{softmax}(\mathbf{U})_a \\
    &= \frac{\exp U(a)}{\sum_{a' \in A(s)} \exp U(a')}
\end{aligned}
$$

- The denominator sums over the legal moves of *this* position only, so probabilities sum to 1 over $A(s)$
- In the project the weights also depend on band and phase: $\mathbf{w} \to \mathbf{w}_{b,p}$ (see [[ECP-HierarchicalPrior]])
- **Note:** If you're a touch lost, this second equation is simply the softmax function

## Why a Softmax? (Random Utility)

- The softmax isn't arbitrary; it falls out of a simple story about noisy decisions (McFadden's random utility model) (not in source)
- Suppose the player's true value for move $a$ is $U(a) + \epsilon_a$, where $\epsilon_a$ is noise from things we didn't model (mood, time pressure, a feature we don't have)
- The player picks the move with the highest true value
- If the $\epsilon_a$ are independent with a **Gumbel** distribution, then $P(a = \arg\max)$ is exactly the softmax above (not in source)
    - Gumbel is the distribution of a maximum of many random things, so it's a natural choice for "noise"; the real reason it's used is that it gives this closed form
- Thus a weight's size is measured *relative to the noise*: doubling all weights is like halving the noise, ie. a more deterministic player

> [!note] Why noise at all, and why Gumbel rather than Normal (not in source)
> - **Why noise:** without it the model is a pure argmax, so every move except the top-scoring one gets probability 0. The first time a human plays any other move, the likelihood is 0 (log-likelihood $-\infty$) and nothing can be fitted. The noise is what turns a ranking into a probability model
> - **Why on every move:** the noise stands for whatever we didn't put in $\mathbf{x}(s,a)$, and that differs move by move (this move fits a plan we don't encode, that one the player simply didn't notice). So each move gets its own $\epsilon_a$
> - **Why Gumbel:** independent Gumbel noise gives the softmax, which is one line to compute, and its gradient is the simple "observed minus expected features"
>     - Independent **Normal** noise gives the **probit** model instead. The probability of the argmax is then a ~30-dimensional Gaussian integral per position with no closed form, so it has to be simulated, which is far slower and noisier to fit
>     - The two give almost the same predictions: what matters is the *difference* of two noises, and the difference of two Gumbels is a logistic distribution, which is very close to a Normal. So the choice is convenience at almost no cost, not style points
> - **The catch:** the noise being *independent* across moves is what causes IIA (below), whether it's Gumbel or Normal. A probit with correlated noise (similar moves get similar noise) avoids IIA, but at that computational cost

## Why "Conditional"?

| | Logistic regression | Multinomial logit | Conditional logit |
|:--|:--|:--|:--|
| Options | 2, fixed | $K$ classes, fixed | A different menu each time ($A(s)$) |
| Features describe | The example | The example (chooser) | Each option |
| Weights | One vector | One vector **per class** | One vector **shared** by all options |
| Example | Spam or not | Which digit is this? | Which legal move is played? |

- Multinomial logit can't work here: there's no fixed list of "move classes", since $e4$ in one position has nothing in common with $e4$ in another
- Conditional logit only needs every option described by the same features, so it handles a 3-move position and a 45-move position with the same 34 weights
- The likelihood is "conditional" on the choice set: we model which move was picked *given* the menu (not in source)

## Only Differences Matter

- Adding a constant $c$ to every move's score changes nothing: $\frac{e^{U(a)+c}}{\sum e^{U(a')+c}} = \frac{e^{U(a)}}{\sum e^{U(a')}}$
- So a feature that is the same for every legal move (eg. the player's rating, or the material count *before* the move) has no effect at all
- This is why most features are *changes caused by the move* (change in king safety, material won), and why rating enters through the weights $\mathbf{w}_b$ rather than as a feature

## Explanations

- Compare two moves $a$ and $c$:

$$
U(a) - U(c) = \sum_f w_f \big(x_f(s, a) - x_f(s, c)\big)
$$

- Each term $w_f (x_f(s,a) - x_f(s,c))$ is exactly how much feature $f$ pushes the model towards $a$ over $c$
- The terms add up to the whole difference, and the log-odds of $a$ over $c$ is $\log \frac{P(a)}{P(c)} = U(a) - U(c)$
- Thus the explanation is the model itself, not an approximation of it (unlike SHAP/LIME on a neural net)
- Rating contrasts come from the same thing with two weight vectors: "a 2000 prefers $c$ because $\mathbf{w}_{2000} \cdot \Delta \mathbf{x}$ is bigger"

## Fitting

- Maximise the log-likelihood of the moves humans actually played, over all positions $n$:

$$\ell(\mathbf{w}) = \sum_n \log P(a^*_n \mid s_n) = \sum_n \Big( U(a^*_n) - \log \sum_{a' \in A(s_n)} e^{U(a')} \Big)$$

- Concave in $\mathbf{w}$: the first term is linear and log-sum-exp is convex
- The gradient has a nice reading:

$$\nabla_\mathbf{w} \ell = \sum_n \Big( \mathbf{x}(s_n, a^*_n) - \mathbb{E}_{a \sim P(\cdot \mid s_n)}\big[\mathbf{x}(s_n, a)\big] \Big)$$

- ie. "features of the move humans played" minus "features the model expects them to play"
- At the optimum the two match on average: if humans leave 0.2 pawns hanging per move, the fitted model also leaves 0.2 on average (moment matching)
- The project uses L-BFGS on this (with a small L2 penalty, ie. a weak Gaussian prior, see [[ECP-BayesianBasics]]) for the MLE fits, and NumPyro for the Bayesian one (see [[ECP-HierarchicalPrior]])
- This moment matching is what later calibrates the bots' blunder rate (see [[ECP-Calculation]])

> [!warning] IIA
> - The conditional logit assumes **independence of irrelevant alternatives** (IIA): the odds of $a$ vs $c$ don't depend on what other moves exist
> - Consequence: adding a near-duplicate of $a$ steals probability from every move proportionally, instead of mostly from $a$ (not in source)
> - **Example** (not in source): a pawn on b2 can recapture on c3, and the alternative is the quiet Nf3. Humans recapture 60% of the time, so the model learns utilities with odds 60 : 40
>     - Now take the same position with pawns on b2 *and* d2, so bxc3 and dxc3 both recapture and look the same to the features
>     - A human still decides "recapture or not" first (60 : 40) and then picks a pawn: bxc3 30%, dxc3 30%, Nf3 40%
>     - The logit gives both recaptures the same utility, so the odds become 60 : 60 : 40, ie. bxc3 37.5%, dxc3 37.5%, Nf3 25%. Nf3 has lost 15 points only because a second way to do the same thing exists
> - Why it matters in chess: positions are full of near-duplicate moves (a rook to any square on an open file, several waiting king moves, two ways to recapture). The logit gives an idea more probability the more moves carry it out, which distorts both predictions and the probabilities quoted in explanations
> - The M7 mixture models (see [[ECP-Mixtures]]) and the Bayesian posterior predictive both relax this, which is part of why they predict better

# Full Worked Example

- A position with 3 legal moves and 3 features (unstandardised, made-up weights for clarity)

| Move | `see_gain` (pawns won) | `hangs_value` (pawns left hanging) | `is_check` |
|:--|:--|:--|:--|
| $a$: Qxf7+ | 1 | 9 (queen hangs) | 1 |
| $b$: Nf3 | 0 | 0 | 0 |
| $c$: dxe5 | 1 | 0 | 0 |

- Weights:
    - 1200: $\mathbf{w} = (1.0, -0.3, 0.8)$, likes checks, barely cares about hanging pieces
    - 2000: $\mathbf{w} = (1.2, -0.6, 0.3)$

---

**1200 player**

- Scores:
    - $U(a) = 1.0 \cdot 1 - 0.3 \cdot 9 + 0.8 \cdot 1 = -0.9$
    - $U(b) = 0$
    - $U(c) = 1.0 \cdot 1 = 1.0$
- Exponentiate: $e^{-0.9} = 0.407$, $e^{0} = 1$, $e^{1.0} = 2.718$, sum $= 4.125$
- Probabilities: $P(a) = 0.099$, $P(b) = 0.242$, $P(c) = 0.659$

---

**2000 player**

- Scores: $U(a) = 1.2 - 5.4 + 0.3 = -3.9$, $U(b) = 0$, $U(c) = 1.2$
- Exponentiate: $0.020$, $1$, $3.320$, sum $= 4.340$
- Probabilities: $P(a) = 0.005$, $P(b) = 0.230$, $P(c) = 0.765$

---

**Explanation of $a$ vs $c$ for the 1200**

- $U(a) - U(c) = \underbrace{1.0(1-1)}_{\text{see\_gain}: \, 0} + \underbrace{(-0.3)(9-0)}_{\text{hangs}: \, -2.7} + \underbrace{0.8(1-0)}_{\text{check}: \, +0.8} = -1.9$
- Read off: "the check pulls you towards Qxf7+ (+0.8), but hanging the queen pushes you away harder (−2.7)"
- Contrast: for the 2000, hanging the queen costs $-5.4$ and the check only gives $+0.3$, so Qxf7+ drops from 10% to 0.5%

# Videos

- [StatQuest: Logistic Regression](https://www.youtube.com/watch?v=yIYKR4sgzI8): the two-option special case, good for the "linear score → probability" picture and maximum likelihood
