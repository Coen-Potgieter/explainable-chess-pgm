---
tags:
  - ai-generated
source: "Project docs (docs/report.md §2, §4.6–4.8; src/ecp/hier.py, src/ecp/lookahead.py, scripts/play_m10.py)"
---

> [!summary] Short Version
> - Symbols shared by every note in this topic
> - Follows `docs/report.md`, with two renames to avoid clashes: the softmin temperature is $T_b$ (report: $\tau_b$) and generic parameters are $\theta$

```table-of-contents
```

# Conventions

- **Bold** symbols are vectors ($\mathbf{w}$, $\mathbf{x}(s, a)$, $\mathbf{r}_b$, $\boldsymbol{\phi}$); plain symbols with a feature index are their entries ($w_f$, $x_f$)

# Positions and Moves

- $s \equiv \text{Position (the board before the move)}$
- $A(s) \equiv \text{Set of legal moves in } s$, 31 on average in the data
- $a \equiv \text{A legal move}$, $a^* \equiv \text{The move the human actually played}$
- $\mathbf{x}(s, a) \equiv \text{Feature vector of move } a \text{ in } s$, length $F$ (`design.md` writes this as $\boldsymbol{\phi}(s, a)$)
    - $x_f(s, a)$ is feature $f$, eg. `hangs_value` = pawns' worth of material the move leaves hanging
    - Features are standardised before fitting (see [[ECP-Features]])
- $n \equiv \text{Index over positions in a dataset}$, $N \equiv \text{Number of positions}$

# Weights and Probabilities

- $\mathbf{w} \equiv \text{Weight vector}$, length $F$, one weight per feature
- $U(a) \equiv \mathbf{w} \cdot \mathbf{x}(s, a)$, the **utility** (score) of move $a$
- $P(a \mid s) \equiv \text{Probability the player picks } a$
- $\text{NLL} \equiv -\frac{1}{N}\sum_n \log P(a^*_n \mid s_n)$, in nats

# Indices and Sizes

- $b \equiv \text{Rating band}$, $b = 0, \dots, B-1$ with $B = 7$ (1000–1199, ..., 2200–2399)
- $p \equiv \text{Game phase}$ (opening, middlegame, endgame), $P = 3$
- $f \equiv \text{Feature index}$, $F = 34$
- $\mathbf{w}_{b,p} \equiv \text{Weight vector for band } b \text{ and phase } p$, so the full parameter is a $(B \times P \times F) = (7 \times 3 \times 34)$ array

# Bayesian Inference

- $\theta \equiv \text{All unknown parameters}$ (generic), $\mathcal{D} \equiv \text{Observed data}$
- $p(\theta) \equiv \text{Prior}$, $p(\mathcal{D} \mid \theta) \equiv \text{Likelihood}$, $p(\theta \mid \mathcal{D}) \equiv \text{Posterior}$
- $\theta^{(i)} \equiv \text{The } i\text{-th posterior draw}$, $S \equiv \text{Number of draws}$
- $q(\theta) \equiv \text{Variational approximation to the posterior}$
- $\mathcal{N}(m, v) \equiv \text{Normal distribution with mean } m \text{ and variance } v$
- $\text{Beta}(\alpha, \beta) \equiv \text{Beta distribution on } [0, 1]$; $\alpha, \beta$ act as pseudo-counts of successes and failures (context separates this $\beta$ from $\beta_k$ below)
- $h \equiv \text{Successes (eg. blunders) in } m \text{ trials}$
- $\mathbb{E}[X] \equiv \text{Mean (expected value)}$, $\text{Var}(X) \equiv \text{Variance}$; other families ($\text{Dirichlet}$, $\text{Gamma}$, $\text{HalfNormal}$, $\text{Laplace}$, $\text{Gumbel}$) are defined in [[ECP-Distributions]]
- $\text{KL}(q \,\|\, p) \equiv \text{Kullback–Leibler divergence from } q \text{ to } p$

# Hierarchical Prior

- $\tau_f \equiv \text{Random-walk step size of feature } f$ (how fast its weight changes per band)
- $\mu_f \equiv \text{Shared mean of feature } f\text{'s weight in band 0, across phases}$
- $\sigma_f \equiv \text{Spread of band-0 weights across phases}$
- $z_{p,f}, \varepsilon_{b,p,f} \equiv \text{Standard normal draws}$ used in the non-centred parametrisation

# Mixtures (M7)

- $K \equiv \text{Number of latent classes (styles)}$, $k \equiv \text{Class index}$
- $c \equiv \text{Latent class of a decision (or of a player-game)}$
- $\pi_{b,k} \equiv P(c = k \mid b)$, the **mixing weights**: how often band $b$ uses style $k$
- $\mathbf{w}_k \equiv \text{Weights of style } k$

# Lookahead (M9)

- $\boldsymbol{\psi}(s, a) \equiv \text{Move-habit features}$ (piece moved, check, capture, ...)
- $\boldsymbol{\phi}(t) \equiv \text{Position features of any position } t$, from the root mover's perspective
- $s_a \equiv \text{Position after move } a$, $s_{a a'} \equiv \text{Position after } a \text{ then reply } a'$
- $\mathbf{r}_b \equiv \text{Habit weights}$, $\mathbf{v}_b \equiv \text{Position-value weights}$, $V_b(t) \equiv \mathbf{v}_b \cdot \boldsymbol{\phi}(t)$
- $Q(s, a) \equiv \text{Value of move } a$ under a given depth
- $T_b \equiv \text{Softmin temperature}$ (report: $\tau_b$), $\pi_b \equiv \text{Share of depth-0 decisions}$

# Calculation (M10)

- $k \equiv \text{Stockfish search depth}$ (1, 2, 4, 6, 10); context separates it from the class index
- $\ell_k(s, a) \equiv \text{Pawns lost vs the best move at depth } k$, clipped to $[0, 15]$ (report: `loss_k`)
- $\beta_k(s, a) \equiv \mathbb{1}[\ell_k \ge 3]$ (report: `blunder_k`)
- $c_b, d_b \equiv \text{Weights on } \ell_k \text{ and } \beta_k$ for band $b$

# Ratings

- $R_i \equiv \text{Elo rating of player (or bot) } i$
- $E_{ij} \equiv P(i \text{ beats } j)$, the expected score of $i$ against $j$
