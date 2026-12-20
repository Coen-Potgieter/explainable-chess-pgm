---
tags:
  - ai-generated
source: "Written from general knowledge, not checked against a text: cross-check with Bishop, Pattern Recognition and Machine Learning, ch 8, and Sutton & McCallum, An Introduction to Conditional Random Fields, §1–2. Project links: docs/design.md §3.1–3.3, src/ecp/hier.py"
---

> [!summary] Short Version
> - A **probabilistic graphical model (PGM)** is a joint probability distribution written as a product of small local pieces, with a graph showing which variables each piece touches
> - **Directed** graphs (Bayesian networks): each node has a distribution given its parents; good for "this generates that" stories like priors → weights → data
> - **Undirected** graphs (Markov random fields, CRFs): products of non-negative **factors**, normalised at the end; the conditional logit is the simplest CRF
> - The project's model is both: a directed chain over band weights (the hierarchy) on top of a log-linear factor over legal moves (the choice)
> - Missing edges are the content of a PGM: they state **conditional independences**, which make learning and inference tractable

```table-of-contents
```

See [[ECP-Notation]]. Assumes [[ECP-BayesianBasics]].

# Overview

## What Is It?

- A full joint distribution over many variables is hopeless to write down: 30 binary variables already need $2^{30}$ numbers
- But most variables only *directly* depend on a few others; a PGM writes the joint as a product of those local dependencies
- The graph is the bookkeeping: nodes are variables, edges say which local pieces connect them
- **Example:** rating → how carefully you calculate → whether you blunder. Rating affects blunders, but only *through* calculation, so given calculation, rating tells us nothing more; that's a missing edge from rating to blunder

## Why Do We Care?

- The project is pitched as a PGM project, so it's worth being precise about which parts are graphical
- Conditional independences decide what information flows where, eg. why data from the 1800 band changes our estimate for the 1400 band
- The same picture covers the hierarchy (M3), the latent styles (M7) and the explanations

# Directed Models (Bayesian Networks)

## Factorisation

- A directed acyclic graph; the joint is the product of each node given its parents:

$$p(x_1, \dots, x_m) = \prod_{j=1}^{m} p(x_j \mid \text{parents}(x_j))$$

- **Example:** rating $R$ → calculation $C$ → blunder $Bl$ gives $p(R, C, Bl) = p(R)\,p(C \mid R)\,p(Bl \mid C)$
- Reads as a generative story: first draw $R$, then $C$ given $R$, then $Bl$ given $C$
- **Plates** (boxes in a diagram) mean "repeat this for every $n$", eg. one choice node per position

### Diagram

```mermaid
graph LR
    R["rating R"] --> C["calculation C"] --> Bl["blunder Bl"]
```

## Conditional Independence in a Chain

- In a chain $A \to B \to C$: $A \perp C \mid B$ (knowing $B$ blocks the path)
- But without observing $B$, $A$ and $C$ are dependent: information flows along the chain
- **In the project:** the band weights form a chain $\mathbf{w}_0 \to \mathbf{w}_1 \to \dots \to \mathbf{w}_6$ (see [[ECP-HierarchicalPrior]])
    - Given $\mathbf{w}_2$ and $\mathbf{w}_4$, the band-3 weights don't depend on any other band's weights
    - But we never observe the weights, only moves, so data from every band flows along the chain and informs every other band, most strongly its neighbours

### Diagram

- Shaded nodes are observed: data enters at the bottom and spreads sideways along the chain

```mermaid
graph LR
    W0["w_0"] --> W1["w_1"] --> W2["w_2"] --> D["..."] --> W6["w_6"]
    W0 --> A0["moves, band 0"]
    W1 --> A1["moves, band 1"]
    W2 --> A2["moves, band 2"]
    W6 --> A6["moves, band 6"]
    classDef obs fill:#bbb,stroke:#333,color:#000
    class A0,A1,A2,A6 obs
```
- Other structures (forks, colliders, "explaining away") matter in general but not for this model, so we skip them (see the video)

# Undirected Models and CRFs

## Factors

- An undirected model writes the distribution as a normalised product of non-negative **factors** $\Phi_j$ over subsets of variables:

$$p(y) = \frac{1}{Z} \prod_j \Phi_j(y_{C_j}), \qquad Z = \sum_{y} \prod_j \Phi_j(y_{C_j})$$

- Factors aren't probabilities, just "compatibility scores"; $Z$ (the **partition function**) makes it sum to 1
- **Log-linear** factors: $\Phi(y) = \exp(\mathbf{w} \cdot \mathbf{x}(y))$, so the log-probability is linear in the weights

## CRFs and the Conditional Logit

- A **conditional random field (CRF)** is an undirected model of outputs $y$ *given* inputs, $p(y \mid s) = \frac{1}{Z(s)} \prod_j \Phi_j(y, s)$
    - The input isn't modelled, only conditioned on; we never ask "how likely is this position?"
- The conditional logit is the CRF with **one output variable** (the move) and **one log-linear factor**:

$$P(a \mid s) = \frac{\exp(\mathbf{w} \cdot \mathbf{x}(s, a))}{Z(s)}, \qquad Z(s) = \sum_{a' \in A(s)} \exp(\mathbf{w} \cdot \mathbf{x}(s, a'))$$

- $Z(s)$ is the softmax denominator, and it's cheap here (a sum over ~31 moves); in big CRFs (eg. labelling every word in a sentence jointly) $Z$ is the hard part
- Why mention it: the feature-weight-factor view is what generalises, eg. adding a second output (the opponent's reply) would be a two-variable CRF

### Diagram

- Shaded = input, conditioned on; edges are undirected
- A general CRF has many outputs linked to each other, not just inputs feeding one output; the conditional logit is the one-output special case

```mermaid
graph LR
    subgraph CL["Conditional logit: one output"]
        S["position s"] --- A["move a"]
    end
    subgraph LC["Linear-chain CRF: many outputs"]
        X["sentence x"] --- Y1["tag y1"]
        X --- Y2["tag y2"]
        X --- Y3["tag y3"]
        Y1 --- Y2 --- Y3
    end
    classDef obs fill:#bbb,stroke:#333,color:#000
    class S,X obs
```

# The Project's Model as a PGM

## Full Factorisation

- For the hierarchical v2 model, with plates over phases $p$, bands $b$ and positions $n$:

$$p(\mu, \sigma, \tau, W, a^*_{1:N} \mid s_{1:N}) = \underbrace{p(\mu)\,p(\sigma)\,p(\tau)}_{\text{hyperpriors}} \; \prod_{p} \Big[ \underbrace{p(\mathbf{w}_{0,p} \mid \mu, \sigma)}_{\text{band 0}} \prod_{b=1}^{6} \underbrace{p(\mathbf{w}_{b,p} \mid \mathbf{w}_{b-1,p}, \tau)}_{\text{random walk}} \Big] \; \prod_{n} \underbrace{P(a^*_n \mid s_n, \mathbf{w}_{b_n, p_n})}_{\text{conditional logit}}$$

- The directed part is the hierarchy; each choice term is the one-factor CRF above
- Each position's choice depends only on its own band and phase's weights: that's the conditional independence that makes the likelihood a cheap sum over positions

### Diagram

```mermaid
graph LR
    MS["μ, σ"] --> W0
    T["τ"] --> W1
    T --> W6
    subgraph P["plate: each phase p"]
        W0["w_0,p"] --> W1["w_1,p"] --> D["..."] --> W6["w_6,p"]
    end
    subgraph N["plate: each position n"]
        S["position s_n"] --> A["move a*_n"]
    end
    P -->|"weights of this player's band and phase"| A
    classDef obs fill:#bbb,stroke:#333,color:#000
    class S,A obs
```

## Latent Variables (M7)

- The mixture adds an unobserved node: a style $c_n$ per decision, with $\text{band} \to c_n \to a^*_n$

```mermaid
graph LR
    B["band b"] --> C["style c (latent)"]
    C --> A["move a*"]
    S["position s"] --> A
    W["style weights w_k"] --> A
```

- Because $c_n$ is never observed, the likelihood sums it out: $P(a^* \mid s, b) = \sum_k P(c = k \mid b)\, P(a^* \mid s, \mathbf{w}_k)$ (see [[ECP-Mixtures]])

> [!info] How "PGM" Is This?
> - The graph is simple: a chain over parameters plus one factor per decision, with no loops and no hard inference over many output variables
> - The PGM content is the structure over *parameters* (partial pooling, uncertainty) and the latent class, rather than a big graph over observed variables
> - That's honest to say in an application: the value is interpretability and calibrated uncertainty, not graph complexity

# Videos

- [Nando de Freitas, Undergraduate Machine Learning 7: Bayesian networks](https://www.youtube.com/watch?v=XgP2hmf7X4U): directed models, conditional independence, explaining away (UBC lecture)
