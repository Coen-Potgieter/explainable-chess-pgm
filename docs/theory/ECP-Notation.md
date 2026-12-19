---
tags:
  - ai-generated
source: "Project docs (docs/report.md §2, src/ecp/hier.py)"
---

> [!summary] Short Version
> - Symbols shared by every note in this topic
> - Follows `docs/report.md` §2, which uses $x$ for features (`docs/design.md` writes $\phi$ for the same thing)

```table-of-contents
```

# Positions and Moves

- $s \equiv \text{Position (the board before the move)}$
- $A(s) \equiv \text{Set of legal moves in } s$, typically 20 to 40 moves
- $a \equiv \text{A legal move}$, $a^* \equiv \text{The move the human actually played}$
- $x(s, a) \equiv \text{Feature vector of move } a \text{ in } s$, length $F$
    - $x_f(s, a)$ is feature $f$, eg. `hangs_value` = pawns' worth of material the move leaves hanging
    - Features are standardised (zero mean, unit s.d.) before fitting, so weights are "per s.d."

# Weights and Probabilities

- $w \equiv \text{Weight vector}$, length $F$, one weight per feature
- $U(a) \equiv w \cdot x(s, a)$, the **utility** (score) of move $a$
- $P(a \mid s) \equiv \text{Probability the player picks } a$
- $\text{NLL} \equiv -\log P(a^* \mid s)$ averaged over positions, in nats

# Indices and Sizes

- $b \equiv \text{Rating band}$, $b = 0, \dots, B-1$ with $B = 7$ (1000–1199, ..., 2200–2399)
- $p \equiv \text{Game phase}$ (opening, middlegame, endgame), $P = 3$
- $f \equiv \text{Feature index}$, $F = 34$
- $w_{b,p} \equiv \text{Weight vector for band } b \text{ and phase } p$, so the full parameter is a $(B \times P \times F) = (7 \times 3 \times 34)$ array

# Hierarchical Prior

- $\tau_f \equiv \text{Random-walk step size of feature } f$ (how fast its weight changes per band)
- $\mu_f \equiv \text{Shared mean of feature } f\text{'s weight in band 0, across phases}$
- $\sigma_f \equiv \text{Spread of band-0 weights across phases}$
- $z_{p,f}, \varepsilon_{b,p,f} \equiv \text{Standard normal draws}$ used in the non-centred parametrisation
- $\mathcal{N}(m, v) \equiv \text{Normal distribution with mean } m \text{ and variance } v$
