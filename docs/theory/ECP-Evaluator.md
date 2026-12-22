---
tags:
  - ai-generated
source: "Project code and results (src/ecp/lookahead.py, src/ecp/depth.py, scripts/run_m9.py, results/m9/); docs/report.md §4.7. The cancellation argument, the MAP reading of the L2 penalty and the softmin decomposition are derived here (not in source)"
---

> [!summary] Short Version
> - The M9 model splits the base model's features in two: **move habits** $\boldsymbol\psi(s,a)$, which describe the move itself (piece moved, capture, check, castling, ...), and **position features** $\boldsymbol\phi(t)$, which describe a board (material, threats, king safety, pawn structure, ...)
> - A move's score is habits plus the value of the position it leads to: $Q(s,a) = \mathbf{r}_b \cdot \boldsymbol\psi(s,a) + \mathbf{v}_b \cdot \boldsymbol\phi(\text{position after } a)$
> - At depth 0 this is **nearly the same model** as the base model, because a position feature after the move is a "change caused by the move" plus a constant, and constants cancel in the softmax. The real gain is that $V_b$ can be applied to positions *after the reply*, so lookahead becomes possible
> - It was fitted by **maximum likelihood** (L-BFGS with a small L2 penalty), with weights **per band only**: no phases, no hierarchy, no posterior. Its intervals are bootstraps of NLL gains, not weight uncertainty
> - The depth-1 score is still explainable feature by feature: the softmin equals a **weighted average of the reply positions** (weighted toward the replies the player fears) plus a small, featureless term

```table-of-contents
```

See [[ECP-Notation]]. Builds on [[ECP-ConditionalLogit]] and [[ECP-Features]]; the lookahead built on top of it is in [[ECP-Lookahead]].

# Overview

## What Is It?

- The base model asks "what does this move *do*?": wins a pawn, develops a knight, gives check
- The evaluator model asks "what does the board look like *after* this move, and what kind of move is it?"
- Two parts:
    - **Position evaluator** $V_b(t) = \mathbf{v}_b \cdot \boldsymbol\phi(t)$: a small hand-built engine evaluation whose weights are learned per rating band. It can score *any* position, not just the one after our move
    - **Move habits** $\mathbf{r}_b \cdot \boldsymbol\psi(s,a)$: preferences about the move itself that aren't about the resulting position. "Weaker players like knight moves", "players like giving check", "castling is attractive in itself"

## Why Do We Care?

- It's the only form of the model in which lookahead is coherent (see [[ECP-Lookahead]])
- It's the "board evaluation approach": judge the move by the position it creates. In the M9 results, that approach paid off in middlegames and endgames, not openings (see [Project Results](#project-results))

# The Features

All position features are taken from the **root mover's perspective** ("us"), whoever is to move in $t$. So "material +2" always means *we* are two pawns up, even in the position after the opponent's reply.

## Position Features $\boldsymbol\phi(t)$ (19)

| Feature | Meaning (own minus opponent unless stated) |
|:--|:--|
| `material` | Material balance in pawns |
| `swing` | Best SEE capture available to the **side to move**, signed for us (+3 if we're to move and can win 3; −3 if they are) |
| `threat` | Best capture the side *not* to move would have if it could move again (null move), signed for us |
| `mate_threat` | Side to move has a mate in one (+1 us, −1 them) |
| `mated` | Checkmate on the board (+1 they're mated, −1 we are) |
| `center_control` | Attacks on d4, e4, d5, e5 |
| `mobility` | Our legal moves / 10 |
| `opp_mobility` | Their legal moves / 10 |
| `king_shield` | Pawns in front of the king |
| `king_exposure` | Their attacks on our king zone (ours only) |
| `king_pressure` | Our attacks on their king zone (ours only) |
| `isolated` | Isolated pawns |
| `doubled` | Doubled pawns |
| `passed` | Passed pawns, each weighted by rank / 7 |
| `undeveloped` | Minor pieces still on their starting squares |
| `rook_files` | How open the files of our rooks are |
| `king_centre_end` | King centralisation, only when non-pawn material ≤ 13 (endgame) |
| `king_centre_mid` | The same, otherwise |
| `simplify` | Our material lead at the root (capped at ±5) × minus the non-pawn material left: rewards trading pieces when ahead |

## Move Habits $\boldsymbol\psi(s,a)$ (16)

| Feature | Meaning |
|:--|:--|
| `is_capture`, `is_check`, `is_recapture` | Kind of move |
| `promotes`, `underpromotes` | Promotes to a queen; promotes to anything else |
| `castles`, `forfeits_castling` | Castles; loses castling rights without castling |
| `early_queen` | Queen move in the first 10 moves |
| `retreat`, `advance` | Piece moves backwards; ranks gained / 7 |
| `center_pawn` | Pawn move to a centre square |
| `piece_knight` ... `piece_king` | Which piece moved (pawn is the baseline) |

## How They Map to the Base Features (not in source)

| Base feature (move model) | Evaluator counterpart |
|:--|:--|
| `see_gain`, `hangs_value` | `material` after the move, plus `swing` (what the opponent can now capture) |
| `threat_value`, `escapes` | `threat` |
| `is_mate`, `allows_mate` | `mated`, `mate_threat` |
| `center_control`, `king_shield`, `king_exposure`, `king_pressure`, `mobility`, `opp_mobility` | The same names, now as position features (several now own minus opponent) |
| `develops` | `undeveloped` |
| `creates_isolated`, `creates_doubled` | `isolated`, `doubled`, **now including the opponent's pawns** |
| `passed_push` | `passed` |
| `rook_open_file` | `rook_files` |
| `king_activity` | `king_centre_end`, `king_centre_mid` |
| `simplify_when_ahead` | `simplify` |
| `is_capture`, `is_check`, `castles`, piece indicators, `retreat`, `advance`, ... | Stay as move habits |

- Rule of thumb: if a feature is about the **board**, it became a position feature; if it's about the **act of moving**, it stayed a habit
- Some things can't be written as a property of a board (castling as an act, which piece moved), which is why habits exist at all

# Method

## The Model

$$
\begin{aligned}
V_b(t) &= \mathbf{v}_b \cdot \boldsymbol\phi(t) \\
Q_0(s,a) &= \mathbf{r}_b \cdot \boldsymbol\psi(s,a) + V_b(s_a) \\
P(a \mid s) &= \text{softmax}_{a \in A(s)}\, Q_0(s,a)
\end{aligned}
$$

- $s_a$ is the position after playing $a$ in $s$
- Parameters per band: $\mathbf{r}_b$ (16 habits) and $\mathbf{v}_b$ (19 evaluator weights), so 35 per band, 245 in total, plus $T_b$ and $\pi_b$ for the lookahead variants (see [[ECP-Lookahead]])

## Why Depth 0 Is Nearly the Base Model (not in source)

- In a softmax, adding the same constant to every move's score changes nothing
- Write a position feature after the move as "before" plus "change": $\phi_f(s_a) = \phi_f(s) + \Delta_f(s,a)$
- $\phi_f(s)$ is the same for every legal move, so it cancels, and $v_f \phi_f(s_a)$ acts exactly like $v_f \Delta_f(s,a)$, a "change caused by the move" feature
- So at depth 0 the evaluator *is* a move model with a reworded feature set. That's why it cost only 0.010 nats against the base features (check S1)
- The difference comes from:
    1. **Wording**: own minus opponent everywhere, so the opponent's pawn structure, centre control and so on count too
    2. **Lookahead**: $V_b$ can now be applied to $s_{aa'}$, the position after the reply, where "before" no longer cancels because each move leads to different replies
- So "move model or evaluator?" isn't really a choice of model at depth 0. It's a choice of **feature wording**, and of **whether we want lookahead**

## Fitting: MLE, Not a Posterior

- Objective: mean NLL over positions + $\tfrac{1}{2}\lambda(\|\mathbf{r}\|^2 + \|\mathbf{v}\|^2)$ with $\lambda = 10^{-4}$, minimised by L-BFGS (`src/ecp/depth.py`)
- Weights are **per band**, with **no phase split** and **no random-walk prior**, on a 28,000-position training subsample (29.2M reply positions for depth 1)
- So there is **no posterior** for this model, only point estimates
    - Intervals in the M9 results are game bootstraps of NLL *gains*, not uncertainty about weights
- The L2 penalty is a MAP estimate under a Gaussian prior, and it's less weak than it looks (not in source)
    - The penalty is on the **mean** NLL; multiplied by $N$, the prior precision is $N\lambda = 28{,}000 \times 10^{-4} = 2.8$, ie. $\mathcal{N}(0, 0.6^2)$ on standardised weights
    - The same scaling point is what's parked for [[ECP-BayesianBasics]]
- Why not Bayesian: every likelihood evaluation at depth 1 touches all 29M reply positions, so SVI over the hierarchical prior would be expensive. It's possible with minibatches, but it hasn't been done

# Explaining a Move with the Evaluator (not in source)

- **Depth 0**: exactly linear, like the base model. The gap between two moves splits into habit terms plus evaluator terms: $Q_0(a) - Q_0(c) = \sum_k r_k[\psi_k(a) - \psi_k(c)] + \sum_f v_f[\phi_f(s_a) - \phi_f(s_c)]$
    - eg. "Nf3 over h3: it develops a piece (`undeveloped` −1 × −0.5), adds centre control, and it's a knight move, which 1000s like"
- **Depth 1**: the softmin isn't linear, but it has an exact decomposition. With reply weights $w_j = \text{softmax}_j(-x_j / T)$, where $x_j = V_b(s_{aa'_j})$:

$$
\text{softmin}_T(x) = \underbrace{\sum_j w_j x_j}_{\text{feared-reply average}} + \underbrace{T \sum_j w_j \log(m\, w_j)}_{\ge 0,\ \text{no features}}
$$

- The first term is a weighted average of the reply positions, weighted toward the replies that are bad for us. Since $V_b$ is linear, it splits into features: $v_f \sum_j w_j \phi_f(s_{aa'_j})$
- The second term is $T$ times a KL divergence between the reply weights and uniform. It's a small bonus when the danger is concentrated in a few replies, and has no feature meaning
- So a depth-1 explanation reads: "after Nf3, the replies you should fear (mostly ...Bxf3, 95% of the weight) leave you with: material −0.3, centre +1, ..."
- Checked on the worked example in [[ECP-Lookahead]]: $x = (1, 0.5, -3)$, $T = 1$ gives $w = (0.018, 0.029, 0.954)$, a feared-reply average of −2.83, a bonus of +0.88, total −1.95 ✓

# Project Results

## Fitted Weights (Depth 1, standardised)

| Feature | 1000 | 1600 | 2200 |
|:--|:--|:--|:--|
| `material` | 3.03 | 4.37 | 4.83 |
| `swing` | 2.20 | 3.65 | 4.52 |
| `simplify` | 0.54 | 2.20 | 1.44 |
| `passed` | 0.54 | 0.54 | 0.66 |
| `undeveloped` | −0.44 | −0.50 | −0.51 |
| `opp_mobility` | −0.49 | −0.48 | −0.39 |
| `king_shield` | −0.04 | 0.06 | 0.32 |
| `isolated` | −0.02 | −0.02 | −0.23 |
| `doubled` | 0.53 | 0.46 | 0.32 |
| `piece_knight` (habit) | 0.19 | 0.13 | 0.07 |
| `early_queen` (habit) | −0.07 | −0.14 | −0.23 |
| $T_b$ | 0.56 | 0.60 | 0.56 |

- Material and the opponent's capture chances (`swing`) grow with rating, as in the base model
- King shield and isolated-pawn penalties only appear at the top band: positional judgement that weaker players don't show
- Habits are small next to the evaluator; the knight-move habit fades with rating
- `doubled` is **positive**: the model likes positions where *we* have more doubled pawns than the opponent, which is counter-intuitive. It's probably a proxy for recaptures toward the centre, which create doubled pawns but are good moves. Worth a look in the feature discussion

## By Phase

Gain of depth 1 over depth 0 (nats per position, 90% bootstrap interval, validation subsample, `results/m9/strata.csv`):

| Phase | 1000–1599 | 1600–2399 |
|:--|:--|:--|
| Opening | −0.023 [−0.050, +0.001] | −0.007 [−0.030, +0.015] |
| Middlegame | −0.003 [−0.034, +0.029] | **+0.073** [+0.043, +0.104] |
| Endgame | +0.040 [−0.029, +0.106] | +0.047 [−0.028, +0.127] |

- Lookahead helps stronger players in middlegames, may help everyone in endgames (only ~200–300 endgame positions per group, so the intervals are wide), and doesn't help in openings
- The weights aren't split by phase here, so a phase-specific evaluator could do better than this

> [!warning]
> - These are on a validation subsample with weights per band only; the evaluator has not been evaluated on the test split
> - With MLE point estimates there's no uncertainty on the weights above; differences of ~0.1 between bands shouldn't be read into
