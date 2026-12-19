---
tags:
  - ai-generated
source: "Project code and docs (src/ecp/features.py; docs/report.md §2, §4.3, §6). General points on standardisation and collinearity written from knowledge"
---

> [!summary] Short Version
> - Every legal move is described by 34 numbers: 10 **tactical** features (material, checks, mates) and 24 **principles** (development, centre, king safety, pawn structure, ...)
> - Most features measure a **change caused by the move**, because features that are equal for all legal moves cancel in the softmax
> - Material is judged with **static exchange evaluation (SEE)**: play out the captures on one square, cheapest attacker first, either side may stop
> - "Threats" use a **null move**: pretend we pass, and see what we could capture next turn
> - Features are standardised, so weights read as "per standard deviation" and are comparable across features

```table-of-contents
```

See [[ECP-Notation]]. The features feed the model in [[ECP-ConditionalLogit]].

# Overview

## What Is It?

- The features are the model's vocabulary: the only things it can "see" about a move
- They're designed to be things a coach would say: "that hangs your knight", "develop your pieces", "don't bring the queen out early"
- All computed with python-chess, with no search beyond capture sequences on one square and 1-ply mate checks
    - That limit is deliberate (cheap, explainable), and it's also exactly why the bots blunder (see [[ECP-Calculation]])

## Why Do We Care?

- Every explanation and every weight-vs-rating finding is stated in terms of these features
- A weight is only as meaningful as its feature: buggy or collinear features give misleading weights (see [Caveats](#caveats))

# The Features

## Tactical (10)

| Feature | Meaning |
|:--|:--|
| `see_gain` | Material won by the move after the exchange sequence on its square (SEE) |
| `is_capture` | The move captures something |
| `hangs_value` | Largest material we'd lose to a capture after the move |
| `threat_value` | Largest capture we could make next turn if the opponent passed (null move) |
| `escapes` | Material rescued: the moved piece was attacked before the move |
| `is_check`, `is_mate` | Gives check / checkmate |
| `allows_mate` | Opponent has a mate in 1 after the move |
| `is_recapture` | Captures on the square where the opponent just captured |
| `promotes` | Promotes to a queen |

## Principles (24)

- **Development and king safety**: `develops` (knight or bishop off its home square), `castles`, `forfeits_castling`, `king_shield` (pawns in front of the king), `king_exposure` (enemy attacks on our king zone), `king_pressure` (our attacks on theirs), `early_queen`
    - `early_queen`: 1 if the move is **any queen move** within the first 10 moves (`fullmove_number <= 10`), else 0
        - Encodes the opening maxim "don't bring the queen out early": it can be chased around by minor pieces, losing tempi
        - Purely a move-type and move-number flag: it ignores where the queen goes, what it sees, and the rest of the board
        - So it fires on a strong queen move just as much as a bad one; the context ("is this queen move actually good?") has to come from the other features, eg. `see_gain`, `threat_value`, `hangs_value`
        - A pawn move that opens lines for the queen doesn't trigger it, since the moved piece is a pawn; the queen's extra scope shows up in `mobility` instead, which counts queen moves too
        - Effectively an extra `piece_queen` intercept that only applies in the opening (not in source)
        - Zero by construction after move 10, so its middlegame and endgame weights are unidentified (`docs/research-log.md`)
- **Centre and activity**: `center_control` (attacks on d4, e4, d5, e5), `center_pawn`, `mobility` (our legal moves next turn), `opp_mobility`, `rook_open_file`, `king_activity`
- **Pawn structure**: `passed_push`, `creates_isolated`, `creates_doubled`
- **Strategy**: `simplify_when_ahead` (trading pieces when ahead in material)
- **Move shape**: `retreat`, `advance`, and which piece moved (`piece_knight`, ..., `piece_king`)
    - The piece indicators act like per-piece intercepts: "players like moving knights" regardless of anything else

# Key Mechanics

## Why Features Are Changes

- Recall from [[ECP-ConditionalLogit]] that adding a constant to every move's score changes nothing
- So "I'm up a pawn" is useless as a feature: it's the same for all legal moves
- "This move wins a pawn" differs between moves, so it can be weighted
- Some features combine both: `simplify_when_ahead` = (how far ahead we are) × (material traded by this move), so "being ahead" matters only through which moves trade

## Static Exchange Evaluation (SEE)

- Question: if I capture on this square, and we keep trading there, who comes out ahead?
- Rules:
    1. Both sides recapture on the same square with their **least valuable** attacker
    2. Either side may stop whenever continuing would lose material
    3. Values: pawn 1, knight 3, bishop 3, rook 5, queen 9
- Only legal captures are used, so pins are respected
- Doesn't see anything off the square: no forks, no discovered attacks, no "capture and then mate"
- **Example** (from report §4.5): Black plays Bxc2+, taking a pawn defended by the king
    - Bishop takes pawn: $+1$
    - Kxc2 takes the bishop: $-3$
    - Black has nothing else attacking c2, so the sequence ends: `see_gain` $= 1 - 3 = -2$
    - The model says a 2000 avoids this more than a 1200 because the 2000's weight on `see_gain` is larger

## Null Moves for Threats

- A **null move** is a pass: flip the side to move without moving anything
- `threat_value`: after our move, pretend the opponent passes, then find the best capture we'd have; ie. "what does this move threaten?"
- `mobility`: our legal-move count in that same pretend position
- An approximation: a real opponent doesn't pass, and the null move is illegal in check

## Game Phase

- Observed, not learned:
    - **Endgame** if non-pawn material on the board (both sides) is at most 13 pawns' worth, eg. a rook and minor piece each
    - Otherwise **opening** up to move 10, **middlegame** after
- Each phase gets its own weights, since "develop your knights" means something in the opening and little in an endgame

## Standardisation

- Each feature is shifted and scaled by its mean and s.d. over all legal-move rows in training: $x_f \to (x_f - \bar{x}_f)/\text{sd}_f$
- Why:
    1. **Comparable weights**: "+0.8 per s.d. of check" vs "−3.3 per s.d. of hanging material" can be compared; raw units (pawns vs 0/1 vs moves/10) can't
    2. **Priors make sense**: a $\mathcal{N}(0, \sigma^2)$ prior or an L2 penalty treats all weights alike, which is only fair if features share a scale (see [[ECP-BayesianBasics]])
    3. **Better optimisation**: similar scales make the loss surface rounder, so L-BFGS and SVI converge faster (not in source)
- Undo it to read a weight in raw units: raw weight = standardised weight / $\text{sd}_f$

# Caveats

- Features are **heuristics**: "en prise" is approximate, threats and mobility use a null move (report §6)
- **Collinearity**: `promotes` overlaps with `see_gain`, and `castles` with `piece_king`
    - A weight is a partial effect *given the others*, not "importance"
    - **Example:** `promotes` came out slightly negative because SEE already counts the promotion's value; as it only marks queen promotions, the model preferred *under*promotion in 43 of 117 validation positions (humans: 1). An `underpromotes` indicator fixes it, but isn't in the reported models
- Some weights are counter-intuitive, eg. `king_exposure` is positive in openings and endgames, probably standing in for active central play
