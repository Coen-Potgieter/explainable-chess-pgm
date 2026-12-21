# Ideas and Rabbit Holes

A working backlog of things worth trying, with why, what it would cost, and an honest guess at the payoff. These are not agreed milestones: pick one, design it, then move it into `docs/design.md`. Evidence cited is from `docs/report.md` and `docs/research-log.md`; "validation" means nothing here has touched the test split.

Cost: **S** = an afternoon, no new data; **M** = a day or two, maybe a feature rebuild (about 16 min) or new Stockfish runs; **L** = a new milestone.

## Features

| Idea | Why | Cost | Expected payoff |
| --- | --- | --- | --- |
| Redefine or drop `king_exposure` | Positive weight in openings and endgames; top driver of 1.5% of rating contrasts, rendered as "more drawn to letting enemy pieces bear on the king", which misleads. Worth only 0.002 nats (log, 2026-12-19) | S–M | Explanation quality. Prediction unchanged |
| Propagate the `underpromotes` fix | Fixes underpromotion in 43 of 117 promotion positions; NLL 2.1896 → 2.1861 (log, M8 follow-up). The demo bot still underpromotes | M (feature rebuild, refit) | Small but a known bug |
| `king_activity` as distance to the action | Centralisation stands in poorly for activity: a centred king far from the only pawns isn't active. Currently worth 0.001 nats | S–M | Endgame explanations; little NLL (endgames are 8% of positions) |
| Outposts | Knight moves to a square no enemy pawn can attack, supported by its own pawn. A move-level change, so it doesn't cancel in the softmax | S–M | Probably 0.001–0.005 nats; mainly explanatory |
| Colour complex | Pawn move onto the colour of our only remaining bishop | S–M | Same |
| Knight vs bishop endings | As a trade feature: a capture that leaves us a knight against a bishop | M | Rare; mostly explanatory |
| SEE-aware promotion, less ad-hoc king safety | Listed in the report's v2 feature set | M | Unknown |
| Fortress | Needs search or endgame knowledge, not cheap features | L | Out of reach with this design |

- Rule for any new feature: it must **differ across the legal moves** of a position, or it cancels out. "I have a bad bishop" is constant; "this pawn move puts a pawn on my bishop's colour" is not.
- Bundle feature changes into one v2 feature set rather than rebuilding the data for each.

## Model structure

| Idea | Why | Cost | Expected payoff |
| --- | --- | --- | --- |
| Weights that depend on material balance | The board only changes the weights through phase. "Trade when ahead" exists as `simplify_when_ahead`, but it's weak (0.002 nats). Add behind / level / ahead weight sets per band × phase | M | Probably small given how weakly the existing interaction is used; a clean test of the user's intuition |
| Random-coefficients (mixed) logit | Both the posterior predictive (§4.4) and the mixtures (§4.6, no plateau by K = 8) point to continuous variation in how players weight features | L | Likely the largest predictive gain left; explanations must then account for the mixture |
| Explanations for mixtures | The mixture predicts better but its preferences aren't a sum of feature terms, so the demo uses the single logit | M | Makes the best model explainable |
| Push K beyond 8, uncap iterations | Most M7 fits stopped at the 300-iteration cap | S–M | A little NLL; a check rather than an idea |

## Calculation and bots

| Idea | Why | Cost | Expected payoff |
| --- | --- | --- | --- |
| Demo bot with calculation | The demo bot is still 1-ply (about 900 Elo nominal); the depth-10 bot rates about 1560. Needs WebAssembly Stockfish whose scores match Stockfish 19's, plus GPL attribution. **User's decision** | M | A bot that stops one-move blunders; the coach could show refutation lines |
| Lower the sampling temperature | Cheap way to cut the bot's blunders | S | Fewer blunders but less human-like; a stopgap |
| Transparent calculation module | Replace Stockfish with our own evaluator (M9) plus a selective search; how much of the strength curve survives? | L | Removes the black box from M10 |
| Selective, human-like search | Depth that depends on the position (deeper in forcing lines), as in van Opheusden et al. | L | Research-grade |
| Test-split evaluation of M9 and M10 | Only validation so far. Run once, when choices are frozen | S | Required before claiming the results |

## Rating scale

| Idea | Why | Cost | Expected payoff |
| --- | --- | --- | --- |
| Human or Lichess-bot anchors | The "2200" bot rates about 1560 on Stockfish's nominal scale; we can't separate scale offset from clustered human errors | M–L | Ties bot Elo to Lichess ratings |

## Engine as a lens

| Idea | Why | Cost | Expected payoff |
| --- | --- | --- | --- |
| Fit our features to Stockfish's best move | Not a route to a good bot (the engine doesn't think in these features). The interesting question: do stronger bands' weights move towards these "engine weights"? About 10.5k scored training positions already exist | S–M | A neat result if the trend appears |
| "Alien move" indicator | Positions where the engine-weight model can't explain the engine's choice; a measure of how un-human a move is | S once the above exists | Exploratory |
| What wins vs what players value | Fit position features to game *results* by rating and contrast with the preferences revealed by choices (report §8) | M | Good story if it works |

## Data

| Idea | Why | Cost | Expected payoff |
| --- | --- | --- | --- |
| Consecutive moves per game | Style persistence was tested with about 5 non-consecutive moves per player-game; an HMM over plans needs consecutive moves | L (recollect, rebuild) | Lets the original latent-plans goal be tested |
| Split by player, wider time window | Six days, mostly 10+0; players appear in several splits | L | Robustness |
| Maia-2 on our test split | A like-for-like ceiling instead of quoting ~50% from different data | M | Context |
| Small human study of explanations | Faithfulness and stability are checked; plausibility to players isn't | M–L | The missing piece for RQ4 |

## Inference checks

| Idea | Why | Cost | Expected payoff |
| --- | --- | --- | --- |
| Re-run SVI vs NUTS on the actual v2 setup | The check used one phase, the v1 prior and 3,000 SVI steps; the full fit was three phases, v2 and 800 steps. The 0.82× correction may not transfer exactly | M (about an hour of NUTS) | Confirms or corrects the interval widths in the weights figure |
| Note the implied L2 prior scale | The code penalises the mean NLL, so l2 = 1e-4 means a prior s.d. of about 0.2 per standardised weight, not "negligible" | S | Accuracy of the write-up |

## Open discussions

Parked until the user has worked through the theory notes. Nothing here is decided.

### Latent styles (M7 mixture): what they are, and whether to iterate

- **Settled:** the mixture earns its place on held-out data (test gain 0.10–0.12 nats; styles-only K = 4 has fewer parameters than the per-band model).
- **Open: is "style" the right name?** The classes don't persist within a game (H5 failed), NLL keeps falling to K = 8 with no plateau, and part of the gain is sharp vs diffuse decisions rather than different principles. So the latent looks like a per-decision *mode* plus a correction for a too-narrow softmax, not a player trait. Candidate rename: "decision modes".
- **Open: how to give a latent a meaning** beyond its label: build the property into the structure and test it, check against observed variables not used in fitting, and make predictions that could fail.
- **Open: what other latents, if any:** random-coefficients logit (likely replaces the mixture), observed covariates such as clock before more latents, a per-player true-skill latent, latent plans (needs consecutive moves).
- **Cheap check, not yet run:** a temperature-only mixture (shared weights, K temperatures) on the full data, to split the gain into "different principles" vs "different sharpness".
- The user has more thoughts on this to raise later.
