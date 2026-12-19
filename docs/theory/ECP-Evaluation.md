---
tags:
  - ai-generated
source: "Project code and docs (src/ecp/metrics.py; scripts/run_m10.py boot_gain; docs/report.md §3, §4.1, §4.4; docs/design.md). General points on metrics and bootstrapping written from knowledge"
---

> [!summary] Short Version
> - **NLL** (negative log-likelihood, in nats): how surprised the model is by the moves humans actually played; lower is better, and it rewards ranking *all* plausible moves sensibly
> - **Top-k**: is the played move among the model's $k$ most likely moves? Easy to read, but ignores everything below the top
> - **Calibration (ECE)**: when the model says 30%, does that move get played 30% of the time?
> - **Game-cluster bootstrap**: confidence intervals that resample whole games, because positions from the same game aren't independent
> - Discipline: split by game, make every choice on validation, touch test once, and write hypotheses down before fitting

```table-of-contents
```

See [[ECP-Notation]].

# Overview

## What Is It?

- The report's tables all use the same few measures; this note is how to read them
- The question every number answers: "how well does the model's distribution over legal moves match what humans did?"
- Note we're not judging move *quality* (that's Stockfish's job), but whether the model predicts *human* choices

## Why Do We Care?

- Differences between models are often small (0.01–0.2 nats), so we need to know what a nat means and whether a gap is noise
- The protocol rules are what make the results credible to a reader

# Metrics

## NLL in Nats

$$\text{NLL} = -\frac{1}{N} \sum_n \log P(a^*_n \mid s_n)$$

- Natural log, so the unit is **nats** (base 2 would be bits)
- It's the training objective too (see [[ECP-ConditionalLogit]]), so it's what the model directly optimises
- Reading it:
    - **Perplexity** $e^{\text{NLL}}$: "as uncertain as a uniform choice among this many moves"; NLL 2.19 → $e^{2.19} \approx 8.9$ moves, vs 31 legal moves on average
    - **Differences**: a gain of $\Delta$ nats means the played move gets $e^{\Delta}$ times more probability on (geometric) average; 0.1 nats → 10.5% more, 0.02 → 2%
    - **Baseline**: uniform over legal moves gives the average of $\log |A(s)|$, which is 3.31 on test
- Why prefer NLL over accuracy: it gives credit for putting the played move second at 30% rather than tenth at 1%, and punishes confident mistakes hard ($-\log 0.001 = 6.9$)

## Top-k

- Top-1: fraction of positions where the model's most likely move is the one played; top-3 similarly
- Intuitive, but blind to the rest of the distribution: two models can have the same top-1 and very different NLL
- **Example:** on the engine subsample the engine-softmax baseline wins top-1 (37.0% vs 33.6%) but loses NLL (2.43 vs 2.28): it's good at the single best guess, worse at ranking the plausible alternatives

## Calibration and ECE

- A model is **calibrated** if, among all moves it gives about probability $p$, a fraction $p$ are actually played
- **ECE** (expected calibration error), as computed here:
    1. Take every legal move in every position, with its predicted probability and whether it was played
    2. Sort into 15 bins by predicted probability
    3. In each bin, compare the mean predicted probability with the fraction played
    4. ECE = average gap, weighted by bin size
- The hierarchical model's test ECE is 0.004, ie. very well calibrated *on average*
- Calibration on average is not calibration by move quality: the M9 bots were calibrated overall but put far too much probability on blunders (see [[ECP-Lookahead]])

| Bin | Mean predicted | Fraction played | Moves | Gap × weight |
|:--|:--|:--|:--|:--|
| 0.0–0.1 | 0.02 | 0.021 | 9,000 | 0.0009 |
| 0.3–0.4 | 0.35 | 0.33 | 600 | 0.0012 |
| 0.8–0.9 | 0.85 | 0.80 | 400 | 0.0020 |

- Toy example above with 10,000 moves: ECE $= (9000 \cdot 0.001 + 600 \cdot 0.02 + 400 \cdot 0.05)/10000 = 0.0041$
- Note the gap at high probabilities matters more per move, but there are few such moves

# Uncertainty: The Game-Cluster Bootstrap

## Why Not Ordinary Standard Errors?

- We sample up to 10 positions per game; positions from one game share players, opening and style, so they're correlated
- Treating 27k positions as independent would make intervals too narrow (we'd be overcounting evidence)
- The **bootstrap** estimates uncertainty by asking "how much would the result change if we'd drawn a different sample?"; the **cluster** version resamples the independent units, which are games

## The Procedure

1. For each position, compute the **paired** difference between two models, $d_n = \text{NLL}_A(n) - \text{NLL}_B(n)$
    - Paired because both models see the same position; this removes the position-difficulty noise that's shared by both
2. Group the $d_n$ by game
3. Draw $G$ games with replacement from the $G$ games
4. Recompute the mean of $d_n$ over the positions in the drawn games
5. Repeat 1,000 times; the 5th and 95th percentiles give the **90% interval**

- A gain is "supported" in the report when its 90% interval excludes 0
- The same idea gives the Elo intervals, resampling games of chess (see [[ECP-EloRatings]])

# Protocol

## Splits

- 80/10/10 train/validation/test, **split by game**: positions from one game never straddle splits, else the model could memorise a game's style
- Players aren't split, which is a known leak (report §6)
- **Validation** is for every choice: features, L2, $K$, model variant
- **Test** is touched once per frozen model, so test numbers aren't the result of tuning; if we picked the model by test score, the test score would be optimistic

## Pre-Registration

- Hypotheses (H1–H13) were written in `design.md` *before* fitting the relevant models, and reported whether or not they held
- Why: with many models, splits and subgroups, *something* will look significant by chance ("garden of forking paths"); writing the prediction first separates confirmation from exploration
- Checks added after seeing a result (eg. the M9 `mixscale` control) are labelled as such

# Videos

- [StatQuest: Confidence Intervals, Clearly Explained](https://www.youtube.com/watch?v=TqOeMYtOc1w): builds confidence intervals with the bootstrap, the core of the procedure above
