# Review of "An Interpretable, Rating-Conditioned Model of Human Chess Moves with Shallow Lookahead"

Reviewed: `docs/paper/main.tex` (line numbers refer to that file), checked against `docs/report/`,
`results/`, `docs/research-log.md`, `docs/design.md` and, where no results file existed, the fitted
weights in `data/v3/fits/` and the fitting scripts.

## Overall assessment

The paper is honest, carefully run and unusually transparent. Comparisons are paired, the test
split was handled with care and its preview is disclosed, and almost every headline number matches
the results files. I would not expect acceptance at TMLR as it stands. I would expect a major
revision, for four main reasons:

1. **The depth-share result.** The paper's most interesting scientific claim is that stronger
   players are fitted with more deep search. That claim is confounded. Any component that predicts
   better moves gets more weight at higher ratings, and the Stockfish mixtures in the repository
   show exactly this. The paper also describes the depth shares in two incompatible ways, and it
   says they are tied together by a random-walk prior that the code does not have.
2. **The explanations are never evaluated.** They are exact by construction, but nothing in the
   paper measures whether they are stable, faithful or useful, even though the paper's main
   justification is that the model is "useful for its explanations".
3. **The development-sample setup is not described.** Much of Section 6 uses a second setup:
   different data, per-band maximum-likelihood weights refitted together with the search, and a
   different baseline. A reader cannot tell this, and Table 2 labels this setup "final model".
4. **A few numbers cannot be traced to any results file.** One interval looks like a copy of
   another interval.

All of these can be fixed without new large runs, apart from the explanation evaluation and the
control for the depth trend. Both of those are cheap compared with the work already done.

---

## 1. Numbers

**N1. Major. Section 6.2, line 238: the depth-4 selection-cost interval is untraceable and looks copied.**
The paper says the selection costs "0.018 \ci{0.012}{0.024} at depth 4". No results file contains
a paired comparison between selective depth 4 and full-width depth 4. The interval is identical to
the interval for the full-width *step* from depth 3 to depth 4: `results/v3/search_fullwidth.md`
gives "depth 4, full width … step_gain 0.0177, step_lo 0.0119, step_hi 0.0242". The point estimate
itself is right (0.1666 − 0.1485 = 0.018, from `search_fullwidth.md` and `search_ladder4.md`). Two
different paired differences on the same positions are very unlikely to have the same interval to
three decimals. The research log (2026-12-27, "depth 4 with the selection") and the report
(04-results, depth-ladder section) repeat the same interval.
*Fix:* Compute the paired bootstrap of `d4_rd6c_fv12` against `d4ab` and write it to a results file
(for example `search_ladder4.md`). Then update the paper, the report and the log.

**N2. Minor. Section 6.3, line 266: two opening weights come from a superseded fit and are in no results file.**
"In the opening, stronger players also stick more closely to the moves most often played at their
own rating (1.72 → 2.64)." The official v3f fit (`data/v3/fits/r2f_v3f_six.npz`) gives a posterior
mean of 1.71 → 2.62 for `m_pop_band` in the opening cell, and a median of 1.71 → 2.61. The median is
what Figure 3 plots, so the text and the figure disagree. The values 1.72 → 2.64 are those of the
intermediate v3r fit (`r2_v3r_six.npz`: 1.72 … 2.64; research log, 2026-12-24). In the same way,
`m_pop_gap` "−0.04 to −0.26" is −0.04 to −0.27 in the official fit (mean and median at 2000). The
other opening weights quoted (material 3.7 → 5.3, swing 2.8 → 4.3, centre 0.14 → 0.33, threats
0.30 → 0.21, king pressure −0.07 → −0.34) match the official fit. None of these weights appear in
any file under `results/`. The report (04-results, "How the v3f weights change with rating") has
the same 1.72 → 2.64.
*Fix:* Use 1.71 → 2.62 (or the medians, to match the figure) and −0.27. Write a small table of
selected weights to `results/v3/` so that the numbers can be traced.

**N3. Minor. Several numbers cannot be traced to a results file.**
- Line 187 and Table 1: the uniform baseline of 3.271 nats appears only in the research log (2026-12-27, "Also"). Its top-1 of 5.4% appears nowhere. It is also not stated whether these are weighted by `w`.
- Line 223: the lookahead gain interval \ci{0.098}{0.106}. `final_full_test.md` gives intervals only against the per-band ML model. This interval appears only in the report.
- Table 2, Stockfish row: top-1 43.6 and top-3 71.3. These are not in `search_controls.md`, `search_A.md` or any top-k file.
- Line 223: "largest in middlegames" is said of both networks. For Maia-1 it holds (`final_full_test.md`: gaps 0.43, 0.48 and 0.43). `maia/maia2_test.md` has no phase breakdown for Maia-2.
- Section 7, line 301: the Two Knights numbers. No file holds them. I reproduced them with `src/ecp/web_v3.contrast` and the demo bundle: 35.5% and 21.6% at 1200, 19.9% and 48.7% at 2000, a principle factor of 3.81 and a lookahead factor of 1.06. They are consistent, but they should be generated by a script into `results/`.

*Fix:* Add each of these to a results file, or drop it.

**N4. Minor. Section 6.5, line 281: the depth-2 material-only comparison uses the old habit-ranked candidates.**
"gains … 0.027 less at depth 2". In `search_controls.md` this is "B_d2cand mixture vs A_d2 mixture
0.0271 [0.0168, 0.0386]", and B_d2cand is the first, habit-ranked selection. That selection is not
the one used in the final model. Against the final selection (gain 0.125, `search_ladder4.md`) the
gap to A at depth 2 (0.0816) is 0.043, and against full width (0.134) it is 0.053.
*Fix:* Say which selection was used, or quote the comparison against the final selection or full
width, with its interval.

**N5. Nit. Line 282: "Stockfish at depth 1 already gives 80% of its depth-10 gain."**
In the mixture form, which the same bullet uses for 0.146 against 0.218, the share is
0.180/0.218 = 83% (`search_controls.md`). The figure of 80% (81%) comes from the additive form
(report 04-results, "Material alone is not enough").
*Fix:* Write "over 80%", or name the form.

**N6. Nit. Line 293: "200–300 in every band".**
At 2000 the gain is +301 (`results/v3/elo.md`, H42).
*Fix:* "about 200–300".

**N7. Nit. Figure 4 caption (line 289): "90% intervals about ±60".**
The principles-only most-likely-move bots have wider intervals. `elo.md` gives 1355 [1261, 1431]
at 1000, that is −94/+76.
*Fix:* "about ±60 for the final bots, up to ±90 for the principles-only bots".

**N8. Nit. Line 233: phase numbers and their order.**
The phase NLLs are "unweighted within phase" (`final_full_test.md`), unlike every other number in
the paper, and this is not said. Also, the middlegame gain (2.145 → 2.020, 0.125) is slightly
larger than the endgame gain (1.762 → 1.643, 0.119), but endgames are listed first as "largest".
*Fix:* Note that these are unweighted within phase, and list middlegames first or give the two
gains.

**N9. Nit. Line 317: the NUTS comparison.**
The ratio of 0.82 comes from a reduced *first-stage* problem (v2 model, middlegame only, 1,000
positions per band; report 03-methodology "Inference", 05-conclusion), not from the six-cell model.
The worst decile (0.46) is left out.
*Fix:* "On a reduced problem from an earlier version of the model, … 0.82 times at the median and
0.46 in the worst decile."

---

## 2. Consistency

**C1. Major. Line 235 contradicts line 177 and the code: there is no random-walk prior on the depth shares.**
Line 235 says: "The depth shares are free to vary per band. The only constraint is the random-walk
prior, which ties neighbouring bands together." Line 177 says the 35 numbers are "fitted by maximum
likelihood". The code agrees with line 177. In `scripts/fit_latent.py` (used by
`fit_final_full.py`), the objective is the NLL plus L2 on `w` and `d` only, and `logit_rho`,
`log_tau` and `beta` are free per band apart from box bounds. `scripts/fit_b.py`, used for the
development fits, is the same. A random walk on logit ρ was planned (`docs/design.md` line 312),
but it was not implemented. The report (04-results, "The depth mix tracks rating") makes the same
claim.
*Fix:* Say that the shares, temperatures and scales are fitted independently per band by maximum
likelihood. This also strengthens the finding, because the ordering emerges with nothing linking
the bands. Correct the report too.

**C2. Major. The paper describes the depth shares in two incompatible ways.**
The abstract (line 43) says "A mixture over search depths, fitted per band, decides how often a
player looks ahead and how far". Line 173 says "ρ_{b,k} is the probability that a player of band b
looks k plies ahead on a given move". Line 235, by contrast, says they are "best read as the weight
the model gives to deeper search, rather than as how often players actually calculate", and the
limitation at line 315 says the same.
*Fix:* Use the cautious reading everywhere. In the model section, describe ρ as the mixture weight
of the depth-k component and keep the behavioural reading as a hypothesis. Change the abstract to,
for example, "a mixture over search depths, with weights fitted per band".

**C3. Major. The development-sample setup differs from the final model, but the paper never says so, and Table 2 is labelled "final model".**
Development fits refit the per-band principle weights by maximum likelihood (L2 1e-4) together with
the search (report 03-methodology, "The Model's Own Search (v3)"; `fit_b.py`). They use the first
dataset, split by game. Their baseline is a per-band ML model (2.147). The final model instead
keeps the hierarchical weights fixed. Several consequences follow.
- The Table 2 column "Selection (final model)" (line 247) is not the final model.
- The Table 2 gains (0.146 for depths 0–3) compare with the test gain against the per-band ML model (0.135 in `final_full_test.md`), not with the 0.101 reported in Table 1. A reader will compare 0.146 with 0.101.
- Line 235 explains the 0.54 depth-3 share on the development sample with "weights fitted without lookahead leave less work for the search". That only makes sense once the reader knows that development weights are refitted.
- The blunder results (line 296) use the "development fit", which is never defined.

*Fix:* In Section 3, or in a short table, list the two setups: data, split unit, positions,
principle weights (fixed hierarchical or refitted per band), baseline NLL and what each is used
for. Rename the Table 2 column to "Selection (as in the final model)". State the base model in the
Table 2 caption.

**C4. Minor. The extra mixture component has three names and no definition.**
Line 189 calls it a "careless" mixture component. Table 1 (line 215) and line 296 call it a
"temperature-mixture component". Line 280 uses "flattened copies of themselves", which is a
related but different control. The component is never defined. In the fixed-weights fit it is
actually a *sharper* copy (κ = 3.163, rising share 0.171 → 0.228; `final_full_test.md`), so
"careless" misleads.
*Fix:* Define it once, near line 189 or in Table 1: "a second component in which the utilities are
multiplied by a fitted κ". Then use one name throughout.

**C5. Minor. Line 235 says the ordering "holds across every setup we fitted", but line 238 notes an outlier.**
Line 238 says the 1600 band is "an outlier in both ladders". In `search_ladder3.md`, π₃ is 0.561 at
1600, above 0.302 at 1800 and 0.402 at 2000. In `search_fullwidth.md`, the depth ≥ 3 share is 0.832
at 1600, above 0.511 and 0.581. The ordering is monotone only in the final fit.
*Fix:* "The share of deeper search is higher at 2200 than at 1000 in every setup, and rises
steadily in the final model. The development ladders have an outlier at 1600."

**C6. Minor. Figure labels do not match the text.**
The Elo figure legend uses "v3f alone", a name the paper never introduces. The depth-mix figure
legend says "1/2/3 moves ahead", while the text uses plies ("three plies ahead", line 43). The
weights figure uses panel names that differ from the feature names in Table 3 (for example
"nothing left to capture (swing)").
*Fix:* Regenerate the paper's figures with "principles alone" and "plies ahead". Map the panel
titles to the feature names in the caption.

**C7. Minor. Tools that are used are not cited, and unused entries sit in the bibliography.**
Stockfish (used for blunders and as a reference), Lc0 (which runs Maia-1) and python-chess are used
but not cited. Alpha-beta (line 238) is used without citing `knuth1975`, which is already in
`references.bib`. The `stockfish`, `lc0` and `jacovi2020` entries exist but are never cited.
*Fix:* Cite them where they are first used.

**C8. Nit. The label `sec:fullwidth` sits on a `\paragraph`.**
Per `main.aux`, it resolves to "Section 6.2", the whole "Lookahead by rating" subsection, so the
references at line 180 send the reader to the wrong place.
*Fix:* Make "Deeper search, at full width" a subsection, or point to Table 2.

**C9. Nit. Notation.**
- $w$ is the position weight (lines 77 and 187), while $\w$ and $w_{b,c,f}$ are the model weights.
- $V$ drops its band and cell subscripts after line 149.
- "35 numbers" (line 177) assumes three free shares per band. Say so: 7 × (3 shares + β + T).

*Fix:* Rename the position weight (for example $\omega$), write $V_{b,c}$, and spell out the count.

---

## 3. Claims

**CL1. Major. The rising depth shares do not show that stronger players search deeper (abstract, line 56, line 235, conclusion line 325).**
The contribution at line 56 says the trend is "consistent with studies finding that stronger chess
players search more and deeper". There is a simpler explanation. Stronger players play objectively
better moves, so any component that points towards better moves will get more weight at higher
ratings, whatever its depth. The repository shows this happening without any depth. In
`search_controls.md`, the weight on the Stockfish component of the Stockfish mixtures rises with
rating in the same way (SF_d2: 0.54 → 0.83; SF_d4: 0.53 → 0.87, from 1000 to 2200). The depth
shares are also traded off against β and T. In the final fit, β falls from 2.66 to 1.90 while the
depth-3 share rises (`final_full_test.md`). The 1600 outlier in the ladder comes with an unusual
T = 1.178 and β = 1.141 (`search_ladder3.md`). The limitation at line 315 mentions this confound,
but the abstract and the contributions state the trend without it.
*Fix:* Soften the wording to "the model gives more weight to deeper search at higher ratings". Add
a cheap control:
- (a) Report the share of depth 3 *among the lookahead components*. Final fit: 0.123/0.253 = 0.49 at 1000 against 0.341/0.495 = 0.69 at 2200. This is less exposed to the "better moves" explanation.
- (b) Refit with β and T shared across bands and check whether the ordering survives.
- (c) Contrast this with the Stockfish depth-1 against depth-10 shares by band.

**CL2. Major. "Moves are about equally predictable at every rating" (line 56, line 266) holds only for the principles-only model.**
The principles-only NLL varies by less than 0.06 across bands. But in `final_full_test.md` the
final model's NLL falls from 2.026 to 1.874, Maia-1's from 1.5875 to 1.4162, and Maia-2's from
1.676 to 1.449 (`maia2_test.md`). Models that capture calculation find strong players' moves
clearly more predictable. As written, this is a property of the feature set, not of the players,
and it is listed as a finding about players.
*Fix:* Restrict the statement: "Under the principles alone, moves are about equally predictable at
every rating; with lookahead, and for Maia, stronger players are more predictable." Alternatively,
drop it from the contributions.

**CL3. Major. The explanations, the main justification for the model, are never evaluated.**
Line 314 says the model "is useful for its explanations rather than for prediction". The
conclusion says "every prediction can be split into reasons". The paper gives one hand-picked
example (Section 7) and no measurement. The report has first-stage checks: stability across draws
and refits, deletion and credibility (report 03-methodology, "Explanations"). None of these appear
in the paper or are run on the final model. Further points:
- The "exact split" (line 183) is exact by definition, because R is the remainder. The decomposition per depth that the paper then mentions is not additive.
- The largest term in the worked example is the piece-type "habit" base rate. The report itself says such terms "explain nothing" (04-results, "Habits are not reasons").
- Line 319 concedes that counter-intuitive weights appear in explanations.

*Fix:* At minimum, report stability across posterior draws and refits and a deletion test for the
final model's contrasts, on a defined set of positions (for example validation positions where
1200 and 2000 disagree). Describe exactness as an additive attribution of the principle part.
Choose the example by a stated rule, not by hand. A small expert-agreement check would strengthen
the paper a lot, but it is optional.

**CL4. Minor. Test split: decisions made after the preview (line 189).**
The disclosure is good. However, the paper leaves out two things that are in the report
(03-methodology, "How often the test split was seen"). First, the rule for choosing between fixed
and refitted weights was also set after the preview. Second, the report advises that "a reader who
wants a test number untouched by any later choice should quote the preview's candidate (1.9356)".
A reviewer will look for both. The paper also does not mention the validation gate (beat the
hierarchical model by more than 0.05) or the selection rule (switch only if the refit wins by more
than 0.01, with its interval above zero), both decided on 7,000 validation positions
(`final_full_check.md`: +0.0025 [−0.0061, +0.0111]).
*Fix:* Add one or two sentences covering the rule, the gate, the fact that both post-preview
changes left the test NLL the same or worse (dropping the component costs 0.014, and the larger fit
moves it by 0.001), and the untouched preview number.

**CL5. Minor. "Pre-registered" (lines 180 and 189), and selection bias in the selection cost.**
The hypotheses are in a design document in the repository, not in a registry. Also, the selection
was chosen from about twelve candidates on the same 7,000 validation positions on which its cost
(0.009) is then reported (report Table "Candidate selections"), so the cost is optimistic.
*Fix:* Write "specified in advance in the project's design document (with version history)". Note
that the selection cost is measured on the data used to choose the selection.

**CL6. Minor. Over-reading individual weights (lines 266 and 268).**
"So players follow their peers rather than masters" rests on a small negative coefficient (−0.04
at 1000) on `m_pop_gap`. That coefficient is conditional on `m_pop_band`, and the two features are
built from overlapping counts. "That is, they avoid premature attacks" reads a motive into the
`s_king_pressure` weight.
*Fix:* Describe what the coefficient means ("among moves equally popular at one's own rating, a
move favoured more by 2200+ players is slightly less likely to be played") and leave the
behavioural reading as a possibility.

**CL7. Minor. "The weight on material rises steadily with rating in every cell" (line 266) is not true in two cells.**
In the official fit, the queen-endgame material weight is 1.43, 1.53, 1.83, 1.61, 1.66, 1.73, 1.87,
and the rook-endgame weight dips at 2000 (4.19, 3.99, 4.16). Figure 3 shows the rook dip. Swing
also falls at the top in all three endgame cells.
*Fix:* "rises with rating in every cell, and steadily in the opening and middlegames".

**CL8. Minor. The blunder claims are about a different model and carry no uncertainty (abstract, line 296).**
The abstract says "bots sampling from it blunder at nearly the same rate at every rating". The
numbers (14.7% → 12.4%, `blunders_final.md`) come from the development fit on the first dataset,
not from the final model. "Halving the excess over humans" with full-width depths 1–5 is measured
from the principles-only bot (16.8% → 11.9%, report table of blunder rates by depth), not from the
depth-3 fit mentioned just before. The motif shares (11%, 44%) rest on about 120 blunders, so each
is uncertain by about ±7 points (report, blunder-types caption).
*Fix:* Say "a development version of the model" in the abstract or in Section 6.7. Name the
baseline for "halving". Add the ±7-point caveat.

**CL9. Minor. "The gap … is what the interpretable form costs in accuracy" (line 223), and similar at line 314.**
The gap measures what *this* model costs. Other interpretable models could close part of it.
*Fix:* "what this interpretable model costs".

**CL10. Minor. Line 238: "Top-1 and top-3 accuracy rise with depth along with NLL."**
They do not rise at every step. Full-width top-1 goes from 41.1 to 41.0 between depths 3 and 4
(`search_B_topk_fullwidth.md`). Selective top-3 goes from 69.2 to 69.1 (`search_B_topk.md`,
`search_B_topksel_d4.md`).
*Fix:* "rise overall with depth".

**CL11. Minor. Statistical caveats on the intervals (lines 54, 183 and 187).**
The contribution says each prediction is broken down "with intervals". The intervals cover only the
principle terms. They come from a single mean-field SVI run, which understates uncertainty. The
search parameters are point estimates fitted given the posterior-mean weights. The bootstrap
resamples games, but the split unit is the player, and players contribute several games.
*Fix:* State these points once in the evaluation protocol. Consider resampling players.

**CL12. Minor. Related work misses the closest search-plus-human-policy work.**
Jacob et al. (2022), "Modeling Strong and Human-Like Gameplay with KL-Regularized Search" (piKL),
combines a human-imitation policy with search to model human play, which is close in spirit to the
model's search on top of a human-fitted policy. Concept-discovery work on chess networks (for
example Schut et al. 2023) is also relevant to "interpretable by construction".
*Fix:* Add a sentence on each.

**CL13. Minor. Line 72: "The softmin over the opponent's replies is a quantal response."**
The log-mean-exp is a soft minimum, a kind of certainty equivalent. It is not the expected value
under logit response probabilities, which is what McKelvey–Palfrey define.
*Fix:* "is related to quantal response", or "in the spirit of".

**CL14. Nit. "44 named chess principles" (abstract).**
The 44 include five piece-type base rates and two popularity features, which are not principles.
*Fix:* "44 named features, most of them chess principles".

**CL15. Nit. The Maia comparison (lines 191 and 223).**
"Maia was trained on games up to 2019" is true of Maia-1. Maia-2's training data is more recent, so
check it and state both. The explanation that Maia-2 trails because it sees only the board is a
guess.
*Fix:* Label it "one possible reason".

---

## 4. Clarity

**K1. Minor. The data paragraph (line 77): oversampling and weights look contradictory.**
"Endgame positions were drawn ten times as often" suggests endgame weights near 0.1, but the weight
is "about 0.65". The reason is that the endgame share only rises to 19% of the sample (report
03-methodology). The paragraph also gives no weight for openings.
*Fix:* Explain in one sentence how the oversampling works and what the shares are before and
after.

**K2. Minor. Missing definitions.**
- Endgame cells start "once non-pawn material is at most 13 pawns" (report 03-methodology). The paper does not say this.
- Line 296: "a drop of at least 0.3 in winning chance" needs its scale. On Lichess's [−1, 1] scale this is 15 percentage points (`blunders_final.md`). Many readers will read 0.3 as 30 points.
- "Forcing" and "quiet" moves are defined only in passing at line 180.

*Fix:* Add the definitions.

**K3. Minor. Line 180: "so depth 1 is exactly full width" is a leap.**
*Fix:* "At depth 1 the estimate of an unsearched reply is its exact one-ply value, so depth 1 is
exactly full width."

**K4. Minor. Section 4, "An exact split" (line 183), is too terse, and the comparison between bands used in Section 7 is never defined.**
Section 7 compares two bands ("a factor of about 3.8 towards d3"). How that factor is computed is
never shown. In the code (`web_v3.contrast`) it is exp of the difference of the two within-band
principle parts, with per-feature terms from the difference in weights.
*Fix:* Give the formula for the comparison between bands and say how the factors in Section 7 are
obtained.

**K5. Minor. The "Development and the test split" paragraph (line 189) is dense, and it uses "careless" before any definition.**
*Fix:* Split it into the order of events: development on validation, the gate and rule on 7,000
validation positions, the preview, the two decisions, and the final scoring. Use the definition
from C4.

**K6. Minor. Table 1 ablation rows are ambiguous.**
"Principle weights refitted with the search" means per-band ML weights, not hierarchical ones.
"Final and a temperature-mixture component" depends on C4. The caption says "Ablations are fitted
the same way", which is unclear.
*Fix:* State in the caption how each ablation is fitted.

**K7. Nit. Figures.**
- The right panel of Figure 2 has no intervals.
- The Elo figure plots a "top 3" series that the text never discusses. Line 193 introduces top-3 bots but no result for them is given.
- The anchor check with the fixed-depth bots (line 193) has no result in the paper. In `elo.md`, all three land within about 100 points of their Lichess ratings.

*Fix:* Add the intervals, and either one clause each on top-3 and the anchor check or remove them.

**K8. Nit. Development-sample metrics "weighted by w" (line 187).**
The first dataset was not oversampled.
*Fix:* Say whether w = 1 there.

**K9. Nit. Line 180: "Searching every legal move at every layer is too costly beyond depth 1".**
Full width was run to depth 5.
*Fix:* "too costly beyond depth 1 on the full training split".

**K10. Nit. AI-sounding phrasing.**
The prose is mostly plain. A few lines read as slogans or "not X but Y" turns:
- line 48: "A player who wants to know … gets little from a black box."
- line 72: "Our model is interpretable by construction."
- line 223: "is what the interpretable form costs in accuracy"
- line 266: "This is not a pull towards what masters play." and "so players follow their peers rather than masters"
- line 268: "that is, they avoid premature attacks"
- line 296: "The rest appears to be judgement that the model does not have."
- line 314: "useful for its explanations rather than for prediction"

*Fix:* Replace each with a plain statement of what was measured. For example, at line 296: "The
remaining excess blunders mostly do not lose material within the three plies the search sees (see
below)."

---

## Response (2026-12-28)

All findings were applied to `docs/paper/main.tex`, and the factual ones also to the report, except as
noted. Untraced numbers are now written by `scripts/paper_numbers.py` to `results/v3/paper_numbers.md`.

- **N1: not a copy.** The depth-4 cost was computed directly (selective depth 4 against full-width depth 4,
  paired by game): 0.0181 [0.0122, 0.0241]. It matches the full-width step from depth 3 to 4 because
  selective depth 4 scores almost exactly what full-width depth 3 scores (1.9982 against 1.9979). The
  interval is now in `paper_numbers.md`.
- **N3:** uniform 3.2712 nats and 5.42% top-1; lookahead gain 0.1015 [0.0975, 0.1056]; Stockfish depth-10
  mixture top-1 43.59%, top-3 71.27%; the Two Knights numbers. All now in `paper_numbers.md`.
- **CL11:** resampling players instead of games gives the same intervals to three decimals (for example the
  lookahead gain, [0.0975, 0.1055]). Stated in the paper; games stay the default.
- **CL1:** wording softened everywhere, (a) the depth-3 share among the lookahead components (0.49 to 0.69)
  and (c) the Stockfish component's rising weight are reported. (b), refitting with β and T shared across
  bands, needs a new fit and was not run.
- **CL3:** stated as a limitation only, by the author's choice; no new evaluation.
- **C6, K7:** figures regenerated (`scripts/report_figures_v3.py`): "principles alone", "plies", feature names
  in the panel titles, intervals on the gain by band.
- **CL15:** Maia-2 was trained on Lichess games from May 2018 to November 2023 (its repository).
