# Handoff: theory notes in `docs/theory/`

For an agent continuing work on the user's personal theory notes. Read this, `CLAUDE.md`, and the style guide before editing anything.

## What the notes are

- Personal Obsidian study notes that explain the theory behind this project (an interpretable, rating-conditioned model of human chess move choice) to the user, who knows general ML but not this project's statistics.
- 17 notes, `ECP-` prefix. `ECP-Index.md` gives the reading order; `ECP-Notation.md` is the shared symbol reference.
- Reading order: Notation (reference) → Distributions → BayesianBasics → ConjugatePriors → ConditionalLogit → Features → Evaluation → GraphicalModels → RandomWalkPrior → HierarchicalPrior → MCMC → ApproximateInference → Mixtures → Lookahead → Calculation → EloRatings.
- The user has reviewed Distributions, BayesianBasics, ConjugatePriors and part of ConditionalLogit. The rest are unreviewed, so they may have errors the user hasn't caught.

## Hard rules

- **Never regenerate or overwrite a note.** The user edits notes directly, sometimes while you're working. Make targeted edits only, and re-read a note before editing it. Keep the user's own wording, equations and layout. If one of their edits is wrong, fix it narrowly and say so in chat.
- **Follow the style guide:** `/Users/coenpotgieter/Documents/Obsidian/Vault1/Note-Style-Guide.md`. Read it in full. The main points:
  - Frontmatter has the `ai-generated` tag and a specific `source:` line. Notes start with a `> [!summary] Short Version` callout. Then comes the Overview (What Is It? / Why Do We Care?), then Method, then Examples or a Full Worked Example, then Videos.
  - Use bullets throughout, short fragments, no hard wraps, British spelling and no emojis. Write in first-person plural ("we").
  - Give intuition before formalism, and explain *why* for non-obvious results. Every non-trivial idea gets a worked example with concrete numbers.
  - Say things once; put comparisons in one table.
  - Diagrams go under a `### Diagram` heading. Use Mermaid for simple graphs, otherwise a `> [!todo] Diagram` placeholder. Never create Excalidraw drawings.
  - Mark project-specific claims that aren't in the project docs with "(not in source)".
- **Link videos only**, never text articles. Check every link exists before adding it, for example with `curl -s "https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v=ID&format=json"`. Don't describe a video's content beyond what its title supports.
- **Git** (see `CLAUDE.md`):
  - Commit when done, without asking, and batch related work into one commit. Messages are plain, with no AI attribution.
  - Never push. Report the SHA and subject, then end with `Don't forget to push!` and `git push origin main`.
- **Never use Claude Docs** or open new windows. Anything written for the user goes in `docs/` as Markdown.

## Conventions already in place

- **Bold means vector:** $\mathbf{w}$, $\mathbf{x}(s,a)$, $\mathbf{w}_{b,p}$, $\mathbf{r}_b$, $\mathbf{v}_b$, $\boldsymbol\psi$, $\boldsymbol\phi$. Entries stay plain ($w_f$, $x_f$). Per-feature scalar derivations stay plain, for example shrinkage in HierarchicalPrior.
- Two renames from `docs/report.md`:
  - the softmin temperature is $T_b$ (the report writes $\tau_b$, which clashes with the step size $\tau_f$);
  - generic parameters are $\theta$.
- $\beta$ is the Beta parameter, and $\beta_k$ is the blunder indicator; context tells them apart.
- Pseudo-counts are explained in Distributions in two readings: $\alpha-1, \beta-1$ goes with the mode or MAP, and $\alpha, \beta$ goes with the mean. Keep later notes consistent with that.
- **Figures** (Distributions, MCMC, and the funnel in ApproximateInference) are matplotlib PNGs in `docs/theory/img/`, made by `make_distribution_figures.py` and `make_mcmc_figures.py` there. Run them with `.venv/bin/python docs/theory/img/<script>` from the repo root.
  - They're embedded as `![[ECP-Distributions-<name>.png | center | 1200]]`. The user widened these to 1200, so use 1200.
  - PNGs go beyond the style guide's diagram rule. The user accepted this because density curves can't be drawn in Mermaid.
- `source:` lines name the project files used (`docs/report.md` sections, `src/ecp/*.py`). For general theory, they say "Written from general knowledge, not checked against a text" and suggest a textbook to cross-check.

## How the user works with you

- They leave queries inline as lines starting `CLAUDE:`. For each one:
  - If the answer belongs in the note, replace the marker with bullets (or a callout) in the note's style, at that spot.
  - If it's only a question, answer in chat and delete the marker.
  - After that, check with `grep -rn CLAUDE docs/theory` that none remain.
- They want pushback. If a query rests on a misunderstanding, say so plainly. If they're right that something is useless or wrong, agree and say why.
- Some design questions are parked for later discussion with the user (see "Open discussions" in `docs/ideas.md`, eg. whether M7's latent "styles" are really styles). If a query touches one, answer it but don't treat it as decided, and don't rename things in the notes on your own.
- Check every arithmetic result in worked examples (use Python). Results quoted from the project must match `docs/report.md` or `results/*/summary.md`. Don't invent numbers.

## Known items to fix in the notes

- **BayesianBasics, the L2 link:** the note says λ = 1/σ², which holds for a *summed* log-likelihood. The code (`src/ecp/clogit.py`) minimises the *mean* NLL plus `0.5 * l2 * ||W||²`. So the implied prior is σ = 1/√(l2 · N): with l2 = 1e-4 and N ≈ 225k, that's σ ≈ 0.2 per standardised weight. That's still weak next to the data, but not weak in absolute terms. Add a bullet; don't rewrite the section.

## Where facts come from

- Project: `docs/report.md` (the write-up and the main source for notes), `docs/design.md`, `docs/research-log.md`, `results/mN/summary.md`, and `src/ecp/`.
- If a note and the report disagree, the report wins. Fix the note and tell the user.
