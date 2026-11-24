# Explainable Chess PGM

Research side project: an interpretable probabilistic model of human chess move choice,
conditioned on player rating. It explains moves through weighted, human-style principles
and contrasts what players at different ratings would do ("you're 1200; a 2000 would play
X here because it weights king safety more").

Core model (tentative): a hierarchical Bayesian conditional logit over legal moves, with
interpretable principle features plus cheap tactical features, and weights partially pooled
across rating bands. Stretch goal: latent plans.

- Design and current milestone: `docs/design.md` (not written yet)
- Reading list: `docs/reading-list.md`

## Working style
- Design before code. Don't scaffold or implement beyond the current agreed milestone.
- Work in small milestones. Each one ends with something runnable and evaluated.
- Push back on ideas you disagree with. Ask clarifying questions one or two at a time.
- Report results honestly, including negative ones. Never tune on the test set.

## Documents
- Never use Claude Docs (the claude.ai docs connector) or open documents in a new window.
- Any document meant for the user goes in `docs/` as Markdown.

## Git
- Never add "Co-Authored-By: Claude", "Generated with Claude Code", session links or any
  other AI attribution to commit messages or PR descriptions. Messages are concise and plain.
- When you finish applying changes, commit them yourself. Don't ask first, and don't hand back
  a command to paste. Batch related work into one commit rather than committing as you go.
- Then report the SHA and subject line, and end with `Don't forget to push!` and the push command.
- Never push.

## Code conventions
- Python 3.12, dependencies managed with pip (`requirements.txt`) in a virtual environment.
- Data: pandas, with Parquet for intermediate data.
- Raw and derived data live in `data/` and are git-ignored. Never commit data or model files.
- Experiments must be reproducible: fixed seeds, and configs saved alongside results.

## Commands
(Fill in once they exist: setup, tests, feature extraction, training, evaluation.)
