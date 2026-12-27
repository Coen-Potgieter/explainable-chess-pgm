# Explainable Chess PGM

Research side project: an interpretable probabilistic model of human chess move choice,
conditioned on player rating. It explains moves through weighted, human-style principles
and contrasts what players at different ratings would do ("you're 1200; a 2000 would play
X here because it weights king safety more").

Core model (tentative): a hierarchical Bayesian conditional logit over legal moves, with
interpretable principle features plus cheap tactical features, and weights partially pooled
across rating bands. Stretch goal: latent plans.

- Design: `docs/design.md`; lab notebook: `docs/research-log.md`; report: `docs/report/` (LaTeX,
  build with `latexmk -pdf main.tex` there; `main.pdf` is committed; figures of Part II from
  `scripts/report_figures_v3.py`); short paper draft: `docs/paper/` (same build; reuses the report's
  figures); plan: `docs/publication-plan.md`. `docs/report.md` is an outdated first-stage summary.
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
  Exception, agreed with the user: the small demo bundle `web/public/model/` (and the built
  WebAssembly search in `web/src/wasm/`) is committed for GitHub Pages.
- Experiments must be reproducible: fixed seeds, and configs saved alongside results.

## Commands
- Setup: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt` (and `brew install stockfish`)
- Rust search core (variant B): `cd rust/ecp_core && VIRTUAL_ENV=../../.venv ../../.venv/bin/maturin develop --release`.
  It must match the Python reference (`src/ecp/search*.py`) exactly; check with `scripts/check_rust_parity.py`.
- Tests: `.venv/bin/pytest`
- Pipeline and experiments: see README "Pipeline". Each `scripts/run_mN.py` writes `results/mN/summary.md`.
- Maia-2 reference: `scripts/run_maia2.py` in its own `.venv-maia2` (`pip install maia2==0.11.0 pyarrow`; torch stays out of requirements.txt).
- Final test-split evaluation: `.venv/bin/python scripts/run_test_eval.py` and `scripts/run_test_m7.py` (run only when model choices are frozen).
- Demo: `cd web && npm install && npm run dev` (see `web/README.md`, `docs/demo.md`). It runs
  `src/ecp/{features,lookahead,v3features,web_v3}.py` in Pyodide, so keep those free of non-numpy
  dependencies. Rebuild generated parts only when their sources change: `bash scripts/build_wasm.sh`
  (rust -> `web/src/wasm/`), `.venv/bin/python scripts/build_web_v3.py` (-> `web/public/model/`),
  `.venv/bin/python scripts/build_openings.py` (opening names, from `data/external/chess-openings/`).
  Checks: `scripts/check_web_v3.py`, `scripts/check_wasm_ref.py` + `node scripts/check_wasm.mjs`.
- Long jobs (collection, features, Stockfish, M3) take 15–70 min. Run them in the background and log to `data/*.log`.
