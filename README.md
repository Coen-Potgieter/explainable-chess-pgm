# explainable-chess-pgm

An interpretable, rating-conditioned probabilistic model of human chess move choice.

Each legal move is scored by a weighted sum of named chess principles (development, king
safety, centre control, ...) and cheap tactical signals (material won, pieces left hanging,
threats). A softmax over legal moves gives the probability that a player of a given rating
plays each move. The weights vary across rating bands under a hierarchical Bayesian
random-walk prior. Because the model is linear in its features, every prediction comes with
an exact explanation, including contrastive ones such as "a 2000-rated player would prefer
O-O here, mainly because they weight king safety more and material grabs less".

- Design and research questions: [`docs/design.md`](docs/design.md)
- Lab notebook: [`docs/research-log.md`](docs/research-log.md)
- Report: [`docs/report/main.pdf`](docs/report/main.pdf) (LaTeX source in `docs/report/`; a shorter Markdown version is in [`docs/report.md`](docs/report.md))
- Reading list: [`docs/reading-list.md`](docs/reading-list.md)

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
brew install stockfish   # only for the engine baseline (scripts/engine_evals.py)
# Optional: the Rust search core for variant B (needs a Rust toolchain; docs/design.md §3.8)
(cd rust/ecp_core && VIRTUAL_ENV=../../.venv ../../.venv/bin/maturin develop --release)
.venv/bin/pytest
```

## Pipeline

```bash
# 1. Stream the head of a Lichess monthly dump; keep filtered games per rating band.
curl -s https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst \
  | zstd -dc | .venv/bin/python scripts/collect_games.py --per-band 15000

# 2. Sample positions and compute features for every legal move.
.venv/bin/python scripts/build_features.py --games-per-band 4000 --positions-per-game 10

# 3. Stockfish evals for a stratified subsample (engine baseline only).
.venv/bin/python scripts/engine_evals.py

# 4. Experiments (each writes results/mN/summary.md).
.venv/bin/python scripts/run_m2.py   # baselines + flat conditional logit
.venv/bin/python scripts/run_m3.py   # hierarchical Bayesian model
.venv/bin/python scripts/run_m4.py   # principles vs tactics, engine baseline
.venv/bin/python scripts/run_m5.py   # explanation analysis
.venv/bin/python scripts/run_m7.py   # latent-style mixtures (grid; fits cached in results/m7/fits)
.venv/bin/python scripts/analyze_m7.py
.venv/bin/python scripts/check_underpromotion.py   # feature-bug side experiment
.venv/bin/python scripts/build_lookahead.py         # M9: reply-level features for a subsample (~85 min)
.venv/bin/python scripts/build_lookahead.py --engine-val   # same, Stockfish-scored validation positions (~25 min)
.venv/bin/python scripts/run_m9.py                  # lookahead models d0 / d1 / mix and controls
.venv/bin/python scripts/analyze_m9_blunders.py     # blunder rates, humans vs models
for k in 1 2 4 6; do .venv/bin/python scripts/engine_evals.py --reuse train val --depth $k --out-name evals_d$k.parquet; done
.venv/bin/python scripts/run_m10.py                 # principles + depth-k calculation features
.venv/bin/python scripts/play_m10.py play           # 1,080 rated games vs Stockfish anchors (~45 min)
.venv/bin/python scripts/play_m10.py rate

# 5. Final test-split evaluations (run once, after choices are frozen on validation).
.venv/bin/python scripts/run_test_eval.py
.venv/bin/python scripts/run_test_m7.py
```

## Demo

![Demo: what a 1200 and a 2000 would play, and why](docs/img/demo.png)

`web/` is a static site that runs the research code in the browser (Pyodide). Build the
model bundle and serve it locally:

```bash
.venv/bin/python scripts/build_web.py
cd web && python3 -m http.server 8765   # open http://localhost:8765
```

See `web/README.md` for details and GitHub Pages deployment.

Data goes in `data/` (git-ignored). Small result tables and figures go in `results/`.
