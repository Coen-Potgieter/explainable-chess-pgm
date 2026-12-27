# What would a stronger player play here?

An interpretable model of how chess players at different ratings choose their moves, and why.

**[Try the demo](https://coen-potgieter.github.io/explainable-chess-pgm/)**: compare what a 1200 and
a 2000 would play in any position, or play a bot that imitates a rating while a coach explains each
move. Everything runs in your browser.

**[Read the paper](docs/paper/main.pdf)** (14 pages). The full write-up, with every experiment, is the
[report](docs/report/main.pdf).

<!-- Demo GIF: save it as docs/demo.gif and uncomment the line below.
![The demo comparing what a 1200 and a 2000 would play](docs/demo.gif)
-->

## The idea

Each legal move is scored by a weighted sum of named chess principles: material, king safety,
centre control, development, what players at your rating usually play in this opening, and so on. A
softmax over the legal moves gives the probability that a player of a given rating plays each move.
The weights vary across seven rating bands (1000–2399) under a hierarchical Bayesian random-walk
prior. On top, a shallow search scores the positions a few moves ahead with the player's *own*
principles, and a mixture fitted per rating decides how often each player looks ahead and how far.

Because the model is linear, every prediction splits exactly into principles and lookahead, with
uncertainty intervals. It can say things like "a 1200 most likely plays Ng5 here; a 2000 prefers d3,
mainly because they weigh the centre and their own opening habits differently".

## Results

On 56,000 held-out positions from Lichess rapid games (players never seen in training):

| Model | Log-loss (nats/move) | Top-1 | Top-3 |
|:--|--:|--:|--:|
| Principles only (44 features, hierarchical) | 2.050 | 39.9% | 67.4% |
| **Final model: principles + lookahead** | **1.949** | **42.7%** | **70.6%** |
| Maia-1, a neural network (reference) | 1.488 | 51.9% | 80.1% |
| Maia-2, a newer neural network (reference) | 1.526 | 50.5% | 78.9% |

- **Stronger players look further ahead.** The fitted share of decisions that look three plies
  (half-moves) ahead rises from 12% at 1000 to 34% at 2200, and the gain from lookahead grows with rating
  (0.06 nats at 1000, 0.15 at 2200). Nothing in the model forces this ordering.
- **Lookahead adds about 245 Elo** to bots that play their most likely move. Rated in games against
  Maia's Lichess bots, these final bots play at about 1575–1765 on the Lichess rapid scale.
- **Skill shows up as weights.** Moves are about equally predictable at every rating; what changes
  is how players weigh things, above all material.
- **Honest limits.** The model trails Maia-1 by 0.46 nats (Maia-2 is no closer), and its bots don't avoid bad moves the way
  strong humans do: their blunder rate barely falls with rating, while humans' falls threefold.

More in the [paper](docs/paper/main.pdf); the full write-up is the [report](docs/report/main.pdf).

## Repository

| Path | What |
|:--|:--|
| [`docs/paper/`](docs/paper/) | The paper (LaTeX; `main.pdf` is built) |
| [`docs/report/`](docs/report/) | The report (LaTeX; `main.pdf` is built) |
| [`docs/research-log.md`](docs/research-log.md) | Lab notebook: every decision, bug and negative result, in order |
| [`docs/design.md`](docs/design.md) | Design, with every hypothesis written down before its run |
| [`docs/feature-decisions.md`](docs/feature-decisions.md) | Why each feature was added, dropped or redefined |
| [`docs/demo.md`](docs/demo.md) | How the demo is built and what was checked |
| `src/ecp/` | Features, model and explanations (Python) |
| `rust/ecp_core`, `rust/ecp_wasm` | The search, in Rust; compiled to WebAssembly for the demo |
| `scripts/` | Pipelines and experiments; each writes to `results/` |
| `web/` | The demo (React, Pyodide, WebAssembly) |
| `cloud/` | Scripts for the large searches and games on a cloud machine |

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
brew install stockfish   # engine baselines and blunder analysis
# The Rust search core (needs a Rust toolchain)
(cd rust/ecp_core && VIRTUAL_ENV=../../.venv ../../.venv/bin/maturin develop --release)
.venv/bin/pytest
```

Data goes in `data/` (git-ignored) and is regenerated from the public Lichess dump.

## Demo

```bash
cd web && npm install && npm run dev   # http://localhost:5173
```

GitHub Pages builds and deploys it on every push to `main` (`.github/workflows/pages.yml`; one-time
setup: Settings → Pages → Source: "GitHub Actions"). See [`web/README.md`](web/README.md).

## Pipeline

Each script writes its results under `results/`; [`docs/report/`](docs/report/) Appendix B maps every
result in the report to its script.

```bash
# First stage (v1, v2): first dataset, 34 features, extensions
curl -s https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst \
  | zstd -dc | .venv/bin/python scripts/collect_games.py --per-band 15000
.venv/bin/python scripts/build_features.py --games-per-band 4000 --positions-per-game 10
.venv/bin/python scripts/engine_evals.py
.venv/bin/python scripts/run_m2.py   # baselines + flat conditional logit
.venv/bin/python scripts/run_m3.py   # hierarchical Bayesian model
.venv/bin/python scripts/run_m4.py   # principles vs tactics, engine baseline
.venv/bin/python scripts/run_m5.py   # explanation analysis
.venv/bin/python scripts/run_m7.py && .venv/bin/python scripts/analyze_m7.py   # latent styles
.venv/bin/python scripts/run_m9.py   # lookahead as an evaluator
.venv/bin/python scripts/run_m10.py && .venv/bin/python scripts/play_m10.py play   # calculation, games
.venv/bin/python scripts/run_test_eval.py   # first test split (frozen models only)

# Between the stages: Maia comparison and Lichess-scale Elo
.venv/bin/python scripts/run_maia.py
.venv/bin/python scripts/play_maia.py play

# Second stage (v3): new data, v3f features, own search, final model
.venv/bin/python scripts/collect_v3.py && .venv/bin/python scripts/build_v3.py
.venv/bin/python scripts/run_v3.py phase     # also: compare, datalift, ablate, drivers
.venv/bin/python scripts/b_search.py --engine rust ...   # searches (see docs/design.md §3.7-3.12)
.venv/bin/python scripts/fit_b.py ...                     # variant B fits
.venv/bin/python scripts/final_eval.py score ...          # final evaluation (frozen model only)
.venv/bin/python scripts/play_final.py ...                # Elo of the final bots
.venv/bin/python scripts/build_web_v3.py && bash scripts/build_wasm.sh   # demo bundle
```

## Citation

If you use this work, please cite the paper:

```bibtex
@misc{potgieter2026interpretable,
  title  = {An Interpretable, Rating-Conditioned Model of Human Chess Moves with Shallow Lookahead},
  author = {Potgieter, Gerhardus Coenraad},
  year   = {2026},
  url    = {https://github.com/coen-potgieter/explainable-chess-pgm}
}
```

## Licence

The code is released under the [MIT licence](LICENSE).
