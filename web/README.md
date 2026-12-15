# Browser demo

A static site that runs the project's own Python code (`src/ecp/features.py`,
`explain.py`, `web_api.py`) in the browser with Pyodide. There is no server and no
separate JavaScript port of the model, so the demo computes exactly the features and
explanations reported in `docs/report.md`.

- `model/meta.json`, `model/weights.bin`: 100 posterior draws of the hierarchical v2
  weights (7 bands × 3 phases × 34 features, float32, 0.29 MB) and the training
  standardiser. `model/examples.json`: validation positions (never test) where 1200 and
  2000 disagree for a credible reason.
- `worker.js` loads Pyodide, numpy and python-chess in a Web Worker. `app.js` only renders.

Build and run locally:

```bash
.venv/bin/python scripts/build_web.py      # needs results/m3/posterior.npz and data/
cd web && python3 -m http.server 8765      # open http://localhost:8765
```

Deploy: `.github/workflows/pages.yml` publishes `web/` to GitHub Pages on push to main.
Enable it once under Settings → Pages → Source: GitHub Actions.

The bot in "Play the model" samples moves from the model: it draws one set of weights from
the posterior, then a move from the softmax. It plays like the model, not like a strong engine,
and it blunders.
