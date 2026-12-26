# Browser demo

The final model (official v3f principles + variant B lookahead) in the browser: React interface,
the research code in Pyodide, and the lookahead search compiled from Rust to WebAssembly. Design,
checks and open decisions: `docs/demo.md`.

```bash
cd web && npm install && npm run dev      # http://localhost:5173
npm run build                             # production build in web/dist (the Pages workflow runs this)
```

Rebuild the generated parts only when their sources change:

- `src/wasm/`: `bash scripts/build_wasm.sh` (needs rustup with the wasm32 target and wasm-bindgen-cli 0.2.100).
- `public/model/`: `.venv/bin/python scripts/build_web_v3.py` (needs `data/`).

`public/py/` is copied from `src/ecp` by `npm run dev` / `npm run build` and is not committed.
The previous demo (v2 model, plain JavaScript) is kept in `legacy/` for reference.
