"""Reference results for scripts/check_wasm.mjs: the native search (ecp_core) on random test positions,
with the demo's evaluators, written to data/v3/final/wasm_ref.json (values as float32, as the native
batch returns them)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_web_v3 import native_search  # noqa: E402

meta = json.loads(Path("web/public/model/meta.json").read_text())
evs = [(e[:20], e[20:40], e[40:56], e[56:72]) for e in meta["evaluators"]]
search = native_search(evs)
pos = pd.read_parquet("data/v3/processed/positions", columns=["split", "fen", "band"])
pos = pos[pos.split == "test"].sample(int(sys.argv[1]) if len(sys.argv) > 1 else 30, random_state=2)
cases = []
for i, r in enumerate(pos.itertuples()):
    idx = int(r.band) * 6 + i % 6
    cases.append({"fen": r.fen, "ev": meta["evaluators"][idx], "ref": json.loads(search(r.fen, idx, 3))})
Path("data/v3/final/wasm_ref.json").write_text(json.dumps(cases))
print(f"{len(cases)} reference positions")
