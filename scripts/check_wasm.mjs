// The WebAssembly search (web/src/wasm) must equal the native extension (ecp_core) exactly:
// moves, v0 and every leaf value (compared in float32, the native batch's precision), depths 1-3.
// Reference: python scripts/check_wasm_ref.py. Run: node scripts/check_wasm.mjs
import { readFileSync } from "node:fs";
import init, { search } from "../web/src/wasm/ecp_wasm.js";

await init({ module_or_path: readFileSync(new URL("../web/src/wasm/ecp_wasm_bg.wasm", import.meta.url)) });
const cases = JSON.parse(readFileSync("data/v3/final/wasm_ref.json", "utf8"));
let bad = 0, leaves = 0, ms = 0;
for (const c of cases) {
  const t0 = performance.now();
  const r = JSON.parse(search(c.fen, new Float64Array(c.ev), 3));
  ms += performance.now() - t0;
  const same = (a, b) => a.length === b.length && a.every((x, i) => Math.fround(x) === b[i]);
  let ok = JSON.stringify(r.moves) === JSON.stringify(c.ref.moves) && same(r.v0, c.ref.v0);
  for (let d = 0; d < 3 && ok; d++) {
    r.depths[d].vals.forEach((v, j) => { leaves += v.length; ok = ok && same(v, c.ref.depths[d].vals[j]); });
    r.depths[d].lines.forEach((l, j) => { ok = ok && (l.length > 0) === (r.depths[d].vals[j].length > 0); });
  }
  if (!ok) { bad++; console.log("MISMATCH", c.fen); }
}
console.log(`${cases.length - bad}/${cases.length} positions identical (${leaves.toLocaleString()} leaves); ` +
            `mean ${(ms / cases.length).toFixed(0)} ms per position (depths 1-3)`);
console.log(bad ? "WASM PARITY FAILED" : "WASM PARITY OK");
process.exit(bad ? 1 : 0);
