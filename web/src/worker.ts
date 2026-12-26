/// <reference lib="webworker" />
// Runs the model off the main thread: the research code (src/ecp, copied to public/py/ecp) in
// Pyodide, and the lookahead search compiled from Rust to WebAssembly (rust/ecp_wasm).
// Messages in: {type: "init", base} then {id, fn, args}. Out: {status, ...} | {id, result} | {id, error}.
import initWasm, { search } from "./wasm/ecp_wasm.js";
import wasmUrl from "./wasm/ecp_wasm_bg.wasm?url";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.2/full/";
const PY_FILES = ["__init__.py", "features.py", "lookahead.py", "v3features.py", "web_v3.py"];

type Api = Record<string, (...args: unknown[]) => string>;
let resolveBase: (b: string) => void;
const baseReady = new Promise<string>((r) => (resolveBase = r));

const status = (s: string, extra: Record<string, unknown> = {}) => postMessage({ status: s, ...extra });

async function boot(): Promise<Api> {
  const base = await baseReady;
  status("Loading Python");
  const { loadPyodide } = await import(/* @vite-ignore */ `${PYODIDE}pyodide.mjs`);
  const [py] = await Promise.all([loadPyodide({ indexURL: PYODIDE }), initWasm({ module_or_path: wasmUrl })]);
  status("Loading numpy and python-chess");
  await py.loadPackage(["numpy", "micropip"]);
  await py.pyimport("micropip").install("chess==2.0.0");
  status("Loading the model");
  py.FS.mkdirTree("/home/pyodide/ecp");
  await Promise.all(PY_FILES.map(async (f) => {
    py.FS.writeFile(`/home/pyodide/ecp/${f}`, await (await fetch(new URL(`py/ecp/${f}`, base))).text());
  }));
  const [meta, weights] = await Promise.all([
    fetch(new URL("model/meta.json", base)).then((r) => r.text()),
    fetch(new URL("model/weights.bin", base)).then((r) => r.arrayBuffer()),
  ]);
  const evs: Float64Array[] = JSON.parse(meta).evaluators.map((e: number[]) => new Float64Array(e));
  const api = py.pyimport("ecp.web_v3");
  api.init(meta, py.toPy(new Uint8Array(weights)));
  api.set_search((fen: string, idx: number, depth: number) => search(fen, evs[idx], depth));
  // the opening popularity table is large: load it after start-up
  // Some servers (Vite's dev server) send it with Content-Encoding: gzip, so the browser has already
  // decompressed it; others (GitHub Pages) send the raw gzip bytes. Check the gzip magic number.
  fetch(new URL("model/pop.json.gz", base))
    .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(`pop.json.gz ${r.status}`))))
    .then((buf) => {
      const b = new Uint8Array(buf);
      if (b[0] !== 0x1f || b[1] !== 0x8b) return new TextDecoder().decode(b);
      return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).text();
    })
    .then((t) => { api.set_popularity(t); status("popularity", { loaded: true }); })
    .catch((e) => status("popularity", { loaded: false, error: String(e) }));
  return api as unknown as Api;
}

let ready: Promise<Api> | null = null;

// Requests run one at a time. A request may name a channel: a newer request on the same channel
// replaces an older one that has not started (stepping through a game, for example, only needs the
// analysis of the position you stop at).
type Job = { id: number; fn: string; args: unknown[]; channel?: string };
const queue: Job[] = [];
let running = false;

async function pump() {
  if (running) return;
  running = true;
  try {
    const api = await ready!;
    while (queue.length) {
      await new Promise((r) => setTimeout(r, 0)); // let newer messages arrive first
      const job = queue.shift()!;
      try {
        const t0 = performance.now();
        const out = api[job.fn](...job.args);
        postMessage({ id: job.id, result: JSON.parse(out), ms: performance.now() - t0 });
      } catch (err) {
        postMessage({ id: job.id, error: String(err) });
      }
    }
  } catch (err) {
    for (const job of queue.splice(0)) postMessage({ id: job.id, error: String(err) });
  } finally {
    running = false;
  }
}

onmessage = ({ data }: MessageEvent) => {
  if (data.type === "init") {
    resolveBase(data.base);
    ready = boot().then(
      (api) => { status("ready"); return api; },
      (err) => { status("failed", { error: String(err) }); throw err; },
    );
    return;
  }
  const job = data as Job;
  if (job.channel) {
    for (let i = queue.length - 1; i >= 0; i--) {
      if (queue[i].channel === job.channel) {
        postMessage({ id: queue[i].id, superseded: true });
        queue.splice(i, 1);
      }
    }
  }
  queue.push(job);
  pump();
};
