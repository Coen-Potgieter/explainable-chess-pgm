// Runs the research code (src/ecp, copied to web/py/ecp by scripts/build_web.py) in Pyodide,
// off the main thread. Messages: {id, fn, args} -> {id, result} | {id, error}.
importScripts("https://cdn.jsdelivr.net/pyodide/v0.27.2/full/pyodide.js");

const PY_FILES = ["__init__.py", "features.py", "explain.py", "web_api.py"];

async function boot() {
  const py = await loadPyodide();
  postMessage({ status: "Loading numpy and python-chess" });
  await py.loadPackage(["numpy", "micropip"]);
  await py.pyimport("micropip").install("chess==2.0.0");
  postMessage({ status: "Loading the model" });
  py.FS.mkdirTree("/home/pyodide/ecp");
  for (const f of PY_FILES) {
    const src = await (await fetch(`py/ecp/${f}`)).text();
    py.FS.writeFile(`/home/pyodide/ecp/${f}`, src);
  }
  const [meta, weights] = await Promise.all([
    fetch("model/meta.json").then((r) => r.text()),
    fetch("model/weights.bin").then((r) => r.arrayBuffer()),
  ]);
  const api = py.pyimport("ecp.web_api");
  api.init(meta, py.toPy(new Uint8Array(weights)));
  return api;
}

const ready = boot().then(
  (api) => { postMessage({ status: "ready" }); return api; },
  (err) => { postMessage({ status: "failed", error: String(err) }); throw err; },
);

onmessage = async ({ data }) => {
  const { id, fn, args } = data;
  try {
    const api = await ready;
    const out = api[fn](...args);
    postMessage({ id, result: JSON.parse(out) });
  } catch (err) {
    postMessage({ id, error: String(err) });
  }
};
