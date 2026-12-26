// Copies the research code the demo runs in Pyodide (src/ecp) into public/py/ecp, so the browser
// computes exactly the evaluated features. Run by `npm run dev` / `npm run build`.
import { cpSync, mkdirSync } from "node:fs";
const files = ["__init__.py", "features.py", "lookahead.py", "v3features.py", "web_v3.py"];
mkdirSync(new URL("../public/py/ecp/", import.meta.url), { recursive: true });
for (const f of files) cpSync(new URL(`../../src/ecp/${f}`, import.meta.url), new URL(`../public/py/ecp/${f}`, import.meta.url));
console.log(`copied ${files.length} files to public/py/ecp`);
