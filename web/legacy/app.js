// UI for the rating-aware chess coach. All chess logic and model maths run in Python
// (worker.js -> ecp.web_api); this file only renders and routes clicks.

const BANDS = ["1000–1199", "1200–1399", "1400–1599", "1600–1799", "1800–1999", "2000–2199", "2200–2399"];
const SHORT = ["1000", "1200", "1400", "1600", "1800", "2000", "2200"];
const START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const FILES = "abcdefgh";
const $ = (id) => document.getElementById(id);

// ---------- worker ----------
const worker = new Worker("worker.js");
let nextId = 0;
const pending = new Map();
let ready = false;
worker.onmessage = ({ data }) => {
  if (data.status) {
    if (data.status === "ready") { ready = true; setStatus(""); refresh(); }
    else if (data.status === "failed") setStatus(`Python failed to start: ${data.error}. Reload the page to try again.`, true);
    else setStatus(`${data.status}…`);
    return;
  }
  const p = pending.get(data.id);
  pending.delete(data.id);
  if (data.error) p.reject(new Error(data.error)); else p.resolve(data.result);
};
const call = (fn, ...args) => new Promise((resolve, reject) => {
  const id = nextId++;
  pending.set(id, { resolve, reject });
  worker.postMessage({ id, fn, args });
});

// ---------- state ----------
const S = {
  start: START, history: [], flipped: false, mode: "explore",
  you: 1, coach: 5, side: "w", opp: 2,
  legal: null, analysis: null, selSq: null, focusMove: null, feedback: null, token: 0, botBusy: false,
};

function setStatus(msg, err = false) {
  $("status").textContent = msg;
  $("status").classList.toggle("err", err);
}

// ---------- board ----------
function parseFen(fen) {
  const rows = fen.split(" ")[0].split("/");
  const out = {};
  rows.forEach((row, r) => {
    let f = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) f += +ch;
      else { out[FILES[f] + (8 - r)] = (ch === ch.toUpperCase() ? "w" : "b") + ch.toUpperCase(); f++; }
    }
  });
  return out;
}

function squareOrder() {
  const sqs = [];
  for (let r = 7; r >= 0; r--) for (let f = 0; f < 8; f++) sqs.push(FILES[f] + (r + 1));
  return S.flipped ? sqs.reverse() : sqs;
}

function renderBoard() {
  const board = $("board");
  const fen = S.legal ? S.legal.fen : S.start;
  const pieces = parseFen(fen);
  const last = S.history.length ? S.history[S.history.length - 1] : null;
  const targets = S.selSq && S.legal ? S.legal.legal.filter((u) => u.startsWith(S.selSq)).map((u) => u.slice(2, 4)) : [];
  board.innerHTML = "";
  document.body.dataset.ply = String(S.history.length);
  squareOrder().forEach((sq, i) => {
    const f = FILES.indexOf(sq[0]), r = +sq[1] - 1;
    const el = document.createElement("button");
    el.className = `sq ${(f + r) % 2 ? "l" : "d"}`;
    el.dataset.sq = sq;
    el.setAttribute("aria-label", sq + (pieces[sq] ? ` ${pieces[sq]}` : ""));
    if (last && (last.slice(0, 2) === sq || last.slice(2, 4) === sq)) el.classList.add("last");
    if (S.selSq === sq) el.classList.add("sel");
    if (S.legal && S.legal.check_sq === sq) el.classList.add("check");
    if (targets.includes(sq)) el.classList.add("target", ...(pieces[sq] ? ["occ"] : []));
    if (pieces[sq]) {
      const img = document.createElement("img");
      img.src = `pieces/${pieces[sq]}.svg`; img.alt = "";
      el.appendChild(img);
    }
    if (i % 8 === 0) el.insertAdjacentHTML("beforeend", `<span class="coord rank">${sq[1]}</span>`);
    if (i >= 56) el.insertAdjacentHTML("beforeend", `<span class="coord file">${sq[0]}</span>`);
    el.addEventListener("click", () => onSquare(sq, pieces));
    board.appendChild(el);
  });
}

function sqXY(sq) {
  let x = FILES.indexOf(sq[0]) + 0.5, y = 8 - +sq[1] + 0.5;
  if (S.flipped) { x = 8 - x; y = 8 - y; }
  return [x, y];
}

function drawArrows(list) {
  const svg = $("arrows");
  const color = { you: "var(--you)", coach: "var(--coach)", ink: "var(--ink)" };
  svg.innerHTML = `<defs>${Object.entries(color).map(([k, c]) =>
    `<marker id="h-${k}" viewBox="0 0 4 4" refX="2" refY="2" markerWidth="2.4" markerHeight="2.4" orient="auto">
       <path d="M0,0 L4,2 L0,4 z" fill="${c}"/></marker>`).join("")}</defs>`;
  for (const { uci, kind } of list) {
    const [x1, y1] = sqXY(uci.slice(0, 2)), [x2, y2] = sqXY(uci.slice(2, 4));
    const len = Math.hypot(x2 - x1, y2 - y1), k = (len - 0.35) / len;
    svg.insertAdjacentHTML("beforeend",
      `<line x1="${x1}" y1="${y1}" x2="${x1 + (x2 - x1) * k}" y2="${y1 + (y2 - y1) * k}" stroke="${color[kind]}"
        stroke-width="0.16" stroke-linecap="round" opacity="0.8" marker-end="url(#h-${kind})"/>`);
  }
}

function defaultArrows() {
  const con = S.mode === "explore" ? S.analysis?.contrast : S.feedback?.contrast;
  if (S.mode === "explore" && S.analysis?.moves?.length) {
    if (con) return drawArrows([{ uci: con.move_weak, kind: "you" }, { uci: con.move_strong, kind: "coach" }]);
    return drawArrows([{ uci: S.analysis.moves[0].uci, kind: "coach" }]);
  }
  drawArrows([]);
}

async function onSquare(sq, pieces) {
  if (!ready || !S.legal || S.botBusy) return;
  if (S.mode === "play" && S.legal.turn !== S.side) return;
  if (S.selSq) {
    const cands = S.legal.legal.filter((u) => u.startsWith(S.selSq) && u.slice(2, 4) === sq);
    if (cands.length) {
      const uci = cands.find((u) => u.length === 4 || u.endsWith("q")) || cands[0];
      S.selSq = null;
      return makeMove(uci);
    }
  }
  const mine = pieces[sq] && pieces[sq][0] === S.legal.turn;
  S.selSq = mine && S.selSq !== sq ? sq : null;
  renderBoard();
}

async function makeMove(uci) {
  if (S.mode === "play") {
    S.feedback = null;
    const before = S.history.slice();
    S.history.push(uci);
    S.focusMove = null;
    renderBoard();
    renderCoach();
    setStatus("Coach is looking at your move…");
    S.feedback = await call("coach", S.start, JSON.stringify(before), uci, S.you, S.coach);
  } else {
    S.history.push(uci);
    S.focusMove = null;
  }
  await refresh();
}

// ---------- analysis ----------
async function refresh() {
  if (!ready) return renderBoard();
  const token = ++S.token;
  const hist = JSON.stringify(S.history);
  S.legal = await call("legal", S.start, hist);
  if (token !== S.token) return;
  $("fen").value = S.legal.fen;
  renderBoard();
  if (S.legal.status === "checkmate" || S.legal.status === "stalemate") {
    S.analysis = null;
    setStatus(S.legal.status === "checkmate" ? "Checkmate." : "Stalemate.");
    renderCoach(); renderMoves(); drawArrows([]);
    return;
  }
  if (S.mode === "play" && S.legal.turn !== S.side) return botTurn(token);
  setStatus(S.mode === "play" ? "Your move." : "Thinking…");
  S.analysis = await call("analyse", S.start, hist, S.you, S.coach);
  if (token !== S.token) return;
  setStatus(S.mode === "play" ? "Your move." : "");
  renderCoach(); renderMoves(); defaultArrows();
  if (S.focusMove) showWhy(S.focusMove);
}

async function botTurn(token) {
  S.botBusy = true;
  setStatus(`A ${SHORT[S.opp]} player is thinking…`);
  renderCoach();
  try {
    const [mv] = await Promise.all([
      call("bot_move", S.start, JSON.stringify(S.history), S.opp, Math.floor(Math.random() * 2 ** 31)),
      new Promise((r) => setTimeout(r, 500)),
    ]);
    if (token !== S.token) return;
    S.history.push(mv.uci);
  } finally { S.botBusy = false; }
  await refresh();
}

const pct = (p) => (p >= 0.995 ? ">99" : p < 0.005 ? "<1" : Math.round(p * 100)) + "%";
const fmt = (v) => (Number.isInteger(v) ? v : +v.toFixed(2));

function termsHTML(con, coachLabel) {
  const scale = Math.max(...con.terms.map((t) => Math.max(Math.abs(t.q05), Math.abs(t.q95), Math.abs(t.mean))), 1e-6);
  const x = (v) => 50 + (v / scale) * 50;
  return `<ol class="terms">${con.terms.map((t) => {
    const lo = Math.min(x(t.q05), x(t.q95)), hi = Math.max(x(t.q05), x(t.q95));
    const left = Math.min(50, x(t.mean)), width = Math.abs(x(t.mean) - 50);
    const notes = [];
    if (!t.credible) notes.push("90% interval includes zero");
    if (!t.identified) notes.push("weight set mostly by the prior, too few training examples");
    const name = t.feature === "castles" ? "castles (net of moving the king)" : t.phrase;
    return `<li class="term ${t.credible && t.identified ? "" : "weak"}">
      <div class="bar" title="Contribution ${t.mean.toFixed(2)} [${t.q05.toFixed(2)}, ${t.q95.toFixed(2)}]">
        <span class="axis"></span>
        <span class="fill ${t.mean >= 0 ? "pos" : "neg"}" style="left:${left}%;width:${width}%"></span>
        <span class="ci" style="left:${lo}%;width:${Math.max(hi - lo, 0.5)}%"></span></div>
      <p><span class="feat">${name}</span>: ${t.more} ${fmt(t.v_more)}, ${t.less} ${fmt(t.v_less)}.
        A ${coachLabel} player is ${t.strong_likes ? "more drawn to" : "more put off by"} this.
        ${notes.length ? `<br><span class="note">${notes.join("; ")}</span>` : ""}</p></li>`;
  }).join("")}</ol>`;
}

function renderCoach() {
  const el = $("coach");
  const you = SHORT[S.you], co = SHORT[S.coach];
  if (S.mode === "play") {
    const fb = S.feedback;
    if (!fb) { el.innerHTML = S.history.length ? "" : `<p class="agree">Make a move. The coach will compare it with what a ${co} player would play.</p>`; return; }
    if (!fb.contrast) {
      el.innerHTML = `<p class="say"><b>${fb.san_played}</b> is also the most likely move for a <span class="c">${co}</span> player (${pct(fb.p_played[S.coach])}).</p>`;
      return;
    }
    const c = fb.contrast;
    el.innerHTML = `<p class="say">You played <b class="y">${fb.san_played}</b>: ${pct(fb.p_played[S.you])} likely at ${you},
      ${pct(fb.p_played[S.coach])} at ${co}. A <span class="c">${co}</span> player would most likely play
      <b class="c">${c.san_strong}</b> (${pct(c.p_strong[1])}).</p>
      <p class="small">What pushes a ${co} player towards ${c.san_strong}, compared with a ${you} player:</p>
      ${termsHTML(c, co)}`;
    return;
  }
  const a = S.analysis;
  if (!a || !a.moves?.length) { el.innerHTML = ""; return; }
  const c = a.contrast;
  if (!c) {
    el.innerHTML = `<p class="say">Players at <span class="y">${you}</span> and <span class="c">${co}</span> would both most
      likely play <b>${a.moves[0].san}</b> here (${pct(a.moves[0].p[S.you])} and ${pct(a.moves[0].p[S.coach])}).</p>
      <p class="small">Move the sliders apart, or try one of the example positions.</p>`;
    return;
  }
  el.innerHTML = `<p class="say">A <span class="y">${you}</span> player most likely plays <b class="y">${c.san_weak}</b>
    (${pct(c.p_weak[0])}). A <span class="c">${co}</span> player prefers <b class="c">${c.san_strong}</b>
    (${pct(c.p_strong[1])}, against ${pct(c.p_weak[1])} for ${c.san_weak}).</p>
    <p class="small">Why, largest reasons first. Bars show how far each difference in the two ratings'
      weights pushes towards ${c.san_strong} (blue) or ${c.san_weak} (amber), with a 90% interval.</p>
    ${termsHTML(c, co)}`;
}

function sparkline(p) {
  const w = 92, h = 30, max = Math.max(...p, 0.05);
  const pts = p.map((v, i) => [(i / 6) * w, h - (v / max) * (h - 4) - 2]);
  const dot = (i, cls) => `<circle class="${cls}" cx="${pts[i][0]}" cy="${pts[i][1]}" r="2.8"/>`;
  return `<svg class="spark" viewBox="0 0 ${w} ${h}" role="img" aria-label="Probability from 1000 to 2200: ${p.map(pct).join(", ")}">
    <polyline points="${pts.map((q) => q.join(",")).join(" ")}"/>${dot(S.you, "dot-you")}${dot(S.coach, "dot-coach")}</svg>`;
}

function renderMoves() {
  const ol = $("moves");
  $("leg-you").textContent = `at ${SHORT[S.you]}`;
  $("leg-coach").textContent = `at ${SHORT[S.coach]}`;
  const hide = S.mode === "play";
  document.querySelector(".moves-head").hidden = hide;
  ol.hidden = hide;
  $("why").hidden = hide;
  if (hide || !S.analysis?.moves) { ol.innerHTML = ""; return; }
  const moves = S.analysis.moves.slice(0, 7);
  const max = Math.max(...moves.flatMap((m) => [m.p[S.you], m.p[S.coach]]));
  ol.innerHTML = moves.map((m) => `<li class="move" tabindex="0" data-uci="${m.uci}" aria-current="${m.uci === S.focusMove}">
      <span class="san">${m.san}</span>
      <span class="bars">
        <span class="b you" style="width:${(m.p[S.you] / max) * 100}%"></span>
        <span class="b coach" style="width:${(m.p[S.coach] / max) * 100}%"></span>
        <span class="pct">${pct(m.p[S.you])} at ${SHORT[S.you]}, ${pct(m.p[S.coach])} at ${SHORT[S.coach]}</span>
      </span>${sparkline(m.p)}</li>`).join("");
  ol.querySelectorAll(".move").forEach((li) => {
    const uci = li.dataset.uci;
    li.addEventListener("mouseenter", () => drawArrows([{ uci, kind: "ink" }]));
    li.addEventListener("mouseleave", defaultArrows);
    li.addEventListener("click", () => showWhy(uci));
    li.addEventListener("keydown", (e) => { if (e.key === "Enter") showWhy(uci); });
  });
}

async function showWhy(uci) {
  S.focusMove = uci;
  document.querySelectorAll(".move").forEach((li) => li.setAttribute("aria-current", li.dataset.uci === uci));
  const ranked = S.analysis.moves.slice().sort((a, b) => b.p[S.coach] - a.p[S.coach]);
  const vs = ranked[0].uci === uci ? ranked[1]?.uci : ranked[0].uci;
  const el = $("why");
  if (!vs) { el.innerHTML = ""; return; }
  const token = S.token;
  const w = await call("why", S.start, JSON.stringify(S.history), S.coach, uci, vs);
  if (token !== S.token) return;
  const scale = Math.max(...w.terms.map((t) => Math.max(Math.abs(t.q05), Math.abs(t.q95))), 1e-6);
  const x = (v) => 50 + (v / scale) * 50;
  el.innerHTML = `<h3>Why a ${SHORT[S.coach]} player rates ${w.san_a} ${w.total >= 0 ? "above" : "below"} ${w.san_c}</h3>
    <ol class="terms">${w.terms.map((t) => `<li class="term"><div class="bar"><span class="axis"></span>
      <span class="fill ${t.mean >= 0 ? "pos" : "neg"}" style="left:${Math.min(50, x(t.mean))}%;width:${Math.abs(x(t.mean) - 50)}%"></span>
      <span class="ci" style="left:${Math.min(x(t.q05), x(t.q95))}%;width:${Math.max(Math.abs(x(t.q95) - x(t.q05)), 0.5)}%"></span></div>
      <p><span class="feat">${t.phrase}</span>: ${w.san_a} ${fmt(t.v_a)}, ${w.san_c} ${fmt(t.v_c)}. Counts ${t.mean >= 0 ? "for" : "against"} ${w.san_a}.</p></li>`).join("")}</ol>
    <div class="actions"><button class="play-btn" id="play-focus">Play ${w.san_a}</button></div>`;
  $("play-focus").addEventListener("click", () => makeMove(uci));
}

// ---------- controls ----------
function setBands() {
  $("band-you-out").textContent = BANDS[S.you];
  $("band-coach-out").textContent = BANDS[S.coach];
}
$("band-you").addEventListener("input", (e) => { S.you = +e.target.value; setBands(); refresh(); });
$("band-coach").addEventListener("input", (e) => { S.coach = +e.target.value; setBands(); refresh(); });
$("undo").addEventListener("click", () => {
  if (!S.history.length || S.botBusy) return;
  S.history.pop();
  if (S.mode === "play" && S.history.length && S.legal && S.legal.turn === S.side) S.history.pop();
  S.feedback = null; S.selSq = null; S.focusMove = null;
  refresh();
});
$("flip").addEventListener("click", () => { S.flipped = !S.flipped; renderBoard(); defaultArrows(); });
$("reset").addEventListener("click", () => {
  S.start = START; S.history = []; S.feedback = null; S.selSq = null; S.focusMove = null;
  $("examples").value = ""; refresh();
});
$("fen-form").addEventListener("submit", (e) => {
  e.preventDefault();
  S.start = $("fen").value.trim(); S.history = []; S.selSq = null; S.focusMove = null; S.feedback = null;
  refresh().catch(() => setStatus("That FEN could not be read. Check it describes a legal position.", true));
});
function setMode(mode) {
  S.mode = mode; S.feedback = null; S.selSq = null; S.focusMove = null;
  $("tab-explore").setAttribute("aria-selected", mode === "explore");
  $("tab-play").setAttribute("aria-selected", mode === "play");
  $("explore-tools").hidden = mode !== "explore";
  $("play-tools").hidden = mode !== "play";
  if (mode === "play") { S.start = START; S.history = []; S.flipped = S.side === "b"; }
  renderMoves(); refresh();
}
$("tab-explore").addEventListener("click", () => setMode("explore"));
$("tab-play").addEventListener("click", () => setMode("play"));
$("side").addEventListener("change", (e) => { S.side = e.target.value; setMode("play"); });
$("opp").innerHTML = BANDS.map((b, i) => `<option value="${i}">${b}</option>`).join("");
$("opp").value = String(S.opp);
$("opp").addEventListener("change", (e) => { S.opp = +e.target.value; });

let EXAMPLES = [];
fetch("model/examples.json").then((r) => r.json()).then((ex) => {
  EXAMPLES = ex;
  $("examples").insertAdjacentHTML("beforeend", ex.map((e, i) =>
    `<option value="${i}">${e.phase[0].toUpperCase() + e.phase.slice(1)}, move ${e.fen.split(" ")[5]}: turns on "${e.driver}"</option>`).join(""));
});
$("examples").addEventListener("change", (e) => {
  if (e.target.value === "") return;
  const ex = EXAMPLES[+e.target.value];
  S.start = ex.fen; S.history = ex.history.slice(); S.selSq = null; S.focusMove = null;
  S.flipped = ex.fen.split(" ")[1] === "w";  // after the history move it is the other side's turn
  refresh();
});

setBands();
renderBoard();
