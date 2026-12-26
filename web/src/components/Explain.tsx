import type { Contrast, Look, Term, Why } from "../engine";
import { BANDS } from "../engine";

const pct = (p: number) => (p >= 0.995 ? "99%" : p < 0.005 ? "<1%" : `${Math.round(p * 100)}%`);
/** One decimal below 20%, so close moves don't both read "16%". */
const pct1 = (p: number) => (p < 0.2 && p >= 0.001 ? `${(p * 100).toFixed(1)}%` : pct(p));
const times = (f: number) => (f >= 10 ? f.toFixed(0) : f.toFixed(1));
const factor = (lo: number) => {
  if (Math.abs(lo) < 0.05) return "about as likely";
  const f = Math.exp(lo);
  return f >= 1 ? `${times(f)}× more likely` : `${times(1 / f)}× less likely`;
};
const outcome = (end: string | null, v: number) => (end === "mate" ? "delivers checkmate" : end === "draw" ? "ends the game in a draw" : pawns(v));
const pawns = (v: number) => {
  if (!Number.isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a < 0.15) return "holds its value";
  return `${v < 0 ? "loses" : "gains"} about ${a.toFixed(1)} pawn${a >= 1.05 ? "s" : ""}`;
};

/** A signed bar for one term; positive favours the first move. */
function Bar({ value, max }: { value: number; max: number }) {
  const w = Math.min(50, (Math.abs(value) / (max || 1)) * 50);
  return (
    <span className="bar" aria-hidden="true">
      <span className={value >= 0 ? "pos" : "neg"} style={{ width: `${w}%`, [value >= 0 ? "left" : "right"]: "50%" }} />
    </span>
  );
}

function TermRow({ t, a, c, max, who }: { t: Term; a: string; c: string; max: number; who?: string }) {
  const aMore = t.x_a > t.x_c;
  const [more, less] = aMore ? [a, c] : [c, a];
  const [hi, lo] = aMore ? [t.x_a, t.x_c] : [t.x_c, t.x_a];
  const vals = !t.binary && !t.feature.includes("pop_") ? ` (${fmt(hi)} vs ${fmt(lo)})` : "";
  const feel = who ? (t.dw > 0 ? `a ${who} likes this more` : `a ${who} likes this less`) : t.dw > 0 ? "players like this" : "players avoid this";
  return (
    <li className={t.credible ? "" : "weak"}>
      <Bar value={t.value} max={max} />
      <span className="term">
        {t.binary ? <><b>{more}</b> {t.phrase}; {less} does not</> : <><b>{more}</b> {t.compare} than {less}{vals}</>}
        <span className="feel">; {feel}.</span>
        {!t.credible && <span className="hedge"> Uncertain: the 90% interval includes zero.</span>}
      </span>
    </li>
  );
}
const fmt = (x: number) => (Math.abs(x) >= 10 ? x.toFixed(0) : x.toFixed(2).replace(/\.?0+$/, ""));

function LookRows({ look, a, c, band }: { look: Look; a: string; c: string; band: number }) {
  return (
    <ul className="look">
      {look.depths.slice().reverse().map((d) => (
        <li key={d.depth}>
          <span className="share">{pct(d.share)}</span>
          <span>
            of {BANDS[band]} moves look <b>{d.depth} move{d.depth > 1 ? "s" : ""} ahead</b>.
            There, <b>{a}</b> {outcome(d.end_a, d.drop_a)}{!d.end_a && " against the most dangerous reply"}
            {d.line_a.length > 1 && <> (<span className="line">{d.line_a.join(" ")}</span>)</>}; <b>{c}</b> {outcome(d.end_c, d.drop_c)}
            {d.line_c.length > 1 && <> (<span className="line">{d.line_c.join(" ")}</span>)</>}.
          </span>
        </li>
      ))}
      <li><span className="share">{pct(look.share_none)}</span><span>of moves are chosen on principles alone.</span></li>
    </ul>
  );
}

export function WhyCard({ w }: { w: Why }) {
  const a = w.a.san, c = w.c.san;
  const max = Math.max(...w.terms.map((t) => Math.abs(t.value)), 0.1);
  return (
    <article className="card why">
      <h3>
        Why a {BANDS[w.band]} player prefers {a} to {c}
      </h3>
      <p className="sub">
        {a} {pct1(w.a.p)} vs {c} {pct1(w.c.p)}, {w.cell}
      </p>
      <div className="split">
        <div><span className="k">Principles</span><span className="v">{a} {factor(w.principles)}</span></div>
        <div><span className="k">Looking ahead</span><span className="v">{a} {factor(w.lookahead)}</span></div>
      </div>
      <h4>Principles</h4>
      <ul className="terms">{w.terms.map((t) => <TermRow key={t.feature} t={t} a={a} c={c} max={max} />)}</ul>
      <h4>Looking ahead</h4>
      <LookRows look={w.look} a={a} c={c} band={w.band} />
    </article>
  );
}

export function ContrastCard({ x }: { x: Contrast }) {
  const weak = BANDS[x.weak], strong = BANDS[x.strong];
  if (x.agree) {
    return (
      <article className="card contrast">
        <h3>A {weak} and a {strong} player agree here</h3>
        <p className="sub">Both most likely play <b>{x.top_strong.san}</b> ({pct(x.top_weak.p)} and {pct(x.top_strong.p)}).</p>
      </article>
    );
  }
  const a = x.top_strong.san, c = x.top_weak.san;
  const max = Math.max(...(x.terms ?? []).map((t) => Math.abs(t.value)), 0.1);
  return (
    <article className="card contrast">
      <h3>A {weak} plays {c}; a {strong} prefers {a}</h3>
      <p className="sub">
        {a}: {pct(x.p_a![0])} at {weak}, {pct(x.p_a![1])} at {strong}. {c}: {pct(x.p_c![0])} at {weak}, {pct(x.p_c![1])} at {strong}.
      </p>
      <div className="split">
        <div><span className="k">From weighing principles differently</span><span className="v">{a} {factor(x.principles!)}</span></div>
        <div><span className="k">From looking ahead differently</span><span className="v">{a} {factor(x.lookahead!)}</span></div>
      </div>
      <h4>Principles the {strong} weighs differently</h4>
      <ul className="terms">{x.terms!.map((t) => <TermRow key={t.feature} t={t} a={a} c={c} max={max} who={String(strong)} />)}</ul>
      <h4>How far each looks ahead</h4>
      <div className="two">
        <div><h5>{weak}</h5><LookRows look={x.look_weak!} a={a} c={c} band={x.weak} /></div>
        <div><h5>{strong}</h5><LookRows look={x.look_strong!} a={a} c={c} band={x.strong} /></div>
      </div>
    </article>
  );
}

export { pct, pct1 };
