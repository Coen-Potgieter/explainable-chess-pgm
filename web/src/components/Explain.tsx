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
/** The search's value of a move's line relative to the move's static value, in pawns. */
const pawns = (v: number) => {
  if (!Number.isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a < 0.15) return "looks about as good as at first sight";
  return `looks about ${a.toFixed(1)} pawn${a >= 1.05 ? "s" : ""} ${v < 0 ? "worse" : "better"} than at first sight`;
};

/** A bar for one term's weight: how much it pushes towards the move of its column. */
function Bar({ value, max, side }: { value: number; max: number; side: "a" | "c" }) {
  const w = Math.max(4, Math.min(100, (Math.abs(value) / (max || 1)) * 100));
  return <span className={`wbar ${side}`} aria-hidden="true"><span style={{ width: `${w}%` }} /></span>;
}

/** One reason, phrased with the move that has more of the property as the subject. In the column of
 *  the move it favours: when that move is not the subject, the property counts against the subject. */
function reason(t: Term, a: string, c: string, favoured: string, against: (m: string) => string) {
  const aMore = t.x_a > t.x_c;
  const [more, less] = aMore ? [a, c] : [c, a];
  const text = t.binary ? <><b>{more}</b> {t.phrase}; {less} does not</> : <><b>{more}</b> {t.compare} than {less}</>;
  return more === favoured ? text : <>{text}, {against(more)}</>;
}

/** Principle terms split by which move they favour: positive values favour a. */
function Reasons({ terms, a, c, heads, against, habit }: {
  terms: Term[]; a: string; c: string; heads: [string, string]; against: (m: string) => string;
  habit: (favoured: string, other: string) => string;
}) {
  if (!terms.length) return <p className="hint">No principle separates these two moves by much.</p>;
  const max = Math.max(...terms.map((t) => Math.abs(t.value)), 0.1);
  // the habit term (base rates of moving each kind of piece) goes last in its column
  const order = (list: Term[]) => [...list.filter((t) => t.feature !== "habit"), ...list.filter((t) => t.feature === "habit")];
  const forA = order(terms.filter((t) => t.value > 0)), forC = order(terms.filter((t) => t.value < 0));
  const col = (list: Term[], side: "a" | "c", head: string) => (
    <div className={`reasons ${side}`}>
      <h5>{head}</h5>
      {list.length === 0 ? <p className="hint">Nothing notable.</p> : (
        <ul>
          {list.map((t) => (
            <li key={t.feature} className={`${t.credible ? "" : "weak"}${t.feature === "habit" ? " habit" : ""}`}>
              <Bar value={t.value} max={max} side={side} />
              <span>{t.feature === "habit"
                ? <><b>Habit:</b> {side === "a" ? habit(t.piece_a!, t.piece_c!) : habit(t.piece_c!, t.piece_a!)}</>
                : reason(t, a, c, side === "a" ? a : c, against)}.{!t.credible && <span className="hedge"> Uncertain (90% interval includes zero).</span>}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
  return <div className="two reasons-pair">{col(forA, "a", heads[0])}{col(forC, "c", heads[1])}</div>;
}

function LookRows({ look, a, c, band }: { look: Look; a: string; c: string; band: number }) {
  return (
    <ul className="look">
      {look.depths.slice().reverse().map((d) => (
        <li key={d.depth}>
          <span className="share">{pct(d.share)}</span>
          <span>
            of {BANDS[band]} moves look <b>{d.depth} move{d.depth > 1 ? "s" : ""} ahead</b>
            {d.depth === 1 ? " (the opponent's replies)" : ""}. Against the most dangerous line, <b>{a}</b> {outcome(d.end_a, d.drop_a)}
            {d.line_a.length > 1 && <> (<span className="line">{d.line_a.join(" ")}</span>)</>}; <b>{c}</b> {outcome(d.end_c, d.drop_c)}
            {d.line_c.length > 1 && <> (<span className="line">{d.line_c.join(" ")}</span>)</>}.
          </span>
        </li>
      ))}
      <li><span className="share">{pct(look.share_none)}</span><span>of moves are chosen on principles alone.</span></li>
    </ul>
  );
}

export function WhyCard({ w, title }: { w: Why; title?: string }) {
  const a = w.a.san, c = w.c.san;
  return (
    <article className="card why">
      <h3>{title ?? `Why a ${BANDS[w.band]} player prefers ${a} to ${c}`}</h3>
      <p className="sub">{a} {pct1(w.a.p)} vs {c} {pct1(w.c.p)} at {BANDS[w.band]}, {w.cell}</p>
      <div className="split">
        <div><span className="k">Principles</span><span className="v">{a} {factor(w.principles)}</span></div>
        <div><span className="k">Looking ahead</span><span className="v">{a} {factor(w.lookahead)}</span></div>
      </div>
      <h4>Principles</h4>
      <p className="hint">The reasons on each side. Together they make {a} {factor(w.principles)}.</p>
      <Reasons terms={w.terms} a={a} c={c} heads={[`For ${a}`, `For ${c}`]}
               against={(m) => `which counts against ${m} at ${BANDS[w.band]}`}
               habit={(f, o) => `at ${BANDS[w.band]}, ${f} moves are more common than ${o} moves, all else equal`} />
      <h4>Looking ahead</h4>
      <LookRows look={w.look} a={a} c={c} band={w.band} />
      <p className="hint">
        "At first sight" is the model's quick judgement of the position right after the move; the lines show
        what looking ahead adds to it. Pawns are the model's own rough evaluation, not an engine's, and the
        model predicts what a player at this rating would choose, not the best move.
      </p>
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
      <p className="hint">What pulls the {strong} towards each move more than it pulls the {weak}.</p>
      <Reasons terms={x.terms!} a={a} c={c} heads={[`Towards ${a}`, `Towards ${c}`]}
               against={(m) => `which the ${strong} holds against ${m} more than the ${weak} does`}
               habit={(f, o) => `compared with the ${weak}, the ${strong} moves ${f}s more readily than ${o}s`} />
      <h4>How far each looks ahead</h4>
      <div className="two">
        <div><h5>{weak}</h5><LookRows look={x.look_weak!} a={a} c={c} band={x.weak} /></div>
        <div><h5>{strong}</h5><LookRows look={x.look_strong!} a={a} c={c} band={x.strong} /></div>
      </div>
    </article>
  );
}

export { pct, pct1 };
