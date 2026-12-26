import { useEffect, useRef, useState } from "react";
import type { Arrow } from "react-chessboard";
import { BANDS, Superseded, type Analysis, type Contrast, type Engine, type Why } from "../engine";
import { ContrastCard, WhyCard, pct } from "./Explain";

type Props = {
  engine: Engine; start: string; history: string[]; fen: string; over: boolean; result: string | null; turn: string;
  onArrows: (a: Arrow[]) => void; onLoadFen: (fen: string) => void; onPlay: (uci: string) => void; popLoaded: boolean | null;
};

export const WEAK_COLOR = "rgba(201, 138, 26, 0.85)";
export const STRONG_COLOR = "rgba(47, 93, 138, 0.85)";
export const BOTH_COLOR = "rgba(28, 36, 36, 0.7)";
const arrow = (uci: string, color: string): Arrow => ({ startSquare: uci.slice(0, 2), endSquare: uci.slice(2, 4), color });

export function BandSelect({ id, label, value, onChange, swatch }: { id: string; label: string; value: number; onChange: (b: number) => void; swatch?: string }) {
  return (
    <label className="band-select" htmlFor={id}>
      <span>{swatch && <span className={`swatch ${swatch}`} />}{label}</span>
      <select id={id} value={value} onChange={(e) => onChange(Number(e.target.value))}>
        {BANDS.map((b, i) => <option key={b} value={i}>{b}–{b + 199}</option>)}
      </select>
    </label>
  );
}

/** Explore: compare two ratings on the current position; click a move for its explanation. */
export function Explore({ engine, start, history, fen, over, result, turn, onArrows, onLoadFen, onPlay, popLoaded }: Props) {
  const [weak, setWeak] = useState(1);
  const [strong, setStrong] = useState(5);
  const [an, setAn] = useState<Analysis | null>(null);
  const [con, setCon] = useState<Contrast | null>(null);
  const [why, setWhy] = useState<Why | null>(null);
  const [busy, setBusy] = useState(false);
  const [shownKey, setShownKey] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [fenInput, setFenInput] = useState("");
  const [base, setBase] = useState<Arrow[]>([]);
  const whyRef = useRef<HTMLDivElement>(null);
  useEffect(() => { onArrows(base); }, [base, onArrows]);
  useEffect(() => { if (why) whyRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }); }, [why]);
  const key = `${fen}|${history.length}|${weak}|${strong}`;

  useEffect(() => {
    let live = true;
    setWhy(null);
    setErr(null);
    setBase([]);
    whyRef.current?.closest(".side-body")?.scrollTo({ top: 0 });
    if (over) { setAn(null); setCon(null); setBase([]); return; }
    setBusy(true);
    (async () => {
      try {
        const a = await engine.analyse(start, history, [weak, strong]);
        if (!live) return;
        setAn(a);
        const c = await engine.contrast(start, history, weak, strong);
        if (!live) return;
        setCon(c);
        setShownKey(key);
        const tw = c.top_weak.uci, ts = c.top_strong.uci;
        setBase(tw === ts ? [arrow(tw, BOTH_COLOR)] : [arrow(tw, WEAK_COLOR), arrow(ts, STRONG_COLOR)]);
      } catch (e) {
        if (live && !(e instanceof Superseded)) setErr(String(e));
      } finally {
        if (live) setBusy(false);
      }
    })();
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const explain = async (band: number, uci: string) => {
    if (!an) return;
    const list = an.bands[String(band)].moves;
    const other = list[0].uci === uci ? list[1]?.uci : list[0].uci;
    if (!other) return;
    setWhy(null);
    setBusy(true);
    try { setWhy(await engine.why(start, history, band, uci, other)); } catch (e) { if (!(e instanceof Superseded)) setErr(String(e)); } finally { setBusy(false); }
  };

  const rows = (() => {
    if (!an) return [];
    const w = an.bands[String(weak)]?.moves ?? [], s = an.bands[String(strong)]?.moves ?? [];
    const by = new Map<string, { san: string; uci: string; pw?: number; ps?: number }>();
    for (const m of w) by.set(m.uci, { san: m.san, uci: m.uci, pw: m.p });
    for (const m of s) by.set(m.uci, { ...(by.get(m.uci) ?? { san: m.san, uci: m.uci }), ps: m.p });
    return [...by.values()].sort((x, y) => Math.max(y.pw ?? 0, y.ps ?? 0) - Math.max(x.pw ?? 0, x.ps ?? 0)).slice(0, 10);
  })();

  return (
    <div className="explore">
      <div className="controls">
        <BandSelect id="weak" label="Rating" swatch="weak" value={weak} onChange={setWeak} />
        <span className="vs">compared with</span>
        <BandSelect id="strong" label="Stronger rating" swatch="strong" value={strong} onChange={setStrong} />
      </div>
      {popLoaded === false && <p className="note">Opening popularity could not be loaded, so opening moves are explained without it.</p>}
      {over && (
        <p className="banner"><b>{result === "checkmate" ? `Checkmate. ${turn === "w" ? "Black" : "White"} wins.` : result === "stalemate" ? "Stalemate. It's a draw." : "It's a draw."}</b>
          <span className="sub">Step back with ◀ to explore an earlier position, or reset the board.</span></p>
      )}
      {err && <p className="error">The model failed on this position: {err}</p>}
      {busy && <p className="working"><span className="spinner" aria-hidden="true" /> Thinking (each rating looks up to three moves ahead)…</p>}
      <div className={shownKey === key ? "" : "stale"} aria-busy={shownKey !== key}>
      {con && <ContrastCard x={con} />}
      {rows.length > 0 && (
        <table className="moves" onMouseLeave={() => onArrows(base)}>
          <caption>Most likely moves. Click a bar to see why, or a move to play it.</caption>
          <thead>
            <tr><th>Move</th><th><span className="swatch weak" />{BANDS[weak]}</th><th><span className="swatch strong" />{BANDS[strong]}</th></tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.uci} onMouseEnter={() => onArrows([...base, arrow(r.uci, "rgba(28, 36, 36, 0.35)")])}>
                <td className="san"><button className="san-btn" onClick={() => onPlay(r.uci)} title={`Play ${r.san}`}>{r.san}</button></td>
                <td><button className="pbar" onClick={() => explain(weak, r.uci)} aria-label={`Why ${r.san} at ${BANDS[weak]}`}>
                  <span className="fill weak" style={{ width: `${(r.pw ?? 0) * 100}%` }} /><span className="num">{r.pw !== undefined ? pct(r.pw) : "<1%"}</span>
                </button></td>
                <td><button className="pbar" onClick={() => explain(strong, r.uci)} aria-label={`Why ${r.san} at ${BANDS[strong]}`}>
                  <span className="fill strong" style={{ width: `${(r.ps ?? 0) * 100}%` }} /><span className="num">{r.ps !== undefined ? pct(r.ps) : "<1%"}</span>
                </button></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <div ref={whyRef}>{why && <WhyCard w={why} />}</div>
      </div>
      <form className="fen-form" onSubmit={(e) => { e.preventDefault(); if (fenInput.trim()) onLoadFen(fenInput.trim()); }}>
        <label htmlFor="fen">Set up a position (FEN)</label>
        <div className="fen-row">
          <input id="fen" value={fenInput} onChange={(e) => setFenInput(e.target.value)} spellCheck={false} autoComplete="off" placeholder="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" />
          <button type="submit">Load</button>
        </div>
        <p className="hint">Positions set up from a FEN have no game history, so opening popularity is not used.</p>
      </form>
    </div>
  );
}
