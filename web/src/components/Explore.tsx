import { useEffect, useState } from "react";
import type { Arrow } from "react-chessboard";
import { BANDS, type Analysis, type Contrast, type Engine, type Why } from "../engine";
import { ContrastCard, WhyCard, pct } from "./Explain";

type Props = {
  engine: Engine; start: string; history: string[]; fen: string; over: boolean;
  onArrows: (a: Arrow[]) => void; onLoadFen: (fen: string) => void; popLoaded: boolean | null;
};

export const WEAK_COLOR = "rgba(201, 138, 26, 0.85)";
export const STRONG_COLOR = "rgba(47, 93, 138, 0.85)";

export function BandSelect({ id, label, value, onChange }: { id: string; label: string; value: number; onChange: (b: number) => void }) {
  return (
    <label className="band-select" htmlFor={id}>
      <span>{label}</span>
      <select id={id} value={value} onChange={(e) => onChange(Number(e.target.value))}>
        {BANDS.map((b, i) => <option key={b} value={i}>{b}–{b + 199}</option>)}
      </select>
    </label>
  );
}

/** Explore: compare two ratings on the current position; click a move for its explanation. */
export function Explore({ engine, start, history, fen, over, onArrows, onLoadFen }: Props) {
  const [weak, setWeak] = useState(1);
  const [strong, setStrong] = useState(5);
  const [an, setAn] = useState<Analysis | null>(null);
  const [con, setCon] = useState<Contrast | null>(null);
  const [why, setWhy] = useState<Why | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [fenInput, setFenInput] = useState("");
  const key = `${fen}|${history.length}|${weak}|${strong}`;

  useEffect(() => {
    let live = true;
    setWhy(null);
    setErr(null);
    if (over) { setAn(null); setCon(null); onArrows([]); return; }
    setBusy(true);
    (async () => {
      try {
        const a = await engine.analyse(start, history, [weak, strong]);
        if (!live) return;
        setAn(a);
        const c = await engine.contrast(start, history, weak, strong);
        if (!live) return;
        setCon(c);
        const arrows: Arrow[] = [];
        const tw = c.top_weak.uci, ts = c.top_strong.uci;
        arrows.push({ startSquare: tw.slice(0, 2), endSquare: tw.slice(2, 4), color: WEAK_COLOR });
        if (ts !== tw) arrows.push({ startSquare: ts.slice(0, 2), endSquare: ts.slice(2, 4), color: STRONG_COLOR });
        onArrows(arrows);
      } catch (e) {
        if (live) setErr(String(e));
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
    try { setWhy(await engine.why(start, history, band, uci, other)); } catch (e) { setErr(String(e)); } finally { setBusy(false); }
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
        <BandSelect id="weak" label="Rating" value={weak} onChange={setWeak} />
        <span className="vs">compared with</span>
        <BandSelect id="strong" label="Stronger rating" value={strong} onChange={setStrong} />
      </div>
      {over && <p className="note">The game is over in this position.</p>}
      {err && <p className="error">Something went wrong: {err}</p>}
      {busy && <p className="working"><span className="spinner" aria-hidden="true" /> Thinking (each rating looks up to three moves ahead)…</p>}
      {con && <ContrastCard x={con} />}
      {rows.length > 0 && (
        <table className="moves">
          <caption>Most likely moves. Click a move to see why.</caption>
          <thead>
            <tr><th>Move</th><th><span className="swatch weak" />{BANDS[weak]}</th><th><span className="swatch strong" />{BANDS[strong]}</th></tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.uci}>
                <td className="san">{r.san}</td>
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
      {why && <WhyCard w={why} />}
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
