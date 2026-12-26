import { useEffect, useState } from "react";
import { BANDS, type Engine, type Profile } from "../engine";

/** How each rating thinks: how often it looks ahead and how far, and how strong its bots play. */
export function Players({ engine }: { engine: Engine }) {
  const [p, setP] = useState<Profile | null>(null);
  useEffect(() => { engine.profile().then(setP).catch(() => {}); }, [engine]);
  if (!p) return <p className="working"><span className="spinner" aria-hidden="true" /> Loading…</p>;
  const cls = ["d0", "d1", "d2", "d3"];
  return (
    <div className="players">
      <h3>How far players look ahead</h3>
      <p className="sub">
        For every move, the model mixes four ways of choosing: on principles alone, or after checking the
        opponent's most dangerous replies one, two or three moves ahead. The shares are fitted to 420,000
        positions; nothing tells the model that stronger players should look further.
      </p>
      <div className="legend">
        {p.depth_labels.map((l, i) => <span key={l}><span className={`swatch ${cls[i]}`} />{l}</span>)}
      </div>
      <ul className="stack-bars">
        {p.shares.map((row, b) => (
          <li key={b}>
            <span className="lbl">{BANDS[b]}</span>
            <span className="stack" role="img" aria-label={row.map((s, i) => `${p.depth_labels[i]} ${Math.round(s * 100)}%`).join(", ")}>
              {row.map((s, i) => (
                <span key={i} className={cls[i]} style={{ width: `${s * 100}%` }} title={`${p.depth_labels[i]}: ${Math.round(s * 100)}%`}>
                  {s >= 0.08 ? `${Math.round(s * 100)}%` : ""}
                </span>
              ))}
            </span>
          </li>
        ))}
      </ul>

      <h3>How strong the opponents play</h3>
      <p className="sub">
        Lichess rapid ratings from 3,540 games against Maia's rated bots (anchors 1533–1727) and three
        fixed-depth historical engines. Imitating a rating is not the same as playing at it: the bots play
        their likely moves every time.
      </p>
      <table className="elo">
        <thead><tr><th>Imitates</th><th>Human-like (top 3)</th><th>Most likely move</th><th>Full sampling</th></tr></thead>
        <tbody>
          {BANDS.map((b, i) => (
            <tr key={b}>
              <td>{b}–{b + 199}</td>
              {["top-3", "top move", "sampling"].map((m) => <td key={m}>{p.elo[m]?.[i]?.toFixed(0) ?? "—"}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
