import { defaultPieces } from "react-chessboard";

const VALUE: Record<string, number> = { p: 1, n: 3, b: 3, r: 5, q: 9 };
const START: Record<string, number> = { p: 8, n: 2, b: 2, r: 2, q: 1 };

/** Pieces each side has captured, and the material balance (white minus black), from a FEN. */
export function material(fen: string) {
  const count: Record<"w" | "b", Record<string, number>> = { w: {}, b: {} };
  for (const ch of fen.split(" ")[0]) {
    if (!/[pnbrq]/i.test(ch)) continue;
    const side = ch === ch.toUpperCase() ? "w" : "b";
    count[side][ch.toLowerCase()] = (count[side][ch.toLowerCase()] ?? 0) + 1;
  }
  const lost = (s: "w" | "b") => Object.keys(START).flatMap((p) => Array(Math.max(0, START[p] - (count[s][p] ?? 0))).fill(p));
  const sum = (s: "w" | "b") => Object.entries(count[s]).reduce((t, [p, n]) => t + VALUE[p] * n, 0);
  return { took: { w: lost("b"), b: lost("w") }, diff: sum("w") - sum("b") };
}

type Props = { name: string; detail?: string; side: "w" | "b"; fen: string; toMove: boolean; thinking?: boolean };

/** The bar above or below the board: who plays this side, captured pieces, and whose move it is. */
export function PlayerBar({ name, detail, side, fen, toMove, thinking }: Props) {
  const { took, diff } = material(fen);
  const adv = side === "w" ? diff : -diff;
  const other = side === "w" ? "b" : "w";
  return (
    <div className={`player-bar${toMove ? " to-move" : ""}`}>
      <span className={`avatar ${side}`} aria-hidden="true">{(() => { const K = defaultPieces[`${side}K`]; return <K />; })()}</span>
      <span className="who">
        <span className="name">{name}</span>
        {detail && <span className="detail">{detail}</span>}
      </span>
      <span className={`took ${other}`} aria-label={`${took[side].length} pieces captured`}>
        {took[side].sort((a, b) => VALUE[a] - VALUE[b]).map((p, i, all) => {
          const Piece = defaultPieces[`${other}${p.toUpperCase()}`];
          return <span key={i} className={`cap${i > 0 && all[i - 1] !== p ? " gap" : ""}`}><Piece /></span>;
        })}
        {adv > 0 && <span className="adv">+{adv}</span>}
      </span>
      {thinking ? <span className="thinking"><span className="spinner" aria-hidden="true" /> thinking</span>
        : toMove ? <span className="turn">to move</span> : null}
    </div>
  );
}
