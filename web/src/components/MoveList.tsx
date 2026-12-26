import { useEffect, useRef } from "react";

type Props = { sans: string[]; ply: number; startFen: string; onSelect: (ply: number) => void };

/** Numbered move list; click a move to view the position after it. */
export function MoveList({ sans, ply, startFen, onSelect }: Props) {
  const ref = useRef<HTMLOListElement>(null);
  const blackFirst = startFen.split(" ")[1] === "b";
  const firstNo = Number(startFen.split(" ")[5] || 1);
  useEffect(() => {
    ref.current?.querySelector(".cur")?.scrollIntoView({ block: "nearest" });
  }, [ply]);
  const rows: { no: number; w?: number; b?: number }[] = [];
  sans.forEach((_, i) => {
    const idx = i + (blackFirst ? 1 : 0);
    const no = firstNo + Math.floor(idx / 2);
    if (idx % 2 === 0) rows.push({ no, w: i });
    else if (rows.length && rows[rows.length - 1].no === no) rows[rows.length - 1].b = i;
    else rows.push({ no, b: i });
  });
  const cell = (i?: number) =>
    i === undefined ? <span className="mv empty">…</span> : (
      <button className={`mv${i + 1 === ply ? " cur" : ""}`} onClick={() => onSelect(i + 1)}>{sans[i]}</button>
    );
  return (
    <ol className="movelist" ref={ref} aria-label="Moves">
      {rows.length === 0 && <li className="empty-list">Make a move on the board.</li>}
      {rows.map((r) => (
        <li key={r.no}><span className="no">{r.no}.</span>{cell(r.w)}{cell(r.b)}</li>
      ))}
    </ol>
  );
}
