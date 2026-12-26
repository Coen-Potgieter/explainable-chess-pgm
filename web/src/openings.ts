// Opening names by position (scripts/build_openings.py, from Lichess's chess-openings, CC0).
import { useEffect, useState } from "react";

export type Opening = { eco: string; name: string };
type Table = Record<string, [string, string]>;

let loading: Promise<Table> | null = null;
const load = () =>
  (loading ??= fetch(new URL("model/openings.json", document.baseURI))
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`openings.json ${r.status}`))))
    .then((j) => j.positions as Table)
    .catch(() => ({}) as Table));

/** The table once loaded (empty until then, or if it fails to load). */
export function useOpenings(): Table {
  const [t, setT] = useState<Table>({});
  useEffect(() => { load().then(setT); }, []);
  return t;
}

const key = (fen: string) => fen.split(" ").slice(0, 3).join(" ");

/** The name of exactly this position, if it has one. */
export function openingOf(table: Table, fen: string): Opening | null {
  const v = table[key(fen)];
  return v ? { eco: v[0], name: v[1] } : null;
}

/** The latest named position at or before index i of `fens` (positions after each ply, 0 = start). */
export function openingAt(table: Table, fens: string[], i: number): (Opening & { ply: number }) | null {
  for (let k = Math.min(i, fens.length - 1); k >= 1; k--) {
    const o = openingOf(table, fens[k]);
    if (o) return { ...o, ply: k };
  }
  return null;
}
