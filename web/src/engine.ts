// Client for the model worker: promise-based calls into src/ecp/web_v3.py, one at a time.

export type MoveInfo = { uci: string; san: string; p: number; p0: number; drop: number[] };
export type BandAnalysis = { moves: MoveInfo[]; n_moves: number };
export type Analysis = { status: string; cell: string; bands: Record<string, BandAnalysis> };
export type Term = {
  feature: string; phrase: string; compare: string; binary: boolean; value: number; lo: number; hi: number; credible: boolean;
  x_a: number; x_c: number; dw: number; piece_a?: string; piece_c?: string; // piece_*: only for feature "habit"
};
export type DepthLook = { depth: number; share: number; drop_a: number; drop_c: number; line_a: string[]; line_c: string[]; end_a: string | null; end_c: string | null };
export type Look = { share_none: number; depths: DepthLook[] };
export type Why = {
  band: number; a: MoveInfo; c: MoveInfo; log_odds: number; principles: number; lookahead: number;
  terms: Term[]; look: Look; cell: string;
};
export type Contrast = {
  weak: number; strong: number; agree: boolean; top_weak: MoveInfo; top_strong: MoveInfo;
  p_a?: number[]; p_c?: number[]; log_odds?: number[]; principles?: number; lookahead?: number;
  terms?: Term[]; look_weak?: Look; look_strong?: Look;
};
export type Book = { games: number; share: number } | null;
export type Review = {
  played: MoveInfo; p_ref: number; rank_ref: number; top_ref: MoveInfo; p_mover_top: number;
  book_mover: Book; book_ref: Book; why: Why | null;
};
export type Profile = {
  labels: string[]; depth_labels: string[]; shares: number[][]; beta: number[]; tau: number[];
  elo: Record<string, number[]>;
};

export class Superseded extends Error {
  constructor() { super("superseded"); }
}

type Pending = { resolve: (v: unknown) => void; reject: (e: Error) => void };

export class Engine {
  private worker: Worker;
  private next = 0;
  private pending = new Map<number, Pending>();
  onStatus: (s: string, extra?: Record<string, unknown>) => void = () => {};

  constructor() {
    this.worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = ({ data }) => {
      if (data.status) {
        this.onStatus(data.status, data);
        return;
      }
      const p = this.pending.get(data.id);
      if (!p) return;
      this.pending.delete(data.id);
      if (data.superseded) p.reject(new Superseded());
      else if (data.error) p.reject(new Error(data.error));
      else p.resolve(data.result);
    };
    this.worker.postMessage({ type: "init", base: document.baseURI });
  }

  /** Calls fn in the worker. With a channel, a later call on the same channel replaces this one if
   *  it has not started yet; the replaced call rejects with Superseded. */
  call<T>(fn: string, args: unknown[], channel?: string): Promise<T> {
    const id = this.next++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
      this.worker.postMessage({ id, fn, args, channel });
    });
  }

  analyse(fen: string, history: string[], bands: number[]) {
    return this.call<Analysis>("analyse", [fen, JSON.stringify(history), JSON.stringify(bands)], "explore");
  }
  why(fen: string, history: string[], band: number, a: string, c: string) {
    return this.call<Why>("why", [fen, JSON.stringify(history), band, a, c], "why");
  }
  contrast(fen: string, history: string[], weak: number, strong: number) {
    return this.call<Contrast>("contrast", [fen, JSON.stringify(history), weak, strong], "explore");
  }
  botMove(fen: string, history: string[], band: number, mode: string, seed: number) {
    return this.call<MoveInfo>("bot_move", [fen, JSON.stringify(history), band, mode, seed]);
  }
  review(fen: string, history: string[], played: string, mover: number, ref: number, channel?: string) {
    return this.call<Review>("review", [fen, JSON.stringify(history), played, mover, ref], channel);
  }
  profile() {
    return this.call<Profile>("profile", []);
  }
}

export const BANDS = [1000, 1200, 1400, 1600, 1800, 2000, 2200];
export const bandLabel = (b: number) => `${BANDS[b]}`;

let shared: Engine | null = null;
/** One worker per page (React's StrictMode would otherwise start two in development). */
export const getEngine = () => (shared ??= new Engine());
