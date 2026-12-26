import { useEffect, useRef, useState } from "react";
import type { Arrow } from "react-chessboard";
import { BANDS, Superseded, type Book, type Engine, type Profile, type Review } from "../engine";
import type { Game } from "../App";
import type { Opening } from "../openings";
import { WhyCard, pct } from "./Explain";

export type Side = "w" | "b";
export type PlaySettings = {
  side: Side | "random"; bot: number; mode: "top3" | "top" | "sample"; you: number; coach: number;
  running: boolean; userSide: Side; showCoachArrow: boolean;
};

type Props = {
  engine: Engine; settings: PlaySettings; setSettings: (s: PlaySettings) => void; game: Game;
  view: { fen: string; turn: string; over: boolean; result: string | null };
  ended: string | null; profile: Profile | null; paused: boolean;
  onBotMove: (uci: string) => void; onStart: (side: Side) => void; onThinking: (t: boolean) => void;
  onArrows: (a: Arrow[]) => void; openingAfter: (ply: number) => Opening | null;
};

export const MODES: { key: PlaySettings["mode"]; label: string; elo: string; text: string }[] = [
  { key: "top3", label: "Human-like", elo: "top-3", text: "Picks among its three most likely moves, in proportion to how likely they are." },
  { key: "top", label: "Most likely", elo: "top move", text: "Always plays its single most likely move. The steadiest opponent." },
  { key: "sample", label: "Full sampling", elo: "sampling", text: "Samples from every legal move, so it sometimes blunders like a human would." },
];
export const COACH_COLOR = "rgba(63, 138, 90, 0.85)";

const sideOf = (start: string, i: number): Side => ((i % 2 === 0) === (start.split(" ")[1] === "w") ? "w" : "b");

/** The latest move (as a 1-based ply) by `side` at or before ply p, or 0. */
function lastBy(start: string, p: number, side: Side) {
  for (let i = p - 1; i >= 0; i--) if (sideOf(start, i) === side) return i + 1;
  return 0;
}

/** "A book move: 92% of 1400 players chose it here (3,412 games)." */
function BookLine({ san, books, why, opening }: { san: string; books: [string, Book][]; why: Review["why"]; opening: Opening | null }) {
  const parts = books.filter(([, b]) => b && b.games >= 5) as [string, NonNullable<Book>][];
  if (!parts.length && !opening) return null;
  const main = parts.some(([, b]) => b.share >= 0.25);
  return (
    <p className="book">
      <span className="tag">{main || opening ? "Book move" : "Known line"}</span>
      {opening && <> {san} reaches the <b>{opening.name}</b> ({opening.eco}).</>}
      {" "}{parts.map(([who, b], i) => (
        <span key={who}>{i > 0 && "; "}{pct(b.share)} of {who} players chose {san} here ({b.games.toLocaleString()} games)</span>
      ))}{parts.length > 0 && "."}
      {parts.length > 0 && why?.terms[0]?.feature === "m_pop_band" && " Popularity in this opening is the biggest single reason in the explanation below."}
    </p>
  );
}

/** Play against the model at a chosen rating, with a coach commenting on your moves. */
export function Play({ engine, settings, setSettings, game, view, ended, profile, paused, onBotMove, onStart, onThinking, onArrows, openingAfter }: Props) {
  const [, setTick] = useState(0);
  const cache = useRef(new Map<string, Review>());
  const [err, setErr] = useState<string | null>(null);
  const seed = useRef(Math.floor(Math.random() * 1e9));
  const set = (p: Partial<PlaySettings>) => setSettings({ ...settings, ...p });
  const mode = MODES.find((m) => m.key === settings.mode)!;
  const eloOf = (b: number) => profile?.elo?.[mode.elo]?.[b];
  const botSide: Side = settings.userSide === "w" ? "b" : "w";

  // the bot moves when it is its turn at the end of the game
  const atEnd = game.ply === game.moves.length;
  useEffect(() => {
    if (!settings.running || paused || ended || !atEnd || view.over || view.turn === settings.userSide) return;
    let live = true;
    onThinking(true);
    const hist = game.moves.slice(0, game.ply);
    engine.botMove(game.start, hist, settings.bot, settings.mode, seed.current + hist.length)
      .then((m) => { if (live) onBotMove(m.uci); })
      .catch((e) => live && setErr(String(e)))
      .finally(() => { if (live) onThinking(false); });
    return () => { live = false; onThinking(false); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings.running, paused, ended, game.ply, game.moves.length, view.turn, view.over]);

  // Reviews of the latest move by you and by the bot at the viewed ply, cached per move so stepping
  // through the game is instant.
  const userPly = settings.running ? lastBy(game.start, game.ply, settings.userSide) : 0;
  const botPly = settings.running ? lastBy(game.start, game.ply, botSide) : 0;
  const keyOf = (ply: number, mover: number, ref: number) => `${game.start}|${game.moves.slice(0, ply).join(" ")}|${mover}|${ref}`;
  const userKey = userPly ? keyOf(userPly, settings.you, settings.coach) : "";
  const botKey = botPly ? keyOf(botPly, settings.bot, settings.bot) : "";
  const userReview = userKey ? cache.current.get(userKey) : undefined;
  const botReview = botKey ? cache.current.get(botKey) : undefined;

  const fetchReview = (key: string, ply: number, mover: number, ref: number, channel: string) => {
    if (!key || cache.current.has(key)) return () => {};
    let live = true;
    engine.review(game.start, game.moves.slice(0, ply - 1), game.moves[ply - 1], mover, ref, channel)
      .then((r) => { cache.current.set(key, r); if (live) setTick((t) => t + 1); })
      .catch((e) => { if (!(e instanceof Superseded) && live) setErr(String(e)); });
    return () => { live = false; };
  };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => fetchReview(userKey, userPly, settings.you, settings.coach, "review-you"), [userKey]);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => fetchReview(botKey, botPly, settings.bot, settings.bot, "review-bot"), [botKey]);

  // the coach's move as an arrow on the board (optional)
  useEffect(() => {
    const r = userReview;
    onArrows(settings.running && settings.showCoachArrow && r && r.rank_ref > 1
      ? [{ startSquare: r.top_ref.uci.slice(0, 2), endSquare: r.top_ref.uci.slice(2, 4), color: COACH_COLOR }] : []);
  }, [userReview, settings.running, settings.showCoachArrow, onArrows]);
  useEffect(() => () => onArrows([]), [onArrows]);

  const start = () => {
    const side: Side = settings.side === "random" ? (Math.random() < 0.5 ? "w" : "b") : settings.side;
    seed.current = Math.floor(Math.random() * 1e9);
    setErr(null);
    setSettings({ ...settings, running: true, userSide: side });
    onStart(side);
  };

  if (!settings.running) {
    return (
      <div className="play-setup">
        <section>
          <h3 className="sec">Opponent</h3>
          <p className="sub">Pick the Lichess rating the bot imitates. Below each is the rating it actually plays at.</p>
          <div className="bot-grid" role="radiogroup" aria-label="Opponent rating">
            {BANDS.map((b, i) => (
              <button key={b} role="radio" aria-checked={settings.bot === i} className={`bot-chip${settings.bot === i ? " on" : ""}`} onClick={() => set({ bot: i })}>
                <span className="r">{b}</span>
                <span className="e">≈{eloOf(i)?.toFixed(0) ?? "…"}</span>
              </button>
            ))}
          </div>
        </section>

        <section>
          <h3 className="sec">Style</h3>
          <div className="seg" role="radiogroup" aria-label="Opponent style">
            {MODES.map((m) => (
              <button key={m.key} role="radio" aria-checked={settings.mode === m.key} className={settings.mode === m.key ? "on" : ""} onClick={() => set({ mode: m.key })}>
                {m.label}
              </button>
            ))}
          </div>
          <p className="sub mode-text">{mode.text}</p>
        </section>

        <section>
          <h3 className="sec">You play</h3>
          <div className="seg" role="radiogroup" aria-label="Your colour">
            {([["w", "White"], ["random", "Random"], ["b", "Black"]] as const).map(([k, l]) => (
              <button key={k} role="radio" aria-checked={settings.side === k} className={settings.side === k ? "on" : ""} onClick={() => set({ side: k })}>
                <span className={`side-dot ${k}`} aria-hidden="true" />{l}
              </button>
            ))}
          </div>
        </section>

        <section className="coach-set">
          <h3 className="sec">Coach</h3>
          <p className="sub">After each of your moves, the coach compares it with what players at your rating and at its rating play.</p>
          <div className="row">
            <label>Your rating
              <select value={settings.you} onChange={(e) => set({ you: Number(e.target.value) })}>
                {BANDS.map((b, i) => <option key={b} value={i}>{b}–{b + 199}</option>)}
              </select>
            </label>
            <label>Coach rating
              <select value={settings.coach} onChange={(e) => set({ coach: Number(e.target.value) })}>
                {BANDS.map((b, i) => <option key={b} value={i}>{b}–{b + 199}</option>)}
              </select>
            </label>
          </div>
        </section>

        <button className="primary big" onClick={start}>Play</button>
        <p className="hint">
          The bot never tires or runs short of time, so it plays stronger than the players it imitates. Its
          rating (≈) is Lichess rapid, measured in 3,540 games against Maia and other rated bots.
        </p>
      </div>
    );
  }

  const over = ended ?? (view.result ? resultText(view.result, view.turn, settings.userSide) : null);
  const you = `${BANDS[settings.you]}`, coach = `${BANDS[settings.coach]}`, bot = `${BANDS[settings.bot]}`;
  return (
    <div className="play-live">
      {over && (
        <div className="banner" role="status">
          <b>{over}</b>
          <div className="banner-actions">
            <button className="primary" onClick={start}>Play again</button>
            <button onClick={() => set({ running: false })}>Change opponent</button>
          </div>
        </div>
      )}
      {err && <p className="error">Something went wrong: {err}</p>}
      {!over && (
        <p className="turn-line">
          {paused ? "The game is paused while you explore a side line."
            : !atEnd ? "You are looking at an earlier move. Press ⏭ to return to the game."
            : game.ply === 0 && view.turn === settings.userSide ? "You have White. Make your first move."
            : view.turn === settings.userSide ? "Your move."
            : <><span className="spinner" aria-hidden="true" /> The bot is thinking…</>}
        </p>
      )}

      {userPly > 0 && (
        <section className="review">
          <h3 className="sec">Your move</h3>
          {!userReview ? <p className="working"><span className="spinner" aria-hidden="true" /> The coach is looking at your move…</p> : (() => {
            const r = userReview, top = r.rank_ref === 1;
            return (
              <>
                <div className="cmp">
                  <div className={`mvbox you ${top ? "good" : r.rank_ref <= 3 ? "ok" : "meh"}`}>
                    <span className="k">You played</span>
                    <span className="san">{r.played.san}</span>
                    <span className="stat">{pct(r.played.p)} of {you} players, {pct(r.p_ref)} of {coach} players</span>
                  </div>
                  {top ? (
                    <div className="mvbox ref good">
                      <span className="k">Coach ({coach})</span>
                      <span className="san">Top choice</span>
                      <span className="stat">the move a {coach} most likely plays</span>
                    </div>
                  ) : (
                    <div className="mvbox ref">
                      <span className="k">A {coach} would play</span>
                      <span className="san">{r.top_ref.san}</span>
                      <span className="stat">{pct(r.top_ref.p)} of {coach} players, {pct(r.p_mover_top)} of {you} players</span>
                    </div>
                  )}
                </div>
                <BookLine san={r.played.san} why={r.why} opening={openingAfter(userPly)} books={[[you, r.book_mover], ...(settings.you !== settings.coach ? [[coach, r.book_ref] as [string, Book]] : [])]} />
                {!top && (
                  <label className="toggle">
                    <input type="checkbox" checked={settings.showCoachArrow} onChange={(e) => set({ showCoachArrow: e.target.checked })} />
                    Show the {coach}'s move on the board
                  </label>
                )}
                {r.why && (
                  <details className="why-more" open={!top}>
                    <summary>{top ? `Why ${r.played.san} rather than ${r.why.c.san}?` : `Why a ${coach} prefers ${r.top_ref.san}`}</summary>
                    <WhyCard w={r.why} />
                  </details>
                )}
              </>
            );
          })()}
        </section>
      )}

      {botPly > 0 && (
        <section className="review">
          <h3 className="sec">The bot's move</h3>
          {!botReview ? <p className="working"><span className="spinner" aria-hidden="true" /> Looking at the bot's move…</p> : (() => {
            const r = botReview, top = r.rank_ref === 1;
            return (
              <>
                <div className="cmp">
                  <div className="mvbox bot">
                    <span className="k">Bot ({bot}) played</span>
                    <span className="san">{r.played.san}</span>
                    <span className="stat">{pct(r.played.p)} of {bot} players; {top ? "their most likely move" : `their #${r.rank_ref} choice after ${r.top_ref.san} (${pct(r.top_ref.p)})`}</span>
                  </div>
                </div>
                <BookLine san={r.played.san} why={r.why} opening={openingAfter(botPly)} books={[[bot, r.book_mover]]} />
                {r.why && (
                  <details className="why-more">
                    <summary>{top ? `Why ${r.played.san} rather than ${r.why.c.san}?` : `Why ${r.top_ref.san} was likelier`}</summary>
                    <WhyCard w={r.why} />
                  </details>
                )}
              </>
            );
          })()}
        </section>
      )}
    </div>
  );
}

function resultText(result: string, turn: string, user: Side) {
  if (result === "checkmate") return turn === user ? "Checkmate. The bot wins." : "Checkmate. You win!";
  if (result === "stalemate") return "Stalemate. It's a draw.";
  return "It's a draw.";
}
