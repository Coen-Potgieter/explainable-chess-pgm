import { useEffect, useRef, useState } from "react";
import { BANDS, type Coach, type Engine, type Profile } from "../engine";
import type { Game } from "../App";
import { WhyCard, pct } from "./Explain";

export type Side = "w" | "b";
export type PlaySettings = {
  side: Side | "random"; bot: number; mode: "top3" | "top" | "sample"; you: number; coach: number;
  running: boolean; userSide: Side;
};

type Props = {
  engine: Engine; settings: PlaySettings; setSettings: (s: PlaySettings) => void; game: Game;
  view: { fen: string; turn: string; over: boolean; result: string | null };
  ended: string | null; profile: Profile | null;
  onBotMove: (uci: string) => void; onStart: (side: Side) => void; onThinking: (t: boolean) => void;
};

export const MODES: { key: PlaySettings["mode"]; label: string; elo: string; text: string }[] = [
  { key: "top3", label: "Human-like", elo: "top-3", text: "Picks among its three most likely moves, in proportion to how likely they are." },
  { key: "top", label: "Most likely", elo: "top move", text: "Always plays its single most likely move. The steadiest opponent." },
  { key: "sample", label: "Full sampling", elo: "sampling", text: "Samples from every legal move, so it sometimes blunders like a human would." },
];

const sideOf = (start: string, i: number): Side => ((i % 2 === 0) === (start.split(" ")[1] === "w") ? "w" : "b");

/** Play against the model at a chosen rating, with a coach commenting on your moves. */
export function Play({ engine, settings, setSettings, game, view, ended, profile, onBotMove, onStart, onThinking }: Props) {
  const [coach, setCoach] = useState<(Coach & { ply: number }) | null>(null);
  const [coachBusy, setCoachBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const seed = useRef(Math.floor(Math.random() * 1e9));
  const set = (p: Partial<PlaySettings>) => setSettings({ ...settings, ...p });
  const mode = MODES.find((m) => m.key === settings.mode)!;
  const eloOf = (b: number) => profile?.elo?.[mode.elo]?.[b];

  // the bot moves when it is its turn at the end of the game
  const atEnd = game.ply === game.moves.length;
  useEffect(() => {
    if (!settings.running || ended || !atEnd || view.over || view.turn === settings.userSide) return;
    let live = true;
    onThinking(true);
    const hist = game.moves.slice(0, game.ply);
    engine.botMove(game.start, hist, settings.bot, settings.mode, seed.current + hist.length)
      .then((m) => { if (live) onBotMove(m.uci); })
      .catch((e) => live && setErr(String(e)))
      .finally(() => { if (live) onThinking(false); });
    return () => { live = false; onThinking(false); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings.running, ended, game.ply, game.moves.length, view.turn, view.over]);

  // coach: after each of your moves, compare it with what the coach rating would play. Keyed to your
  // latest move (not the current ply), so the bot's reply does not cancel the request.
  let lastUser = 0;
  for (let i = game.ply - 1; i >= 0; i--) if (sideOf(game.start, i) === settings.userSide) { lastUser = i + 1; break; }
  const lastPlayed = lastUser ? game.moves[lastUser - 1] : "";
  useEffect(() => {
    if (!settings.running || !lastUser || (coach?.ply === lastUser && coach.played.uci === lastPlayed)) return;
    const before = game.moves.slice(0, lastUser - 1);
    let live = true;
    setCoachBusy(true);
    engine.coach(game.start, before, lastPlayed, settings.you, settings.coach)
      .then((c) => live && setCoach({ ...c, ply: lastUser }))
      .catch(() => {})
      .finally(() => live && setCoachBusy(false));
    return () => { live = false; setCoachBusy(false); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lastUser, lastPlayed, settings.running]);

  // a take-back or a new game removes feedback on moves that are gone
  useEffect(() => {
    if (coach && coach.ply > game.moves.length) setCoach(null);
  }, [coach, game.moves.length]);

  const start = () => {
    const side: Side = settings.side === "random" ? (Math.random() < 0.5 ? "w" : "b") : settings.side;
    seed.current = Math.floor(Math.random() * 1e9);
    setCoach(null);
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
      {err && <p className="error">The bot could not move: {err}</p>}
      {!over && game.ply > 0 && (
        <p className="turn-line">
          {!atEnd ? "You are looking at an earlier move. Press ⏭ to return to the game."
            : view.turn === settings.userSide ? "Your move." : <><span className="spinner" aria-hidden="true" /> The bot is thinking…</>}
        </p>
      )}
      {!coach && !coachBusy && !over && game.ply === 0 && (
        <p className="sub">
          {settings.userSide === "w" ? "You have White. Make your first move." : "You have Black."} The coach comments after each of your moves.
        </p>
      )}
      {coachBusy && <p className="working"><span className="spinner" aria-hidden="true" /> The coach is looking at your move…</p>}
      {coach && (
        <section className="coach">
          <h3 className="sec">Coach ({BANDS[settings.coach]})</h3>
          <p className={`verdict ${coach.rank_coach === 1 ? "good" : coach.rank_coach <= 3 ? "ok" : "meh"}`}>
            {coach.rank_coach === 1
              ? <>You played <b>{coach.played.san}</b>, the {BANDS[settings.coach]}'s top choice.</>
              : <>You played <b>{coach.played.san}</b>. A {BANDS[settings.coach]} would more likely play <b>{coach.coach_top.san}</b>.</>}
          </p>
          <p className="sub">
            {coach.played.san}: {pct(coach.played.p)} of {BANDS[settings.you]} players, {pct(coach.p_coach)} of {BANDS[settings.coach]} players
            {coach.rank_coach > 1 && <> (their #{coach.rank_coach} choice; {coach.coach_top.san} is {pct(coach.coach_top.p)})</>}.
          </p>
          {coach.why && <WhyCard w={coach.why} />}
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
