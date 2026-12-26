import { useEffect, useRef, useState } from "react";
import { BANDS, type Coach, type Engine, type Profile } from "../engine";
import type { Game } from "../App";
import { BandSelect } from "./Explore";
import { WhyCard, pct } from "./Explain";

export type PlaySettings = { side: "w" | "b"; bot: number; mode: "top3" | "top" | "sample"; you: number; coach: number; running: boolean };

type Props = {
  engine: Engine; settings: PlaySettings; setSettings: (s: PlaySettings) => void; game: Game;
  view: { fen: string; turn: string; over: boolean; result: string | null };
  onBotMove: (uci: string) => void; onNewGame: () => void;
};

const MODES: { key: PlaySettings["mode"]; label: string; elo: string; text: string }[] = [
  { key: "top3", label: "Human-like (top 3)", elo: "top-3", text: "picks among its three most likely moves, in proportion to how likely they are" },
  { key: "top", label: "Most likely move", elo: "top move", text: "always plays its single most likely move" },
  { key: "sample", label: "Full sampling", elo: "sampling", text: "samples from all moves, rare blunders included" },
];

/** Play against the model at a chosen rating, with a coach commenting on your moves. */
export function Play({ engine, settings, setSettings, game, view, onBotMove, onNewGame }: Props) {
  const [profile, setProfile] = useState<Profile | null>(null);
  const [thinking, setThinking] = useState(false);
  const [coach, setCoach] = useState<Coach | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const seed = useRef(Math.floor(Math.random() * 1e9));
  const set = (p: Partial<PlaySettings>) => setSettings({ ...settings, ...p });

  useEffect(() => { engine.profile().then(setProfile).catch(() => {}); }, [engine]);

  // the bot moves when it is its turn at the end of the game
  const atEnd = game.ply === game.moves.length;
  useEffect(() => {
    if (!settings.running || !atEnd || view.over || view.turn === settings.side) return;
    let live = true;
    setThinking(true);
    const hist = game.moves.slice(0, game.ply);
    engine.botMove(game.start, hist, settings.bot, settings.mode, seed.current + hist.length)
      .then((m) => { if (live) onBotMove(m.uci); })
      .catch((e) => live && setErr(String(e)))
      .finally(() => live && setThinking(false));
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings.running, game.ply, game.moves.length, view.turn, view.over]);

  // coach: after each of your moves, compare it with what the coach rating would play
  useEffect(() => {
    if (!settings.running || game.ply === 0) return;
    const before = game.moves.slice(0, game.ply - 1);
    const played = game.moves[game.ply - 1];
    const sideOfMove = (before.length % 2 === 0) === (game.start.split(" ")[1] === "w") ? "w" : "b";
    if (sideOfMove !== settings.side) return;
    let live = true;
    engine.coach(game.start, before, played, settings.you, settings.coach).then((c) => live && setCoach(c)).catch(() => {});
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [game.ply, settings.running]);

  const mode = MODES.find((m) => m.key === settings.mode)!;
  const elo = profile?.elo?.[mode.elo]?.[settings.bot];

  if (!settings.running) {
    return (
      <div className="play">
        <div className="controls stack">
          <label className="band-select" htmlFor="side"><span>You play</span>
            <select id="side" value={settings.side} onChange={(e) => set({ side: e.target.value as "w" | "b" })}>
              <option value="w">White</option><option value="b">Black</option>
            </select>
          </label>
          <BandSelect id="bot" label="Opponent plays like" value={settings.bot} onChange={(b) => set({ bot: b })} />
          <fieldset className="modes">
            <legend>Opponent style</legend>
            {MODES.map((m) => (
              <label key={m.key} className={settings.mode === m.key ? "on" : ""}>
                <input type="radio" name="mode" value={m.key} checked={settings.mode === m.key} onChange={() => set({ mode: m.key })} />
                <span><b>{m.label}</b>: {m.text}. Measured strength ≈ {profile?.elo?.[m.elo]?.[settings.bot]?.toFixed(0) ?? "…"} Lichess rapid.</span>
              </label>
            ))}
          </fieldset>
          <BandSelect id="you" label="Your rating" value={settings.you} onChange={(b) => set({ you: b })} />
          <BandSelect id="coach" label="Coach rating" value={settings.coach} onChange={(b) => set({ coach: b })} />
        </div>
        <button className="primary" onClick={() => { onNewGame(); setCoach(null); set({ running: true }); }}>Start a game</button>
        <p className="hint">
          The opponent imitates a {BANDS[settings.bot]}–{BANDS[settings.bot] + 199} player; its measured playing
          strength differs (it plays its likely moves consistently, without a human's time pressure). Strength
          from 3,540 games against Maia and other rated bots.
        </p>
      </div>
    );
  }

  return (
    <div className="play">
      <div className="opponent">
        <div><b>Opponent:</b> plays like {BANDS[settings.bot]}–{BANDS[settings.bot] + 199}, {mode.label.toLowerCase()}
          {elo !== undefined && <> · plays at ≈ {elo.toFixed(0)}</>}</div>
        <button onClick={() => { set({ running: false }); setCoach(null); }}>End game</button>
      </div>
      {thinking && <p className="working"><span className="spinner" aria-hidden="true" /> Opponent is thinking…</p>}
      {view.result && <p className="result">Game over: {view.result}.</p>}
      {err && <p className="error">{err}</p>}
      {coach && (
        <section className="coach">
          <h3>Coach ({BANDS[settings.coach]})</h3>
          <p>
            You played <b>{coach.played.san}</b>: {pct(coach.played.p)} of {BANDS[settings.you]} players would,{" "}
            {pct(coach.p_coach)} of {BANDS[settings.coach]} players
            {coach.rank_coach === 1 ? " (their top choice)." : ` (their #${coach.rank_coach} choice; they prefer ${coach.coach_top.san}, ${pct(coach.coach_top.p)}).`}
          </p>
          {coach.why && <WhyCard w={coach.why} />}
        </section>
      )}
    </div>
  );
}
