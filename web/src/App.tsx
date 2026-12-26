import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Chess } from "chess.js";
import { Board } from "./components/Board";
import { MoveList } from "./components/MoveList";
import { Explore } from "./components/Explore";
import { MODES, Play, type PlaySettings, type Side } from "./components/Play";
import { PlayerBar } from "./components/PlayerBar";
import { Players } from "./components/Players";
import { BANDS, getEngine, type Profile } from "./engine";
import type { Arrow } from "react-chessboard";

const START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
type Tab = "explore" | "play" | "players";

export type Game = { start: string; moves: string[]; ply: number };

/** Replays the game to `ply`: FEN, SAN list (all moves), and whether it is over. */
export function replay(g: Game) {
  const c = new Chess(g.start);
  const sans: string[] = [];
  let fen = c.fen();
  g.moves.forEach((u, i) => {
    const m = c.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] });
    sans.push(m.san);
    if (i + 1 === g.ply) fen = c.fen();
  });
  if (g.ply === 0) fen = new Chess(g.start).fen();
  const at = new Chess(fen);
  return { fen, sans, over: at.isGameOver(), turn: at.turn(), result: at.isCheckmate() ? "checkmate" : at.isStalemate() ? "stalemate" : at.isDraw() ? "draw" : null };
}

export default function App() {
  const engine = getEngine();
  const [status, setStatus] = useState("Starting");
  const [popLoaded, setPopLoaded] = useState<boolean | null>(null);
  const [profile, setProfile] = useState<Profile | null>(null);
  const [tab, setTab] = useState<Tab>("explore");
  const [game, setGame] = useState<Game>({ start: START, moves: [], ply: 0 });
  const [orientation, setOrientation] = useState<"white" | "black">("white");
  const [arrows, setArrows] = useState<Arrow[]>([]);
  const [play, setPlay] = useState<PlaySettings>({ side: "w", bot: 2, mode: "top3", you: 2, coach: 5, running: false, userSide: "w" });
  const [ended, setEnded] = useState<string | null>(null);
  const [thinking, setThinking] = useState(false);
  const ready = status === "ready";

  useEffect(() => {
    engine.onStatus = (s, extra) => {
      if (s === "popularity") setPopLoaded(Boolean(extra?.loaded));
      else setStatus(s === "failed" ? `Failed to start: ${extra?.error}` : s);
    };
  }, [engine]);
  useEffect(() => { if (ready) engine.profile().then(setProfile).catch(() => {}); }, [engine, ready]);

  useEffect(() => { if (!play.running) setEnded(null); }, [play.running]);
  const view = useMemo(() => replay(game), [game]);
  const history = useMemo(() => game.moves.slice(0, game.ply), [game]);
  const lastMove = game.ply > 0 ? game.moves[game.ply - 1] : null;

  const pushMove = useCallback((uci: string) => {
    setGame((g) => ({ ...g, moves: [...g.moves.slice(0, g.ply), uci], ply: g.ply + 1 }));
  }, []);

  const goTo = useCallback((ply: number) => setGame((g) => ({ ...g, ply: Math.max(0, Math.min(g.moves.length, ply)) })), []);

  // keyboard: arrows browse the game
  const gameRef = useRef(game);
  gameRef.current = game;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = (e.target as HTMLElement)?.tagName;
      if (t === "INPUT" || t === "SELECT" || t === "TEXTAREA") return;
      const g = gameRef.current;
      if (e.key === "ArrowLeft") goTo(g.ply - 1);
      else if (e.key === "ArrowRight") goTo(g.ply + 1);
      else if (e.key === "Home") goTo(0);
      else if (e.key === "End") goTo(g.moves.length);
      else if (e.key === "f" && !e.metaKey && !e.ctrlKey) setOrientation((o) => (o === "white" ? "black" : "white"));
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [goTo]);

  const newGame = (start = START) => {
    setGame({ start, moves: [], ply: 0 });
    setArrows([]);
    setEnded(null);
  };

  const playing = tab === "play" && play.running;
  const atEnd = game.ply === game.moves.length;
  const userTurn = !playing || (atEnd && view.turn === play.userSide && !ended);
  const interactive = ready && !view.over && userTurn;

  // take back your last move (and the bot's reply to it)
  const sideAt = (i: number): Side => ((i % 2 === 0) === (game.start.split(" ")[1] === "w") ? "w" : "b");
  const canTakeBack = playing && !ended && !view.over && game.moves.some((_, i) => sideAt(i) === play.userSide);
  const takeBack = () => {
    const m = game.moves.slice();
    while (m.length && sideAt(m.length - 1) !== play.userSide) m.pop();
    m.pop();
    setGame({ ...game, moves: m, ply: m.length });
  };

  // bars: the side at the top of the board, then the bottom
  const topSide: Side = orientation === "white" ? "b" : "w";
  const botSide: Side = topSide === "w" ? "b" : "w";
  const mode = MODES.find((m) => m.key === play.mode)!;
  const botElo = profile?.elo?.[mode.elo]?.[play.bot];
  const barFor = (side: Side) => {
    if (playing) {
      return side === play.userSide
        ? { name: "You", detail: `coach: ${BANDS[play.coach]}`, thinking: false }
        : { name: `Bot ${BANDS[play.bot]}`, detail: `${mode.label.toLowerCase()}${botElo ? `, plays ≈${botElo.toFixed(0)}` : ""}`, thinking };
    }
    return { name: side === "w" ? "White" : "Black", detail: undefined, thinking: false };
  };
  const live = !view.over && !ended;

  return (
    <div className="app">
      <header className="masthead">
        <h1>What would a stronger player play here?</h1>
        <p className="lede">
          A model of how Lichess players at seven ratings choose moves: the chess principles they weigh, and how
          far ahead they look. It says what each rating would play, and why.
        </p>
      </header>

      <main className="workbench">
        <section className="board-col" aria-label="Board">
          <PlayerBar {...barFor(topSide)} side={topSide} fen={view.fen} toMove={live && view.turn === topSide} />
          <Board fen={view.fen} orientation={orientation} interactive={interactive} lastMove={lastMove}
                 arrows={tab === "explore" ? arrows : []} onMove={pushMove} />
          <PlayerBar {...barFor(botSide)} side={botSide} fen={view.fen} toMove={live && view.turn === botSide} />
        </section>

        <aside className="side">
          <nav className="tabs" role="tablist" aria-label="Mode">
            {([["explore", "Explore"], ["play", "Play a bot"], ["players", "How players think"]] as const).map(([k, label]) => (
              <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>
                {label}
              </button>
            ))}
          </nav>
          <div className="side-body">
            {!ready && (
              <div className="loading" role="status">
                <span className="spinner" aria-hidden="true" />
                <span>{status}…<br /><span className="hint">The first visit downloads Python and the model; it takes about half a minute.</span></span>
              </div>
            )}
            {ready && tab === "explore" && (
              <Explore engine={engine} start={game.start} history={history} fen={view.fen} over={view.over} result={view.result} turn={view.turn}
                       onArrows={setArrows} onLoadFen={(f) => newGame(f)} onPlay={pushMove} popLoaded={popLoaded} />
            )}
            {ready && tab === "play" && (
              <Play engine={engine} settings={play} setSettings={setPlay} game={game} view={view} ended={ended} profile={profile}
                    onBotMove={pushMove} onThinking={setThinking}
                    onStart={(side) => { newGame(); setOrientation(side === "w" ? "white" : "black"); }} />
            )}
            {ready && tab === "players" && <Players profile={profile} />}
          </div>
          {!(tab === "play" && !play.running) && <div className="side-foot">
            <MoveList sans={view.sans} ply={game.ply} startFen={game.start} onSelect={goTo} />
            <div className="board-bar">
              <div className="nav" aria-label="Browse the game">
                <button onClick={() => goTo(0)} aria-label="Start" title="Start (Home)">⏮</button>
                <button onClick={() => goTo(game.ply - 1)} aria-label="Back" title="Back (←)">◀</button>
                <button onClick={() => goTo(game.ply + 1)} aria-label="Forward" title="Forward (→)">▶</button>
                <button onClick={() => goTo(game.moves.length)} aria-label="End" title="End (End)">⏭</button>
              </div>
              <div className="board-actions">
                <button onClick={() => setOrientation((o) => (o === "white" ? "black" : "white"))} title="Flip board (F)">Flip</button>
                {playing ? (
                  <>
                    <button onClick={takeBack} disabled={!canTakeBack || thinking}>Take back</button>
                    <button onClick={() => setEnded("You resigned. The bot wins.")} disabled={!live}>Resign</button>
                  </>
                ) : (
                  <button onClick={() => newGame()}>Reset</button>
                )}
              </div>
            </div>
          </div>}
        </aside>
      </main>
      <footer className="foot">
        Model: v3f principles (44 features, posterior weights per rating and phase) plus lookahead (variant B,
        searches 1–3 moves deep), fitted on Lichess rapid games. It runs entirely in your browser.
      </footer>
    </div>
  );
}
