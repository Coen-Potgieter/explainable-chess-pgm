import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Chess } from "chess.js";
import { Board } from "./components/Board";
import { MoveList } from "./components/MoveList";
import { Explore } from "./components/Explore";
import { Play, type PlaySettings } from "./components/Play";
import { Players } from "./components/Players";
import { Engine } from "./engine";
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
  return { fen, sans, over: at.isGameOver(), turn: at.turn(), result: at.isCheckmate() ? "checkmate" : at.isDraw() ? "draw" : at.isStalemate() ? "stalemate" : null };
}

export default function App() {
  const engine = useMemo(() => new Engine(), []);
  const [status, setStatus] = useState("Starting");
  const [popLoaded, setPopLoaded] = useState<boolean | null>(null);
  const [tab, setTab] = useState<Tab>("explore");
  const [game, setGame] = useState<Game>({ start: START, moves: [], ply: 0 });
  const [orientation, setOrientation] = useState<"white" | "black">("white");
  const [arrows, setArrows] = useState<Arrow[]>([]);
  const [play, setPlay] = useState<PlaySettings>({ side: "w", bot: 2, mode: "top3", you: 2, coach: 5, running: false });
  const ready = status === "ready";

  useEffect(() => {
    engine.onStatus = (s, extra) => {
      if (s === "popularity") setPopLoaded(Boolean(extra?.loaded));
      else setStatus(s === "failed" ? `Failed to start: ${extra?.error}` : s);
    };
  }, [engine]);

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
      if ((e.target as HTMLElement)?.tagName === "INPUT" || (e.target as HTMLElement)?.tagName === "SELECT") return;
      const g = gameRef.current;
      if (e.key === "ArrowLeft") goTo(g.ply - 1);
      else if (e.key === "ArrowRight") goTo(g.ply + 1);
      else if (e.key === "Home") goTo(0);
      else if (e.key === "End") goTo(g.moves.length);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [goTo]);

  const newGame = (start = START) => {
    setGame({ start, moves: [], ply: 0 });
    setArrows([]);
  };

  const playing = tab === "play" && play.running;
  const atEnd = game.ply === game.moves.length;
  const userTurn = !playing || (atEnd && view.turn === play.side);
  const interactive = ready && !view.over && userTurn;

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
          <Board fen={view.fen} orientation={orientation} interactive={interactive} lastMove={lastMove}
                 arrows={tab === "explore" ? arrows : []} onMove={pushMove} />
          <div className="board-bar">
            <div className="nav" aria-label="Browse the game">
              <button onClick={() => goTo(0)} aria-label="Start" title="Start (Home)">⏮</button>
              <button onClick={() => goTo(game.ply - 1)} aria-label="Back" title="Back (←)">◀</button>
              <button onClick={() => goTo(game.ply + 1)} aria-label="Forward" title="Forward (→)">▶</button>
              <button onClick={() => goTo(game.moves.length)} aria-label="End" title="End (End)">⏭</button>
            </div>
            <div className="board-actions">
              <button onClick={() => setOrientation((o) => (o === "white" ? "black" : "white"))}>Flip board</button>
              <button onClick={() => newGame()}>New game</button>
            </div>
          </div>
          <MoveList sans={view.sans} ply={game.ply} startFen={game.start} onSelect={goTo} />
          {view.result && <p className="result">Game over: {view.result}.</p>}
        </section>

        <section className="panel-col">
          <nav className="tabs" role="tablist" aria-label="Mode">
            {([["explore", "Explore"], ["play", "Play the model"], ["players", "How players think"]] as const).map(([k, label]) => (
              <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>
                {label}
              </button>
            ))}
          </nav>
          {!ready && (
            <div className="loading" role="status">
              <span className="spinner" aria-hidden="true" /> {status}… (the first load takes about half a minute)
            </div>
          )}
          {ready && popLoaded === false && (
            <p className="note">Opening popularity could not be loaded; opening moves are explained without it.</p>
          )}
          {ready && tab === "explore" && (
            <Explore engine={engine} start={game.start} history={history} fen={view.fen} over={view.over}
                     onArrows={setArrows} onLoadFen={(f) => newGame(f)} popLoaded={popLoaded} />
          )}
          {ready && tab === "play" && (
            <Play engine={engine} settings={play} setSettings={setPlay} game={game} view={view}
                  onBotMove={pushMove} onNewGame={() => { newGame(); setOrientation(play.side === "w" ? "white" : "black"); }} />
          )}
          {ready && tab === "players" && <Players engine={engine} />}
        </section>
      </main>
      <footer className="foot">
        Model: v3f principles (44 features, posterior weights per rating and phase) plus lookahead (variant B,
        searches 1–3 moves deep), fitted on Lichess rapid games. It runs entirely in your browser.
      </footer>
    </div>
  );
}
