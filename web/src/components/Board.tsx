import { useMemo, useState } from "react";
import { Chess, type Square } from "chess.js";
import { Chessboard, defaultPieces, type Arrow } from "react-chessboard";

type Props = {
  fen: string;
  orientation: "white" | "black";
  interactive: boolean; // the side to move can be moved by the user
  lastMove: string | null; // uci
  arrows: Arrow[];
  onMove: (uci: string) => void;
};

const PROMO = ["q", "r", "b", "n"] as const;

/** Drag or click to move, legal-move dots, last-move and check highlights, a promotion picker. */
export function Board({ fen, orientation, interactive, lastMove, arrows, onMove }: Props) {
  const game = useMemo(() => new Chess(fen), [fen]);
  const [selected, setSelected] = useState<Square | null>(null);
  const [promo, setPromo] = useState<{ from: Square; to: Square } | null>(null);
  const turn = game.turn();

  const targets = useMemo(() => {
    if (!selected) return [];
    return game.moves({ square: selected, verbose: true });
  }, [game, selected]);

  const tryMove = (from: Square, to: Square): boolean => {
    const legal = game.moves({ square: from, verbose: true }).filter((m) => m.to === to);
    if (!legal.length) return false;
    setSelected(null);
    if (legal.some((m) => m.promotion)) {
      setPromo({ from, to });
      return false;
    }
    onMove(from + to);
    return true;
  };

  const own = (sq: string) => {
    const p = game.get(sq as Square);
    return !!p && p.color === turn;
  };

  const squareStyles: Record<string, React.CSSProperties> = {};
  if (lastMove) {
    for (const sq of [lastMove.slice(0, 2), lastMove.slice(2, 4)]) squareStyles[sq] = { background: "var(--last-move)" };
  }
  if (game.inCheck()) {
    const king = game.board().flat().find((p) => p && p.type === "k" && p.color === turn);
    if (king) squareStyles[king.square] = { ...squareStyles[king.square], background: "radial-gradient(circle, var(--check) 0%, var(--check) 35%, transparent 75%)" };
  }
  if (selected) squareStyles[selected] = { ...squareStyles[selected], background: "var(--selected)" };
  for (const m of targets) {
    const capture = !!game.get(m.to);
    squareStyles[m.to] = {
      ...squareStyles[m.to],
      backgroundImage: capture
        ? "radial-gradient(circle, transparent 0%, transparent 72%, var(--dot) 73%)"
        : "radial-gradient(circle, var(--dot) 0%, var(--dot) 16%, transparent 17%)",
      cursor: "pointer",
    };
  }

  return (
    <div className="board">
      <Chessboard
        options={{
          id: "main",
          position: fen,
          boardOrientation: orientation,
          animationDurationInMs: 180,
          allowDragging: interactive,
          allowDrawingArrows: true,
          arrows,
          squareStyles,
          darkSquareStyle: { backgroundColor: "var(--sq-dark)" },
          lightSquareStyle: { backgroundColor: "var(--sq-light)" },
          dropSquareStyle: { boxShadow: "inset 0 0 0 3px var(--drop)" },
          canDragPiece: ({ piece }) => interactive && piece.pieceType[0] === turn,
          onPieceDrag: ({ square }) => { if (square && interactive) setSelected(square as Square); },
          onPieceDrop: ({ sourceSquare, targetSquare }) => {
            if (!interactive || !targetSquare) return false;
            return tryMove(sourceSquare as Square, targetSquare as Square);
          },
          onSquareClick: ({ square }) => {
            if (!interactive) return;
            if (selected && targets.some((m) => m.to === square)) {
              tryMove(selected, square as Square);
              return;
            }
            setSelected(own(square) && square !== selected ? (square as Square) : null);
          },
        }}
      />
      {promo && (
        <div className="promo" role="dialog" aria-label="Choose a piece to promote to">
          <div className="promo-card">
            {PROMO.map((p) => {
              const key = `${turn}${p.toUpperCase()}`;
              const Piece = defaultPieces[key];
              return (
                <button key={p} onClick={() => { onMove(promo.from + promo.to + p); setPromo(null); }} aria-label={`Promote to ${p}`}>
                  <Piece />
                </button>
              );
            })}
            <button className="promo-cancel" onClick={() => setPromo(null)}>Cancel</button>
          </div>
        </div>
      )}
    </div>
  );
}
