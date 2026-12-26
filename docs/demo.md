# Demo v2: the final model in the browser

First base, built 2026-12-26, for iterating on together. What it does, how it is built, what has been
checked, and what is open.

## What it shows

- **Explore.** Pick a rating and a stronger rating. The board shows each one's most likely move
  (amber arrow = the rating, blue = the stronger one). The panel explains the difference in two exact
  parts: the principles the stronger player weighs differently (per feature, with 90% intervals over
  the posterior draws), and how far each looks ahead (the share of moves at each depth, and what the
  search sees for both moves: the most dangerous reply line and how many pawns the move loses or gains
  against it). Click any move's bar for "why this rating prefers X to Y" (always told from the
  likelier move's side), hover a row to see its arrow, or click the move to play it.
- **Play a bot.** Pick the rating the bot imitates (each chip shows the rating it actually plays at,
  for the chosen style), the style (human-like = top 3, the default; most likely; full sampling),
  your colour (white, random, black), and the coach. Strengths come from the Elo games
  (`results/v3/elo.md`). During a game: a coach comment on each of your moves, take back, resign, and
  a result banner with "Play again".
- **How players think.** The fitted depth mix per rating (stacked bars) and the bots' measured
  strength per rating and style.
- **Board.** Sized to the window, with a player bar above and below (name, captured pieces, material
  balance, whose move, "thinking"). Drag or click to move, legal-move dots and capture rings,
  last-move and check highlights, a promotion picker, right-click arrows, and the move list docked
  under the side panel. Keys: ←/→, Home/End to browse, F to flip.

## How it is built

| Part | Where | Notes |
|:--|:--|:--|
| Interface | `web/src/` (React 19, Vite 6, TypeScript, `react-chessboard` 5, `chess.js`) | Built by `npm run build`; Pages workflow builds and deploys `web/dist` |
| Features and explanations | `src/ecp/web_v3.py` + `features.py`, `lookahead.py`, `v3features.py`, run in Pyodide 0.27.2 | The research code itself, copied at build time |
| Lookahead search | `rust/ecp_wasm` (wraps `rust/ecp_core`, no threads) -> `web/src/wasm/` | `scripts/build_wasm.sh`; ~1.3 s per position and rating for depths 1-3 |
| Model bundle | `web/public/model/` (`scripts/build_web_v3.py`) | `meta.json` (posterior-mean weights, B's parameters, 42 search evaluators, Elo), `weights.bin` (100 posterior draws, 0.74 MB), `pop.json.gz` |

`rust/ecp_core` gained an optional `parallel` feature (rayon; on for the Python extension, off for
WebAssembly) and `b_lines_sel`, the search with the line behind each move's lowest leaf. Its values
equal `b_values_sel`'s exactly (`rust/ecp_core/tests/lines.rs`).

## Checked

- **WebAssembly = native:** 30/30 test positions, 82,494 leaf values identical
  (`scripts/check_wasm_ref.py` then `node scripts/check_wasm.mjs`).
- **The demo's Python = the final model:** 20 test positions × 7 ratings, log-probabilities within
  9e-7 of `play_final.Model` (itself within 6e-7 of the final evaluation) with full popularity
  counts (`scripts/check_web_v3.py`).
- **End to end in Pyodide** (Node, mirroring the worker): analysis of two ratings 2.6 s, a bot move
  1.4 s; in the Scholar's-mate position a 2000 plays Qxf7# with 99%, and the explanation for d3 shows
  `d3 Nxh5` losing about 9 pawns.
- **Production build** passes, and the board and explanation cards render without errors.
- **Click-through in Chrome** (2026-12-26), dev server and the production build served statically:
  Explore (contrast, why cards, playing moves from the table, FEN set-up), playing as both colours,
  coach comments, take back, resign, promotion (including to a knight), checkmate, and a 390 px
  wide phone layout. Fixed on the way: the play options collapsed into a clipped row; popularity
  failed to load in development (Vite already un-gzips the file, so the worker now checks the gzip
  header); the coach's request was cancelled by the bot's reply; the board was taller than the
  window; explanations read "X gives your pieces more moves more than Y" and could argue from the
  less likely move's side; stalemate was reported as a draw; two model workers started in
  development (React StrictMode).
- **A quirk worth knowing (the model, not the demo):** a mating move has no replies, so the lookahead
  sees no gain for it, while a quiet alternative can "gain" a little against its worst reply. In
  `6k1/5ppp/8/8/8/8/5PPP/R5K1 w` a 1200's why card says Ra8# is 32× more likely on principles
  (s_mated) but 1.9× *less* likely from looking ahead. The demo shows this as fitted.

## Iteration 2 (2026-12-26, from your click-through)

- **Explore crashed after a bot game.** The Explore table kept showing the previous position's moves
  while the new analysis waited in the worker's queue, and the queue was long because superseded
  requests still ran. Clicking one of those moves played an illegal move and crashed the page. Now:
  the worker drops a queued request when a newer one on the same channel arrives; stale results are
  dimmed and can't be clicked; illegal moves are ignored; an error boundary keeps a failure inside
  the panel.
- **One game, side lines you can undo.** Explore and Play show the same game. Leaving it (a different
  move inside the game, any move in Explore during a bot game, Reset, or a FEN) keeps a copy and shows
  "Back to the game" / "Keep this line" instead of a confirm dialog. The bot pauses while you are on a
  side line. Replaying the game's own next move just steps forward instead of cutting the game.
- **Dark mode:** a theme switch in the header (system, light, dark), remembered in the browser.
- **Coach and bot reviews.** Your move and the coach's choice in two boxes; an optional green arrow
  for the coach's move; every move gets an explanation (when you played the coach's top choice, why
  it beats the runner-up); the bot's move gets the same review. Opening-book lines say how often
  players at that rating chose the move in this exact line, from the popularity counts. Reviews are
  cached per move, so stepping through the game is instant.
- **Explanations show both sides.** The principles are split into "For X" and "For Y", so a reason
  that favours the less likely move is no longer listed under "Why ... prefers X". Raw feature values
  are gone (they were own-minus-opponent differences and read as nonsense, like "0 vs -1").
- **Wording errors fixed in the model's phrases:** `s_swing` is "leaves less for the opponent to win
  by capturing" (it is minus the best capture the opponent has), not "leaves bigger captures
  available"; `s_mate_threat` is "avoids allowing a mate in one" (it is -1 when the opponent has mate
  in one), not "threatens mate". Yes/no features are now an explicit list.
- **Why some moves had no explanation:** the coach only explained when you did not play its top
  choice, and the bot's moves were never explained. Both are covered now.

- **Opening names.** `scripts/build_openings.py` turns Lichess's `chess-openings` table (CC0,
  commit 48a8c0e, 3,865 named lines, downloaded to `data/external/chess-openings/`) into
  `web/public/model/openings.json` (3,864 positions, 456 kB, about 71 kB gzipped). It is keyed by
  position (placement, side to move, castling), so transpositions get their name. The current
  opening shows above the move list (the latest named position in the game), and a review says
  "Bb2 reaches the Nimzo-Larsen Attack: Modern Variation (A01)" when the move lands on a named
  position.

## Explanation review (2026-12-26)

Rendered the reasons for 40 test-game positions (`analyse` + `why`, top two moves, mixed ratings)
and read every phrase. Changed:

- **Habit line.** The five piece-type features are base rates (how often each kind of piece is moved,
  all else equal), not reasons. They are merged into one term per explanation (summed per posterior
  draw, so the parts still add up exactly), shown last and muted: "Habit: at 2200, knight moves are
  more common than pawn moves, all else equal."
- **A wrong phrase:** `s_king_pawn_dist_end` is your king's mean distance to the pawns minus the
  opponent's, so higher is *farther*. It read "brings the king closer to the pawns".
- **Own-minus-opponent balances** (isolated, doubled and passed pawns, pawn cover, bishop pair,
  outposts, rooks on open files, king centralisation) read "leaves you better/worse off for ...",
  because the difference can come from either side (capturing an opponent's passed pawn changes it too).
- **`s_simplify`** flips sign with the material balance; the phrase now follows it ("trades down more
  while ahead" or "keeps more pieces on while behind").
- **`m_responds_last`:** "captures or attacks the piece the opponent just moved".
- **Lookahead values** are the line's value relative to the move's static value, not pawns won. They
  read "looks about 0.4 pawns worse than at first sight" instead of "loses about 0.4 pawns".

Still rough (left as they are; they come from the frozen model, not the wording):

- **Counter-intuitive signs.** Some fitted weights point the "wrong" way in places, e.g. `s_doubled`
  with a positive weight, so "Nxd4 leaves you worse off for doubled pawns" appears as a reason *for*
  Nxd4. Usually the balance moved because the move captured an opponent's doubled pawn, so the feature
  is partly a capture proxy. The text is faithful to the model, but a reader will find it odd.
- **Small terms.** Many reasons are worth under 0.1 nats (e.g. a 0.1 difference in opponent mobility).
  They are shown when they are in the top eight; a cut-off would shorten cards but hide part of the
  exact split.
- **Popularity gap.** The negative `m_pop_gap` weight ("players copy their peers, not masters") is
  correct but takes a sentence to understand.

## Open decisions

1. **Opening popularity.** The exact feature needs counts for every opening line in 10M games (an
   800 MB index). Trimming lines with few games costs, on 7,000 validation positions
   (`results/v3/pop_trim.md`): 0.0006 nats at >= 2 games, 0.004 at >= 5, 0.008 at >= 10, 0.011 at
   >= 20, 0.018 at >= 50. But the table sizes are 13.5M, 6.1M, 3.7M, 2.2M and 1.1M rows. The base
   ships >= 50 (one gzipped file, loaded after start-up). Better: shard the table by opening line and fetch
   only the shard of the current game, which would allow >= 5 (cost 0.004). That puts tens of MB of
   data files in the repo (or another host), so it is your call.
2. **First load** is about half a minute (Pyodide, numpy, python-chess from the CDN). Porting the
   features to Rust would remove Pyodide entirely; a parity project of its own.
3. **Wording of the explanations,** the bars, and which details to show by default: to iterate on
   once you have seen it.

## Run it

```bash
bash scripts/build_wasm.sh                    # only after changing rust/
.venv/bin/python scripts/build_web_v3.py      # only after changing the model bundle
cd web && npm install && npm run dev          # http://localhost:5173
```
