# Feature decisions

A record of features added, dropped, redefined or kept, with the reasoning and the evidence. It
exists so that later additions don't reintroduce a feature already tried, or repeat an argument
already settled. Feature code: `src/ecp/v3features.py` (v3), `src/ecp/lookahead.py` (the
evaluator's features), and `src/ecp/features.py` (v2). Results: `results/v3/`.

## How we decide

A feature earns its place in two ways. It improves prediction, and it gives explanations
that are correct and not duplicated. We check four things, all on validation:

1. **Removal cost** (`run_v3.py ablate`): how much worse the validation NLL gets without the
   feature. This measures what the model *needs*, not how large the weight is.
2. **Explanation share** (`run_v3.py drivers`): how often the feature is one of the three
   largest reasons for the played move, i.e. the largest |w · (x_played − mean over legal
   moves)|. A feature with weight ≈ 0 never shows up, so "keep it because it's explainable"
   carries no weight for it.
3. **Credit shift** (`run_v3.py drivers --shift`): when the feature is dropped, which other
   weights move to replace it. A feature can have a real weight and still cost nothing to
   remove, because a correlated feature takes over. While both are in, they split the
   credit arbitrarily, so the explanation names whichever happened to get the weight
   (`pop_strong` vs `pop_band` was this case).
4. **Sign and wording**: does the weight point the way the chess principle says, and does
   the explanation text describe what the feature measures in every phase?

**Drop** a feature when it costs nothing to remove, rarely or never shows up in explanations,
and is not a *rare but decisive* feature. **Rare but decisive:** a feature that applies in few
positions but has a large weight when it does (e.g. `underpromotes`, which applies in 0.7% of
positions with a raw weight of about −3.6). Its removal cost is small because it is rare, not
because it is useless. Keep those.

**Redefine** instead of dropping when the principle is sound but the rule measures something
else, or only half of it.

**Don't** split phases further to rescue a feature. Hand-made phase cells are hand-made
clustering. Going from three to six cells bought 0.008 nats, and the smallest cell, queen
endgames, has 5k training positions. Latent styles are where the data finds its own clusters.

## Round 1 (2026-12-23): v3 = evaluator features + 12 new

The new features were all built and judged afterwards (decision recorded in `docs/plan-next.md`,
discussion 2). Evidence: `results/v3/ablate_old.md` and `ablate_new.md`, and
`compare_new.md`. v3 is 0.106 nats better than v2. On the M10 subsample
(`calc_m10.md`), 0.076 of v3's gain over v2 comes from opening popularity and 0.024 from
everything else.

## Round 2 (2026-12-24): pruning and redefinitions

Costs are removal costs (old data / new data, nats). "Top-3" is how often the feature is a
top-three reason for the played move (new validation).

### Dropped

- **`bad_bishop`.** Rule: own pawns on own bishops' square colour ÷ 8, own minus opponent.
  Costs 0.000 / 0.000; top-3 in 0.0%.
  - Wrong in principle. Same-coloured pawns aren't bad in themselves: a bishop defending its
    pawns can make a fortress. A bishop is bad when it is *hemmed in*, which means own pawns
    fixed on its colour and blocked by enemy pawns, usually in the centre.
  - The rule doesn't divide by the pawn count and is zero without a bishop, so it measured
    keeping a bishop and pawns. That is why its endgame weight was positive.
  - The honest measure of a hemmed-in bishop is how few squares it can reach, which
    `mobility` already covers through legal moves.
  - Refinements such as "blocked own pawns on the bishop's colour" or "trapped behind a
    pawn wall" were discussed and rejected as hazy re-measures of mobility.
  - Dropping it moves its weight mostly to `bishop_pair` (−0.10 in openings).
- **`creates_fork`.** Rule: after the move, the moved piece attacks at least two non-pawn
  targets, each of which is the king, worth more than the moved piece, or undefended.
  Costs 0.000 / 0.0005; top-3 in 0.1%; its sign flips across band × phase cells.
  - The rule is fine. But what a fork is worth (the opponent can only save one piece) is
    exactly what `threat` (null-move max loss) and `swing` already price.
  - **Kept as wording:** the explanation layer can apply the fork rule after the fact. When
    `threat` drives a move that is a fork, it says "forks the rook and king".

### Redefined

- **`pop_strong` → `pop_gap`** = `pop_strong − pop_band`.
  - `pop_strong`: the log share of the move among games where both players are 2200+, for
    the first 16 plies. `pop_band`: the same among the mover's own band.
  - `pop_strong` cost 0.0001 / 0.0005 alone, but dropping both features costs 0.090, so the
    two overlap. It was nonetheless a top-3 reason in 2.9% of positions, credit taken from
    `pop_band`: dropping it moves its weight to `pop_band`.
  - The gap carries only what `pop_band` lacks: how much more strong players favour the
    move than your band does. That is the "players at your level play Nc3 here, strong
    players play c3" contrast.
- **`bishop_vs_knight` → `minor_balance` + two openness interactions.**
  - Old rule: +1 if our only minor pieces are bishops and theirs only knights, −1 for the
    reverse. Non-zero in 2% of positions; costs 0.000 / −0.0001; top-3 in 0.0%.
  - It encoded half a principle: bishops beat knights in *open* positions, knights beat
    bishops in *closed* ones.
  - New, after the move:
    - `minor_balance` = (own bishops − own knights) − (opponent bishops − opponent knights).
      It changes on every bishop-for-knight trade.
    - `minor_x_locks` = `minor_balance` × central locked pawn pairs ÷ 4.
    - `minor_x_pawns` = `minor_balance` × pawns on the board ÷ 16.
  - What "open" means was discussed at length:
    - Counting locked pawns anywhere is unfair: four locked pairs on the edge files with a
      wide-open centre isn't closed. So only locks on the c–f files count.
    - Open and semi-open *files* are a rook concept, already covered by `rook_files`.
      Bishops care about diagonals, which central pawns block. For reference, the standard
      semi-open file has pawns of one colour only; support doesn't come into it.
    - A hand-weighted composite (e.g. 0.45 × open files + 0.25 × semi-open + 0.3 ×
      (1 − locks)) was rejected in favour of separate interactions, so the fit learns the
      weights. The explanation layer groups the three into one sentence ("keeps the
      bishop in an open position").
  - If one interaction comes out at zero, drop it next round.
- **`rook_seventh` → `rook_seventh_active`.**
  - Old rule: own rooks on the opponent's second rank, minus the opponent's (cost 0.0006 /
    0.001).
  - The classic principle is conditional: a rook on the seventh matters when it attacks
    pawns there or confines the enemy king to its back rank. The new rule counts only
    those rooks.
- **`king_exposure` → `king_exposure_q`.**
  - Old rule: the number of enemy attacks on our king's zone. Its weight was about zero in
    middlegames with queens and +0.26 to +0.52 in endgames, where it measures an active
    king, overlapping `king_centre_end`.
  - The text "lets enemy pieces bear on the king" was wrong there. New: counted only while a
    queen is on the board.
  - The user is not fully convinced by this one; it is a test.

### Kept

- **`bishop_pair`** (has two or more bishops, own minus opponent). It already scores two
  bishops against bishop and knight as +1. It is a standard principle with the expected sign
  (cost 0.0005 / 0.0007). Multiplying it by openness was considered and left for later.
- **`doubled`** (extra pawns on files with more than one pawn, own minus opponent). Cost
  0.0008 / 0.0007; top-3 in 0.2%; the sign is right in five of six phases.
  - It is slightly positive in middlegames with queens, where doubling usually comes with
    a capture towards the centre or an opened file.
  - Dropping it moves its weight to `isolated`, a sister pawn-weakness principle, and to
    `material`/`is_capture`, not to `rook_files`. So it is not taking credit from open
    files, as was suspected.
  - It is harmless and correct. Dropping it would be equally defensible.
- **`underpromotes`**: rare but decisive (see above). Its weight is now negative in 34 of 42
  cells, so the v2 bug, where the model favoured underpromotion, is gone.
- **`pop_band`**: the largest v3 gain (cost 0.034, and 0.090 with `pop_strong`). It is a
  lookup of what players at your rating play, not a principle. Opening knowledge was agreed as
  long as it stays bounded: it applies only in the first 16 plies, counts are smoothed, and it
  is zero (and cancels) out of book. Do not count it as "the principles got better".

### Results (2026-12-24)

Sources: `results/v3/compare_r2.md`, `ablate_r2.md`, `drivers_new_v3_six.md` and
`drivers_r2_v3r_six.md`. Six cells, new validation set.

- **v3r vs v3: +0.0020 [0.0015, 0.0026], slightly worse.** All of it is in endgames
  (1.748 → 1.762); openings and middlegames are unchanged.

| Feature | Removal cost | Top-3 | Old feature: cost / top-3 |
| --- | --- | --- | --- |
| `pop_gap` | 0.0005 | 0.7% | `pop_strong` 0.0005 / 2.9% |
| `rook_seventh_active` | 0.0009 | 0.7% | `rook_seventh` 0.001 / 0.7% |
| `king_exposure_q` | 0.0001 | 0.5% | `king_exposure` 0.002 / 5.3% |
| `minor_balance` + both interactions (group) | 0.0002 | 0.0–0.03% | `bishop_vs_knight` 0.000 / 0.0% |

- **`king_exposure` gating lost a real signal.** The ungated feature's endgame weight
  (+0.26 to +0.52) was predictive. In endgames, players move the king towards enemy pieces,
  and `king_centre_end` doesn't capture that. Gated to queens-on, the feature is worth nothing,
  so enemy attacks on the king zone add nothing in middlegames beyond `swing`, `threat` and
  `king_pressure`. The signal is endgame king activity, wrongly named "exposure".
- **The minor-piece/openness idea failed.** The three features together cost 0.0002 and are
  almost never a top-3 reason. Their weights are small and inconsistent (`minor_x_locks`
  −0.06 to +0.02 by phase). At this resolution, which minor piece to keep doesn't shape move
  choice beyond `material`, `bishop_pair` and `mobility`. Don't retry this without a new
  argument.
- **`pop_gap` fixed the credit split.** It is a top-3 reason in 0.7% of positions, against
  2.9% for `pop_strong`, and dropping it now moves little weight to `pop_band` (0.009).
  - Its weight is *negative* in openings and grows with rating: −0.05 at 1000, −0.27 at
    2000, −0.13 at 2200. Given `pop_band`, a move strong players favour more is slightly
    *less* likely. There is no evidence of players leaning towards the main line beyond their
    band's own habits.
  - The rating story is in `pop_band` instead: its opening weight rises from 1.72 (1000) to
    2.64 (2200), so stronger players follow their band's opening book more closely.
- **`rook_seventh_active`:** same cost and share as the old rule, but the rule is the correct
  one. Keep it.

### Final candidate v3f (2026-12-24)

v3r without `minor_balance`, `minor_x_locks` and `minor_x_pawns`, and with `king_exposure_q` replaced
by **`king_engaged_end`**. Rule: enemy attacks on the squares around our king, counted only when
non-pawn material is ≤ 13 after the move (the endgame test `king_centre_end` uses), else 0.
Explanation: "brings the king into the fight". It keeps the part of `king_exposure` that was
signal, the king joining the play in endgames, and gives it an honest name. The middlegame
part, which was worth nothing, is gone.

Not the same as v2's `king_activity`, which v3 replaced with `king_centre_end`:

| Feature | Measures |
| --- | --- |
| `king_centre_end` | King near the centre |
| `king_pawn_dist_end` | King near the pawns |
| `king_engaged_end` | King near enemy pieces (opposition, attacking a rook or minor piece) |

Results (`results/v3/compare_r2f.md`, `ablate_r2f.md`, `drivers_r2f_v3f_six.md`):

- **v3f vs v3: +0.0007 [0.0003, 0.0012] with 44 features instead of 47.** That is a tie in
  practice. The endgame is fully recovered (1.748 vs 1.748); the middlegame is 0.001 worse.
- **`king_engaged_end`:** removal cost 0.0017; top-3 reason in 4.8% of positions, as often as
  `king_pawn_dist_end`. Its weight grows through the endgame types: queen +0.10, rook +0.15,
  minor piece +0.28. When it is dropped, its weight goes to `mobility` and `king_pressure`,
  not to `king_centre_end`, so it is not a duplicate.
- `pop_gap` 0.0004 and `rook_seventh_active` 0.0009, as in round 2.

**Decision: freeze v3f as the feature set** for the calculation question and latent styles.
