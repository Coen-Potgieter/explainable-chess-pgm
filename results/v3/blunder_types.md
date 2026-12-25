# What kind of blunders does the model find plausible? (diagnostic)

`scripts/blunder_types.py`, candidate final model (B + careless), validation. Up to 40 per band and group; Stockfish depth 16 on the position after the blunder gives the refutation line. Material is from the blunderer's side (P 1, N/B 3, R 5, Q 9); 'material, ply k': first down >= 2 points at ply k of the line (ply 1 = the opponent's reply) and still down at its end. Our search reaches 3 plies after the move.

## How the punishment arrives (percent of blunders)

|                                                        |   material, ply 1 |   material, plies 2-3 |   material, plies 4+ |   mate |   promotion |   no material |   n |
|:-------------------------------------------------------|------------------:|----------------------:|---------------------:|-------:|------------:|--------------:|----:|
| ('excess (model p >= 5%, human avoided)', '1000-1600') |                15 |                     5 |                   28 |      1 |           1 |            51 | 160 |
| ('excess (model p >= 5%, human avoided)', '1800-2200') |                 9 |                     2 |                   40 |      5 |           0 |            44 | 120 |
| ('human blunders (played)', '1000-1600')               |                14 |                    11 |                   28 |      2 |           0 |            44 | 160 |
| ('human blunders (played)', '1800-2200')               |                 4 |                     4 |                   34 |      3 |           0 |            55 | 113 |

## The opponent's first reply (percent) and forks

|                                                        |   capture |   check |   quiet |   fork |
|:-------------------------------------------------------|----------:|--------:|--------:|-------:|
| ('excess (model p >= 5%, human avoided)', '1000-1600') |        56 |       5 |      39 |      9 |
| ('excess (model p >= 5%, human avoided)', '1800-2200') |        50 |       5 |      45 |     10 |
| ('human blunders (played)', '1000-1600')               |        49 |       6 |      44 |     15 |
| ('human blunders (played)', '1800-2200')               |        36 |       8 |      56 |      9 |

## Phase (percent)

|                                                        |   endgame |   middlegame |   opening |
|:-------------------------------------------------------|----------:|-------------:|----------:|
| ('excess (model p >= 5%, human avoided)', '1000-1600') |        10 |           64 |        26 |
| ('excess (model p >= 5%, human avoided)', '1800-2200') |         5 |           80 |        15 |
| ('human blunders (played)', '1000-1600')               |         2 |           66 |        32 |
| ('human blunders (played)', '1800-2200')               |         4 |           83 |        12 |

## Examples: the model's most plausible excess blunders at 1800-2200

|   band | pos_id      | move   |     p | kind               | reply   | fork   | line                                     |
|-------:|:------------|:-------|------:|:-------------------|:--------|:-------|:-----------------------------------------|
|   1800 | 42JcWiS3-25 | f5e4   | 0.704 | no material        | quiet   | False  | e1g1 e8g8 d2d3 e4f5 b1d2 f8c8 c7a7 b8b6  |
|   2000 | EXVhNwkj-16 | d2d4   | 0.627 | no material        | capture | False  | c4e5 d4e5 f6e5 h1e1 g8f6 b1c3 e5c5 f2g3  |
|   1800 | yfeGgxxw-13 | f6d6   | 0.507 | material, plies 4+ | quiet   | False  | d4f5 d6e5 e3c5 g8f6 d5c7 e8d8 c5d6 e5e4  |
|   1800 | mct0hBBg-27 | f8e7   | 0.501 | material, plies 4+ | capture | False  | e5f5 e8g8 g1h3 d8b8 h1d1 e7c5 a3c5 b8b5  |
|   2000 | xrFtBTMO-44 | d3d4   | 0.473 | material, plies 4+ | quiet   | False  | g7h8 g2g3 g8d8 d5e4 f6d4 g1g2 d4c3 b2c3  |
|   2000 | ttzdZWCs-37 | g7f8   | 0.367 | material, plies 4+ | capture | False  | d3g6 d7e6 a1f1 f8e7 e3g5 e7d6 g3f5 d6c5  |
|   1800 | 5tt9kD5X-41 | e5g4   | 0.366 | no material        | quiet   | True   | f6g5 e7c8 f4d6 c8d6 g7e7 e8c6 b1d2 a7a6  |
|   1800 | QS4mKIES-46 | g1f1   | 0.363 | material, plies 4+ | check   | False  | e6h3 f1e1 h3f3 d6d5 g8h8 e1d2 e8e4 d5e4  |
|   1800 | 40lE64rI-86 | c3c4   | 0.301 | material, plies 4+ | quiet   | False  | f4f3 c4c3 f3f2 h3h4 f2f1q h4h5 f1f7 c3d2 |
|   2000 | QUp978AX-37 | f5c2   | 0.265 | mate               | capture | True   | d4g7                                     |
|   2200 | pxESgfVy-67 | f6a1   | 0.255 | material, plies 4+ | quiet   | False  | g1f2 e3e2 h5e2 a1f6 e2g4 g7h6 f4d4 a6c8  |
|   2000 | q522s8xR-71 | b3d2   | 0.241 | mate               | capture | False  | b6b7                                     |

