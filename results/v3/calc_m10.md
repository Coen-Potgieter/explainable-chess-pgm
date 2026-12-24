# v2 vs v3 features, with and without depth-10 calculation (M10 subsample)

`scripts/compare_calc_v3.py`. The M10 recipe: per-band MLE, no phase cells, L2 1e-4, trained on
10,500 and scored on 7,000 old-data validation positions with Stockfish scores. `calc_10` adds M10's
two calculation features, pawns lost vs the best move at depth 10 and a ≥ 3-pawn loss indicator.
The v2 row reproduces M10's "v1" (2.2488) exactly.

| model | NLL | top-1 | opening | middlegame | endgame |
| --- | --- | --- | --- | --- | --- |
| v2 | 2.2488 | 34.2% | 2.409 | 2.197 | 1.903 |
| v2 + calc_10 (M10) | 2.0542 | 40.4% | 2.218 | 1.993 | 1.756 |
| v3 without popularity | 2.2250 | 34.8% | 2.376 | 2.176 | 1.892 |
| v3 without popularity + calc_10 | 2.0393 | 40.5% | 2.194 | 1.981 | 1.757 |
| v3 | 2.1490 | 37.4% | 2.176 | 2.168 | 1.887 |
| v3 + calc_10 | 1.9796 | 43.0% | 2.041 | 1.972 | 1.752 |

Paired gains (nats, positive = second better, 90% interval resampling games):

| from → to | gain |
| --- | --- |
| v2 → v3 | +0.100 [0.085, 0.113] |
| v2 → v3 without popularity | +0.024 [0.015, 0.033] |
| v2 → v2 + calc_10 | +0.195 [0.176, 0.211] |
| v3 → v3 + calc_10 | +0.169 [0.152, 0.184] |
| v2 + calc_10 → v3 + calc_10 | +0.075 [0.064, 0.085] |
| v2 → v3 + calc_10 | +0.269 [0.250, 0.290] |
