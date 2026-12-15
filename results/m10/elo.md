# M10: playing strength of the model bots

1,080 games: every bot against Stockfish 19 anchors (sf1320, sf1600, sf2000; UCI_LimitStrength, 0.1 s per move, so anchor Elos are nominal) and against every other bot. Bots sample their moves. Ratings: joint Bradley-Terry MLE on the Elo scale with the anchors fixed and a weak N(1500, 1000²) prior; 90% bootstrap over games (200 resamples).

| model | band | Elo | 90% interval | games | score | score vs Stockfish |
| --- | --- | --- | --- | --- | --- | --- |
| v1 | 1000 | 884 | [795, 950] | 114 | 0.14 | 0.05 |
| v1 | 1600 | 1037 | [971, 1102] | 114 | 0.25 | 0.12 |
| v1 | 2200 | 898 | [818, 964] | 114 | 0.14 | 0.10 |
| calc_1 | 1000 | 1007 | [945, 1065] | 114 | 0.23 | 0.00 |
| calc_1 | 1600 | 1118 | [1048, 1174] | 114 | 0.33 | 0.07 |
| calc_1 | 2200 | 1224 | [1170, 1284] | 114 | 0.43 | 0.08 |
| calc_2 | 1000 | 1047 | [985, 1117] | 114 | 0.26 | 0.07 |
| calc_2 | 1600 | 1294 | [1238, 1361] | 114 | 0.50 | 0.27 |
| calc_2 | 2200 | 1484 | [1416, 1560] | 114 | 0.68 | 0.42 |
| calc_4 | 1000 | 1118 | [1049, 1184] | 114 | 0.33 | 0.12 |
| calc_4 | 1600 | 1379 | [1309, 1437] | 114 | 0.59 | 0.15 |
| calc_4 | 2200 | 1469 | [1407, 1534] | 114 | 0.67 | 0.30 |
| calc_10 | 1000 | 1076 | [998, 1131] | 114 | 0.29 | 0.13 |
| calc_10 | 1600 | 1411 | [1325, 1505] | 114 | 0.62 | 0.30 |
| calc_10 | 2200 | 1558 | [1491, 1630] | 114 | 0.75 | 0.47 |

Game endings: CHECKMATE 908, THREEFOLD_REPETITION 73, FIFTY_MOVES 37, STALEMATE 35, MAX_PLIES 16, INSUFFICIENT_MATERIAL 11.

Figure: elo.png.
