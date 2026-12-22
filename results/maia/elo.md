# Bot strength on the Lichess scale (anchored on Maia)

1,620 games: the 1,080 M10 games plus 540 against Maia-1 nets (lc0 0.32.1, one node, top policy move). Joint Bradley-Terry MLE on the Elo scale with the Maia nets fixed at the Lichess ratings of Maia's bots (fetched 2026-12-22): maia1100 = maia1 1533 rapid, maia1500 = maia5 1617 rapid, maia1900 = maia9 1727 rapid. Everything else is free, including the Stockfish levels. Weak N(1500, 1000²) prior; 90% bootstrap over games (200 resamples). Blitz- and classical-anchored columns refit with those ratings as anchors.

## Bots

| model | band | Lichess rapid | 90% interval | blitz-anchored | classical-anchored | M10 (Stockfish scale) | games vs Maia | score vs Maia |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | 1000 | 1069 | [1005, 1136] | 913 | 1155 | 884 | 30 | 0.10 |
| v1 | 1600 | 1206 | [1136, 1256] | 1050 | 1292 | 1037 | 30 | 0.12 |
| v1 | 2200 | 1057 | [990, 1107] | 902 | 1143 | 898 | 30 | 0.03 |
| calc_1 | 1000 | 1147 | [1088, 1204] | 991 | 1233 | 1007 | 30 | 0.00 |
| calc_1 | 1600 | 1282 | [1232, 1332] | 1126 | 1368 | 1118 | 30 | 0.15 |
| calc_1 | 2200 | 1390 | [1336, 1447] | 1233 | 1476 | 1224 | 30 | 0.25 |
| calc_2 | 1000 | 1214 | [1146, 1277] | 1058 | 1300 | 1047 | 30 | 0.12 |
| calc_2 | 1600 | 1437 | [1379, 1493] | 1281 | 1523 | 1294 | 30 | 0.22 |
| calc_2 | 2200 | 1632 | [1586, 1688] | 1476 | 1720 | 1484 | 30 | 0.52 |
| calc_4 | 1000 | 1278 | [1216, 1338] | 1122 | 1364 | 1118 | 30 | 0.13 |
| calc_4 | 1600 | 1522 | [1471, 1575] | 1366 | 1609 | 1379 | 30 | 0.33 |
| calc_4 | 2200 | 1622 | [1569, 1669] | 1465 | 1710 | 1469 | 30 | 0.52 |
| calc_10 | 1000 | 1267 | [1191, 1337] | 1111 | 1353 | 1076 | 30 | 0.23 |
| calc_10 | 1600 | 1585 | [1535, 1637] | 1428 | 1672 | 1411 | 30 | 0.53 |
| calc_10 | 2200 | 1693 | [1644, 1750] | 1536 | 1781 | 1558 | 30 | 0.57 |

## Stockfish levels (nominal UCI_Elo at 0.1 s per move) on the Lichess scale

| model | band | Lichess rapid | 90% interval | blitz-anchored | classical-anchored | M10 (Stockfish scale) | games vs Maia | score vs Maia |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stockfish |  | 1465 | [1422, 1519] | 1308 | 1551 | 1320 | 30 | 0.18 |
| stockfish |  | 1747 | [1684, 1807] | 1590 | 1835 | 1600 | 30 | 0.53 |
| stockfish |  | 1995 | [1922, 2084] | 1838 | 2084 | 2000 | 30 | 0.88 |

Caveats: Maia's bots' ratings come from games against humans who chose to play a bot; we assume the bots play the one-node top policy move as replayed here. The anchors span only 1533–1727, so ratings far outside that range are extrapolated through the Elo model.

Figure: elo.png.
