# Elo of the final bot (docs/design.md §3.15)

`scripts/play_final.py`. 3,540 new games: each bot against the three Maia-1 nets (lc0, one node, top policy move) from the 10 openings of `results/maia/openings.json`, both colours. Joint Bradley-Terry fit with all earlier games (3,420: M10, Maia, top-move), Maia fixed at Lichess rapid (maia1100 1533, maia1500 1617, maia1900 1727); 90% bootstrap over games (200 resamples).

| model           |   band | mode     |     elo |      lo |      hi |   games |   score vs Maia |   elo, herohde also anchored |
|:----------------|-------:|:---------|--------:|--------:|--------:|--------:|----------------:|-----------------------------:|
| v3f + B (final) |   1000 | top move | 1613.02 | 1561.26 | 1678.31 |      60 |            0.48 |                      1613.01 |
| v3f + B (final) |   1000 | top-3    | 1436.37 | 1383.83 | 1478.73 |      60 |            0.22 |                      1415.45 |
| v3f + B (final) |   1000 | sampling | 1143.85 | 1072.99 | 1204.46 |      60 |            0.06 |                      1110.47 |
| v3f             |   1000 | top move | 1355.31 | 1261.16 | 1430.67 |      60 |            0.18 |                      1355.31 |
| v3f             |   1000 | sampling | 1089.17 | 1012.22 | 1145.37 |      60 |            0.05 |                      1054.45 |
| v3f + B (final) |   1200 | top move | 1576.27 | 1501.81 | 1645.03 |      60 |            0.43 |                      1576.27 |
| v3f + B (final) |   1200 | top-3    | 1483.43 | 1427.18 | 1533.53 |      60 |            0.29 |                      1464.92 |
| v3f + B (final) |   1200 | sampling | 1195.9  | 1122.16 | 1239.4  |      60 |            0.1  |                      1164.1  |
| v3f             |   1200 | top move | 1374.48 | 1284.79 | 1450.17 |      60 |            0.2  |                      1374.48 |
| v3f             |   1200 | sampling | 1138.21 | 1073.49 | 1198.19 |      60 |            0.12 |                      1104.68 |
| v3f + B (final) |   1400 | top move | 1606.93 | 1551.29 | 1661.8  |      60 |            0.48 |                      1606.93 |
| v3f + B (final) |   1400 | top-3    | 1523.54 | 1472.3  | 1575.14 |      60 |            0.38 |                      1506.99 |
| v3f + B (final) |   1400 | sampling | 1268.04 | 1213.81 | 1313.24 |      60 |            0.12 |                      1238.95 |
| v3f             |   1400 | top move | 1365.05 | 1276.27 | 1429.94 |      60 |            0.19 |                      1365.05 |
| v3f             |   1400 | sampling | 1154.86 | 1086.13 | 1213.73 |      60 |            0.1  |                      1121.79 |
| v3f + B (final) |   1600 | top move | 1667.94 | 1611.53 | 1726.66 |      60 |            0.56 |                      1667.93 |
| v3f + B (final) |   1600 | top-3    | 1530.9  | 1489.85 | 1576.14 |      60 |            0.32 |                      1514.7  |
| v3f + B (final) |   1600 | sampling | 1276.41 | 1228.9  | 1324.76 |      60 |            0.12 |                      1247.67 |
| v3f             |   1600 | top move | 1456.65 | 1385.59 | 1512.3  |      60 |            0.28 |                      1456.65 |
| v3f             |   1600 | sampling | 1195.9  | 1133.14 | 1242.75 |      60 |            0.1  |                      1164.1  |
| v3f + B (final) |   1800 | top move | 1758.22 | 1697.58 | 1826.03 |      60 |            0.68 |                      1758.22 |
| v3f + B (final) |   1800 | top-3    | 1598.94 | 1540.68 | 1656.07 |      60 |            0.47 |                      1585.69 |
| v3f + B (final) |   1800 | sampling | 1407.25 | 1359.44 | 1456.15 |      60 |            0.24 |                      1384.82 |
| v3f             |   1800 | top move | 1519.11 | 1459.48 | 1577.37 |      60 |            0.36 |                      1519.11 |
| v3f             |   1800 | sampling | 1224.21 | 1163.06 | 1280.7  |      60 |            0.14 |                      1193.4  |
| v3f + B (final) |   2000 | top move | 1765.15 | 1709.02 | 1825.77 |      60 |            0.68 |                      1765.15 |
| v3f + B (final) |   2000 | top-3    | 1591.17 | 1539.21 | 1645.57 |      60 |            0.42 |                      1577.61 |
| v3f + B (final) |   2000 | sampling | 1359.07 | 1308.85 | 1396.72 |      60 |            0.2  |                      1334.18 |
| v3f             |   2000 | top move | 1463.99 | 1403.26 | 1532.13 |      60 |            0.29 |                      1463.98 |
| v3f             |   2000 | sampling | 1219.61 | 1162.06 | 1272.24 |      60 |            0.08 |                      1188.64 |
| v3f + B (final) |   2200 | top move | 1724.77 | 1672.83 | 1782.87 |      60 |            0.63 |                      1724.77 |
| v3f + B (final) |   2200 | top-3    | 1655.52 | 1604.45 | 1712.88 |      60 |            0.48 |                      1644.32 |
| v3f + B (final) |   2200 | sampling | 1407.25 | 1365.79 | 1459.02 |      60 |            0.18 |                      1384.82 |
| v3f             |   2200 | top move | 1463.99 | 1372.7  | 1533.84 |      60 |            0.29 |                      1463.98 |
| v3f             |   2200 | sampling | 1154.86 | 1097.51 | 1210.23 |      60 |            0.09 |                      1121.79 |

## Hypotheses

- H41: top-move final bot, 2200 minus 1000: +112 [+27, +181]
- H42: top-move final minus v3f, averaged over bands: +245 [+208, +286]; by band: 1000 +258, 1200 +202, 1400 +242, 1600 +211, 1800 +239, 2000 +301, 2200 +261
- H43: final bot spread 1000 to 2200: top move +112, sampling +263
- Top-3 (demo default, descriptive): spread 1000 to 2200 +219

## Anchor sensitivity (herohde's fixed-ply bots)

Consistency: their ratings estimated from the Maia-anchored fit vs their Lichess rapid ratings.

| bot        |   Lichess rapid |   Maia-anchored estimate |      lo |      hi |   score vs Maia |   games vs Maia |
|:-----------|----------------:|-------------------------:|--------:|--------:|----------------:|----------------:|
| sargon1    |            1246 |                  1242.52 | 1210.18 | 1272.39 |            0.13 |              60 |
| bernstein2 |            1184 |                  1280.2  | 1252.16 | 1308.4  |            0.11 |              60 |
| turochamp1 |            1370 |                  1399.42 | 1366.19 | 1425.89 |            0.27 |              60 |

Refit with them also fixed at their Lichess ratings: our bots move by -15 on average (range -35 to +0); column 'elo, herohde also anchored' above.

Caveats: the Maia anchors span 1533–1727, so ratings far outside are extrapolated; Maia's Lichess bots are assumed to play the one-node top policy move; herohde's bots run with assumed flags, from current source, and part of their Lichess ratings comes from bot opponents.

