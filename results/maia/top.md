# Sampling vs top-move bots on the Lichess scale

Each bot played each Maia-1 net (1100, 1500, 1900) 10 openings × 2 colours, once sampling its moves and once playing its most likely move (as Maia's bots do); openings are the first 8 plies of random training games (`openings.json`). Joint Bradley-Terry fit over these 1,800 games plus the 1,080 M10 games, Maia fixed at Lichess rapid (maia1100 1533, maia1500 1617, maia1900 1727). 90% bootstrap over games for the gain. Sensitivity columns add the 540 games of 2026-12-22 (lc0 then carried state across games).

| model | band | sampling | top move | gain | 90% interval | score vs Maia (sampling) | score vs Maia (top) | sampling, all games | top, all games |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | 1000 | 1097 | 1365 | +268 | [+178, +382] | 0.08 | 0.19 | 1107 | 1365 |
| v1 | 1600 | 1233 | 1410 | +177 | [+90, +256] | 0.12 | 0.23 | 1232 | 1410 |
| v1 | 2200 | 1092 | 1393 | +301 | [+221, +377] | 0.06 | 0.22 | 1083 | 1393 |
| calc_1 | 1000 | 1187 | 1570 | +383 | [+312, +467] | 0.07 | 0.42 | 1165 | 1570 |
| calc_1 | 1600 | 1314 | 1607 | +293 | [+221, +363] | 0.18 | 0.47 | 1309 | 1607 |
| calc_1 | 2200 | 1405 | 1668 | +262 | [+187, +338] | 0.24 | 0.56 | 1404 | 1668 |
| calc_2 | 1000 | 1240 | 1601 | +361 | [+278, +441] | 0.12 | 0.47 | 1238 | 1601 |
| calc_2 | 1600 | 1452 | 1809 | +357 | [+282, +446] | 0.25 | 0.73 | 1439 | 1809 |
| calc_2 | 2200 | 1614 | 1886 | +272 | [+182, +374] | 0.42 | 0.81 | 1613 | 1886 |
| calc_4 | 1000 | 1282 | 1650 | +368 | [+302, +455] | 0.10 | 0.53 | 1278 | 1650 |
| calc_4 | 1600 | 1528 | 1858 | +330 | [+254, +399] | 0.33 | 0.78 | 1518 | 1858 |
| calc_4 | 2200 | 1619 | 1905 | +286 | [+208, +367] | 0.47 | 0.82 | 1617 | 1905 |
| calc_10 | 1000 | 1295 | 1718 | +423 | [+350, +507] | 0.21 | 0.62 | 1307 | 1718 |
| calc_10 | 1600 | 1554 | 1916 | +362 | [+279, +451] | 0.36 | 0.83 | 1566 | 1916 |
| calc_10 | 2200 | 1733 | 1927 | +193 | [+114, +273] | 0.67 | 0.84 | 1716 | 1927 |
