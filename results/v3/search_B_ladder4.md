# Variant B (principles looked ahead) vs A and Stockfish, on top of v3f

M10 subsample: train 10,500, validation 7,000. Per-band weights, L2 1e-4. B uses the frozen v3f depth-0 evaluator (new-data HIER fit) without swing/threat/mate_threat at the leaves; τ_b, β_b and π_b fitted per band. gain = NLL improvement over v3f (positive = better), 90% interval resampling games.

| model                                                         |    nll |   nll_opening |   nll_middlegame |   nll_endgame |   gain_vs_v3f |       lo |       hi |
|:--------------------------------------------------------------|-------:|--------------:|-----------------:|--------------:|--------------:|---------:|---------:|
| v3f                                                           | 2.1467 |        2.1759 |           2.1651 |        1.8797 |      nan      | nan      | nan      |
| A_d1+d2+d3 additive                                           | 2.1035 |        2.1439 |           2.1183 |        1.811  |        0.0433 |   0.0302 |   0.0565 |
| B_d1_rd6c_fv12 mixture                                        | 2.0499 |        2.1327 |           2.0373 |        1.7655 |        0.0968 |   0.0867 |   0.1072 |
| B_d2_rd6c_fv12 mixture                                        | 2.0217 |        2.1134 |           2.0026 |        1.7444 |        0.125  |   0.1129 |   0.1365 |
| B_d3_rd6c_fv12 mixture                                        | 2.0126 |        2.1097 |           1.9903 |        1.7333 |        0.1342 |   0.1213 |   0.1459 |
| B_d4_rd6c_fv12 mixture                                        | 1.9982 |        2.0955 |           1.9767 |        1.7133 |        0.1485 |   0.1358 |   0.1623 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12+d4_rd6c_fv12 mixture | 1.9853 |        2.0853 |           1.9621 |        1.6993 |        0.1614 |   0.1475 |   0.1751 |

## A and Stockfish on the same positions (results/v3/search_A.md)

| model   |    nll |   gain_vs_v3f |       lo |       hi |
|:--------|-------:|--------------:|---------:|---------:|
| v3f     | 2.1467 |      nan      | nan      | nan      |
| A_d1    | 2.1274 |        0.0194 |   0.0089 |   0.0305 |
| A_d2    | 2.1074 |        0.0394 |   0.0285 |   0.0496 |
| A_d3    | 2.1014 |        0.0453 |   0.0317 |   0.0567 |
| SF_d1   | 2.0093 |        0.1374 |   0.1238 |   0.1502 |
| SF_d2   | 1.9782 |        0.1686 |   0.1561 |   0.1827 |
| SF_d4   | 1.9819 |        0.1649 |   0.1502 |   0.1799 |
| SF_d6   | 1.9791 |        0.1676 |   0.1527 |   0.1839 |
| SF_d10  | 1.9774 |        0.1694 |   0.1514 |   0.1847 |

## Fitted parameters by band

| model                                                         |   band |   tau |   iterations |   beta_1 |   pi_0 |   pi_1 |    pi_2 |    pi_3 |    pi_4 |
|:--------------------------------------------------------------|-------:|------:|-------------:|---------:|-------:|-------:|--------:|--------:|--------:|
| B_d1_rd6c_fv12 mixture                                        |   1000 | 1.055 |          145 |    1.478 |  0.579 |  0.421 | nan     | nan     | nan     |
| B_d1_rd6c_fv12 mixture                                        |   1200 | 0.661 |          145 |    1.976 |  0.575 |  0.425 | nan     | nan     | nan     |
| B_d1_rd6c_fv12 mixture                                        |   1400 | 0.782 |          145 |    1.637 |  0.506 |  0.494 | nan     | nan     | nan     |
| B_d1_rd6c_fv12 mixture                                        |   1600 | 1.538 |          145 |    1.2   |  0.348 |  0.652 | nan     | nan     | nan     |
| B_d1_rd6c_fv12 mixture                                        |   1800 | 0.495 |          145 |    1.714 |  0.469 |  0.531 | nan     | nan     | nan     |
| B_d1_rd6c_fv12 mixture                                        |   2000 | 0.756 |          145 |    1.462 |  0.354 |  0.646 | nan     | nan     | nan     |
| B_d1_rd6c_fv12 mixture                                        |   2200 | 0.719 |          145 |    1.126 |  0.231 |  0.769 | nan     | nan     | nan     |
| B_d2_rd6c_fv12 mixture                                        |   1000 | 0.698 |          148 |    1.423 |  0.524 |  0.476 | nan     | nan     | nan     |
| B_d2_rd6c_fv12 mixture                                        |   1200 | 0.911 |          148 |    1.78  |  0.488 |  0.512 | nan     | nan     | nan     |
| B_d2_rd6c_fv12 mixture                                        |   1400 | 0.773 |          148 |    1.445 |  0.482 |  0.518 | nan     | nan     | nan     |
| B_d2_rd6c_fv12 mixture                                        |   1600 | 1.696 |          148 |    1.195 |  0.306 |  0.694 | nan     | nan     | nan     |
| B_d2_rd6c_fv12 mixture                                        |   1800 | 0.511 |          148 |    1.778 |  0.476 |  0.524 | nan     | nan     | nan     |
| B_d2_rd6c_fv12 mixture                                        |   2000 | 0.784 |          148 |    1.463 |  0.314 |  0.686 | nan     | nan     | nan     |
| B_d2_rd6c_fv12 mixture                                        |   2200 | 0.687 |          148 |    1.202 |  0.239 |  0.761 | nan     | nan     | nan     |
| B_d3_rd6c_fv12 mixture                                        |   1000 | 0.808 |          114 |    1.136 |  0.45  |  0.55  | nan     | nan     | nan     |
| B_d3_rd6c_fv12 mixture                                        |   1200 | 0.859 |          114 |    1.803 |  0.511 |  0.489 | nan     | nan     | nan     |
| B_d3_rd6c_fv12 mixture                                        |   1400 | 1.039 |          114 |    1.299 |  0.432 |  0.568 | nan     | nan     | nan     |
| B_d3_rd6c_fv12 mixture                                        |   1600 | 1.307 |          114 |    1.136 |  0.288 |  0.712 | nan     | nan     | nan     |
| B_d3_rd6c_fv12 mixture                                        |   1800 | 0.546 |          114 |    1.862 |  0.49  |  0.51  | nan     | nan     | nan     |
| B_d3_rd6c_fv12 mixture                                        |   2000 | 0.719 |          114 |    1.587 |  0.329 |  0.671 | nan     | nan     | nan     |
| B_d3_rd6c_fv12 mixture                                        |   2200 | 0.649 |          114 |    1.109 |  0.154 |  0.846 | nan     | nan     | nan     |
| B_d4_rd6c_fv12 mixture                                        |   1000 | 0.777 |          118 |    1.148 |  0.464 |  0.536 | nan     | nan     | nan     |
| B_d4_rd6c_fv12 mixture                                        |   1200 | 0.877 |          118 |    1.815 |  0.537 |  0.463 | nan     | nan     | nan     |
| B_d4_rd6c_fv12 mixture                                        |   1400 | 0.894 |          118 |    1.332 |  0.485 |  0.515 | nan     | nan     | nan     |
| B_d4_rd6c_fv12 mixture                                        |   1600 | 1.336 |          118 |    1.07  |  0.269 |  0.731 | nan     | nan     | nan     |
| B_d4_rd6c_fv12 mixture                                        |   1800 | 0.757 |          118 |    1.354 |  0.383 |  0.617 | nan     | nan     | nan     |
| B_d4_rd6c_fv12 mixture                                        |   2000 | 0.853 |          118 |    1.371 |  0.311 |  0.689 | nan     | nan     | nan     |
| B_d4_rd6c_fv12 mixture                                        |   2200 | 0.762 |          118 |    1.11  |  0.155 |  0.845 | nan     | nan     | nan     |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12+d4_rd6c_fv12 mixture |   1000 | 0.478 |          223 |    1.765 |  0.509 |  0.101 |   0.16  |   0.032 |   0.197 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12+d4_rd6c_fv12 mixture |   1200 | 0.662 |          223 |    2.228 |  0.466 |  0.129 |   0.104 |   0.07  |   0.23  |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12+d4_rd6c_fv12 mixture |   1400 | 0.553 |          223 |    1.935 |  0.464 |  0.168 |   0.077 |   0.103 |   0.187 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12+d4_rd6c_fv12 mixture |   1600 | 0.932 |          223 |    1.112 |  0.126 |  0.194 |   0.027 |   0.131 |   0.522 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12+d4_rd6c_fv12 mixture |   1800 | 0.516 |          223 |    1.707 |  0.293 |  0.205 |   0.104 |   0.072 |   0.325 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12+d4_rd6c_fv12 mixture |   2000 | 0.541 |          223 |    1.82  |  0.248 |  0.153 |   0.094 |   0.188 |   0.318 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12+d4_rd6c_fv12 mixture |   2200 | 0.482 |          223 |    1.317 |  0.092 |  0.182 |   0.02  |   0.135 |   0.572 |

## A additive check: aversion per pawn lost at each depth (raw weights)

|   band |   per_pawn_d1 |   per_pawn_d2 |   per_pawn_d3 |
|-------:|--------------:|--------------:|--------------:|
|   1000 |        -0.285 |         0.078 |        -0.171 |
|   1200 |        -0.166 |         0.034 |        -0.385 |
|   1400 |        -0.339 |        -0.027 |        -0.14  |
|   1600 |        -0.256 |        -0.393 |        -0.26  |
|   1800 |        -0.366 |        -0.297 |        -0.265 |
|   2000 |        -0.258 |        -0.174 |        -0.801 |
|   2200 |        -0.357 |        -0.034 |        -1.06  |

