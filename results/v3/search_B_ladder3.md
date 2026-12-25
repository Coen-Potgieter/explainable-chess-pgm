# Variant B (principles looked ahead) vs A and Stockfish, on top of v3f

M10 subsample: train 10,500, validation 7,000. Per-band weights, L2 1e-4. B uses the frozen v3f depth-0 evaluator (new-data HIER fit) without swing/threat/mate_threat at the leaves; τ_b, β_b and π_b fitted per band. gain = NLL improvement over v3f (positive = better), 90% interval resampling games.

| model                                            |    nll |   nll_opening |   nll_middlegame |   nll_endgame |   gain_vs_v3f |       lo |       hi |
|:-------------------------------------------------|-------:|--------------:|-----------------:|--------------:|--------------:|---------:|---------:|
| v3f                                              | 2.1467 |        2.1759 |           2.1651 |        1.8797 |      nan      | nan      | nan      |
| A_d1+d2+d3 additive                              | 2.1035 |        2.1439 |           2.1183 |        1.811  |        0.0433 |   0.0302 |   0.0565 |
| B_d1full mixture                                 | 2.0499 |        2.1327 |           2.0372 |        1.7656 |        0.0968 |   0.0867 |   0.1072 |
| B_d2full mixture                                 | 2.0124 |        2.1006 |           1.9927 |        1.7545 |        0.1344 |   0.1217 |   0.1474 |
| B_d1_rd6c_fv12 mixture                           | 2.0499 |        2.1327 |           2.0373 |        1.7655 |        0.0968 |   0.0852 |   0.1075 |
| B_d2_rd6c_fv12 mixture                           | 2.0217 |        2.1134 |           2.0026 |        1.7444 |        0.125  |   0.114  |   0.1371 |
| B_d3_rd6c_fv12 mixture                           | 2.0126 |        2.1097 |           1.9903 |        1.7333 |        0.1342 |   0.1219 |   0.1463 |
| B_d1+d2 full mixture                             | 2.01   |        2.0981 |           1.991  |        1.7486 |        0.1367 |   0.1234 |   0.1497 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12 mixture | 2.0007 |        2.098  |           1.9783 |        1.7218 |        0.146  |   0.1332 |   0.1591 |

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

| model                                            |   band |   tau |   iterations |   beta_1 |   pi_0 |   pi_1 |    pi_2 |    pi_3 |
|:-------------------------------------------------|-------:|------:|-------------:|---------:|-------:|-------:|--------:|--------:|
| B_d1full mixture                                 |   1000 | 1.054 |          148 |    1.474 |  0.579 |  0.421 | nan     | nan     |
| B_d1full mixture                                 |   1200 | 0.662 |          148 |    1.968 |  0.574 |  0.426 | nan     | nan     |
| B_d1full mixture                                 |   1400 | 0.782 |          148 |    1.635 |  0.506 |  0.494 | nan     | nan     |
| B_d1full mixture                                 |   1600 | 1.543 |          148 |    1.198 |  0.347 |  0.653 | nan     | nan     |
| B_d1full mixture                                 |   1800 | 0.495 |          148 |    1.713 |  0.469 |  0.531 | nan     | nan     |
| B_d1full mixture                                 |   2000 | 0.757 |          148 |    1.463 |  0.355 |  0.645 | nan     | nan     |
| B_d1full mixture                                 |   2200 | 0.722 |          148 |    1.126 |  0.231 |  0.769 | nan     | nan     |
| B_d2full mixture                                 |   1000 | 0.679 |          156 |    1.845 |  0.553 |  0.447 | nan     | nan     |
| B_d2full mixture                                 |   1200 | 0.759 |          156 |    1.792 |  0.412 |  0.588 | nan     | nan     |
| B_d2full mixture                                 |   1400 | 0.772 |          156 |    1.467 |  0.384 |  0.616 | nan     | nan     |
| B_d2full mixture                                 |   1600 | 1.571 |          156 |    1.323 |  0.253 |  0.747 | nan     | nan     |
| B_d2full mixture                                 |   1800 | 0.547 |          156 |    1.701 |  0.351 |  0.649 | nan     | nan     |
| B_d2full mixture                                 |   2000 | 0.612 |          156 |    1.598 |  0.249 |  0.751 | nan     | nan     |
| B_d2full mixture                                 |   2200 | 0.602 |          156 |    1.267 |  0.177 |  0.823 | nan     | nan     |
| B_d1_rd6c_fv12 mixture                           |   1000 | 1.055 |          145 |    1.478 |  0.579 |  0.421 | nan     | nan     |
| B_d1_rd6c_fv12 mixture                           |   1200 | 0.661 |          145 |    1.976 |  0.575 |  0.425 | nan     | nan     |
| B_d1_rd6c_fv12 mixture                           |   1400 | 0.782 |          145 |    1.637 |  0.506 |  0.494 | nan     | nan     |
| B_d1_rd6c_fv12 mixture                           |   1600 | 1.538 |          145 |    1.2   |  0.348 |  0.652 | nan     | nan     |
| B_d1_rd6c_fv12 mixture                           |   1800 | 0.495 |          145 |    1.714 |  0.469 |  0.531 | nan     | nan     |
| B_d1_rd6c_fv12 mixture                           |   2000 | 0.756 |          145 |    1.462 |  0.354 |  0.646 | nan     | nan     |
| B_d1_rd6c_fv12 mixture                           |   2200 | 0.719 |          145 |    1.126 |  0.231 |  0.769 | nan     | nan     |
| B_d2_rd6c_fv12 mixture                           |   1000 | 0.698 |          148 |    1.423 |  0.524 |  0.476 | nan     | nan     |
| B_d2_rd6c_fv12 mixture                           |   1200 | 0.911 |          148 |    1.78  |  0.488 |  0.512 | nan     | nan     |
| B_d2_rd6c_fv12 mixture                           |   1400 | 0.773 |          148 |    1.445 |  0.482 |  0.518 | nan     | nan     |
| B_d2_rd6c_fv12 mixture                           |   1600 | 1.696 |          148 |    1.195 |  0.306 |  0.694 | nan     | nan     |
| B_d2_rd6c_fv12 mixture                           |   1800 | 0.511 |          148 |    1.778 |  0.476 |  0.524 | nan     | nan     |
| B_d2_rd6c_fv12 mixture                           |   2000 | 0.784 |          148 |    1.463 |  0.314 |  0.686 | nan     | nan     |
| B_d2_rd6c_fv12 mixture                           |   2200 | 0.687 |          148 |    1.202 |  0.239 |  0.761 | nan     | nan     |
| B_d3_rd6c_fv12 mixture                           |   1000 | 0.808 |          114 |    1.136 |  0.45  |  0.55  | nan     | nan     |
| B_d3_rd6c_fv12 mixture                           |   1200 | 0.859 |          114 |    1.803 |  0.511 |  0.489 | nan     | nan     |
| B_d3_rd6c_fv12 mixture                           |   1400 | 1.039 |          114 |    1.299 |  0.432 |  0.568 | nan     | nan     |
| B_d3_rd6c_fv12 mixture                           |   1600 | 1.307 |          114 |    1.136 |  0.288 |  0.712 | nan     | nan     |
| B_d3_rd6c_fv12 mixture                           |   1800 | 0.546 |          114 |    1.862 |  0.49  |  0.51  | nan     | nan     |
| B_d3_rd6c_fv12 mixture                           |   2000 | 0.719 |          114 |    1.587 |  0.329 |  0.671 | nan     | nan     |
| B_d3_rd6c_fv12 mixture                           |   2200 | 0.649 |          114 |    1.109 |  0.154 |  0.846 | nan     | nan     |
| B_d1+d2 full mixture                             |   1000 | 0.669 |          155 |    1.944 |  0.55  |  0.062 |   0.388 | nan     |
| B_d1+d2 full mixture                             |   1200 | 0.675 |          155 |    2.051 |  0.43  |  0.108 |   0.462 | nan     |
| B_d1+d2 full mixture                             |   1400 | 0.712 |          155 |    1.646 |  0.403 |  0.13  |   0.467 | nan     |
| B_d1+d2 full mixture                             |   1600 | 1.532 |          155 |    1.365 |  0.255 |  0.078 |   0.667 | nan     |
| B_d1+d2 full mixture                             |   1800 | 0.51  |          155 |    1.701 |  0.303 |  0.114 |   0.583 | nan     |
| B_d1+d2 full mixture                             |   2000 | 0.581 |          155 |    1.709 |  0.247 |  0.103 |   0.65  | nan     |
| B_d1+d2 full mixture                             |   2200 | 0.549 |          155 |    1.341 |  0.165 |  0.145 |   0.69  | nan     |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12 mixture |   1000 | 0.554 |          161 |    1.652 |  0.511 |  0.097 |   0.231 |   0.161 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12 mixture |   1200 | 0.678 |          161 |    2.166 |  0.471 |  0.12  |   0.182 |   0.227 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12 mixture |   1400 | 0.637 |          161 |    1.738 |  0.439 |  0.179 |   0.113 |   0.269 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12 mixture |   1600 | 1.178 |          161 |    1.141 |  0.201 |  0.124 |   0.114 |   0.561 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12 mixture |   1800 | 0.477 |          161 |    1.74  |  0.316 |  0.196 |   0.185 |   0.302 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12 mixture |   2000 | 0.57  |          161 |    1.784 |  0.265 |  0.143 |   0.189 |   0.402 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12 mixture |   2200 | 0.482 |          161 |    1.318 |  0.121 |  0.175 |   0.16  |   0.544 |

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

