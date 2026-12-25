# Variant B (principles looked ahead) vs A and Stockfish, on top of v3f

M10 subsample: train 10,500, validation 7,000. Per-band weights, L2 1e-4. B uses the frozen v3f depth-0 evaluator (new-data HIER fit) without swing/threat/mate_threat at the leaves; τ_b, β_b and π_b fitted per band. gain = NLL improvement over v3f (positive = better), 90% interval resampling games.

| model                  |    nll |   nll_opening |   nll_middlegame |   nll_endgame |   gain_vs_v3f |       lo |       hi |
|:-----------------------|-------:|--------------:|-----------------:|--------------:|--------------:|---------:|---------:|
| v3f                    | 2.1467 |        2.1759 |           2.1651 |        1.8797 |      nan      | nan      | nan      |
| A_d1+d2+d3 additive    | 2.1035 |        2.1439 |           2.1183 |        1.811  |        0.0433 |   0.0302 |   0.0565 |
| B_d2full mixture       | 2.0124 |        2.1006 |           1.9927 |        1.7545 |        0.1344 |   0.1222 |   0.1472 |
| B_d2_rf_fv12 mixture   | 2.0177 |        2.108  |           1.9983 |        1.7482 |        0.1291 |   0.1165 |   0.1417 |
| B_d2_rd6c_fv12 mixture | 2.0217 |        2.1134 |           2.0026 |        1.7444 |        0.125  |   0.1126 |   0.1366 |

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

| model                  |   band |   tau |   iterations |   beta_1 |   pi_0 |   pi_1 |
|:-----------------------|-------:|------:|-------------:|---------:|-------:|-------:|
| B_d2full mixture       |   1000 | 0.679 |          156 |    1.845 |  0.553 |  0.447 |
| B_d2full mixture       |   1200 | 0.759 |          156 |    1.792 |  0.412 |  0.588 |
| B_d2full mixture       |   1400 | 0.772 |          156 |    1.467 |  0.384 |  0.616 |
| B_d2full mixture       |   1600 | 1.571 |          156 |    1.323 |  0.253 |  0.747 |
| B_d2full mixture       |   1800 | 0.547 |          156 |    1.701 |  0.351 |  0.649 |
| B_d2full mixture       |   2000 | 0.612 |          156 |    1.598 |  0.249 |  0.751 |
| B_d2full mixture       |   2200 | 0.602 |          156 |    1.267 |  0.177 |  0.823 |
| B_d2_rf_fv12 mixture   |   1000 | 0.844 |          141 |    1.542 |  0.533 |  0.467 |
| B_d2_rf_fv12 mixture   |   1200 | 0.848 |          141 |    1.736 |  0.452 |  0.548 |
| B_d2_rf_fv12 mixture   |   1400 | 0.985 |          141 |    1.502 |  0.482 |  0.518 |
| B_d2_rf_fv12 mixture   |   1600 | 1.688 |          141 |    1.315 |  0.284 |  0.716 |
| B_d2_rf_fv12 mixture   |   1800 | 0.611 |          141 |    1.904 |  0.49  |  0.51  |
| B_d2_rf_fv12 mixture   |   2000 | 0.879 |          141 |    1.584 |  0.342 |  0.658 |
| B_d2_rf_fv12 mixture   |   2200 | 0.843 |          141 |    1.244 |  0.247 |  0.753 |
| B_d2_rd6c_fv12 mixture |   1000 | 0.698 |          148 |    1.423 |  0.524 |  0.476 |
| B_d2_rd6c_fv12 mixture |   1200 | 0.911 |          148 |    1.78  |  0.488 |  0.512 |
| B_d2_rd6c_fv12 mixture |   1400 | 0.773 |          148 |    1.445 |  0.482 |  0.518 |
| B_d2_rd6c_fv12 mixture |   1600 | 1.696 |          148 |    1.195 |  0.306 |  0.694 |
| B_d2_rd6c_fv12 mixture |   1800 | 0.511 |          148 |    1.778 |  0.476 |  0.524 |
| B_d2_rd6c_fv12 mixture |   2000 | 0.784 |          148 |    1.463 |  0.314 |  0.686 |
| B_d2_rd6c_fv12 mixture |   2200 | 0.687 |          148 |    1.202 |  0.239 |  0.761 |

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

