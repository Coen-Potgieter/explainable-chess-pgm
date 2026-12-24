# Variant B (principles looked ahead) vs A and Stockfish, on top of v3f

M10 subsample: train 10,500, validation 7,000. Per-band weights, L2 1e-4. B uses the frozen v3f depth-0 evaluator (new-data HIER fit) without swing/threat/mate_threat at the leaves; τ_b, β_b and π_b fitted per band. gain = NLL improvement over v3f (positive = better), 90% interval resampling games.

| model                 |    nll |   nll_opening |   nll_middlegame |   nll_endgame |   gain_vs_v3f |       lo |       hi |
|:----------------------|-------:|--------------:|-----------------:|--------------:|--------------:|---------:|---------:|
| v3f                   | 2.1467 |        2.1759 |           2.1651 |        1.8797 |      nan      | nan      | nan      |
| A_d1+d2+d3 additive   | 2.1035 |        2.1439 |           2.1183 |        1.811  |        0.0433 |   0.0302 |   0.0565 |
| B_d1full additive     | 2.0858 |        2.1547 |           2.0855 |        1.7741 |        0.061  |   0.0522 |   0.07   |
| B_d1full mixture      | 2.0499 |        2.1327 |           2.0372 |        1.7656 |        0.0968 |   0.0863 |   0.1081 |
| B_d1cand additive     | 2.0824 |        2.1579 |           2.0792 |        1.7624 |        0.0643 |   0.0554 |   0.0727 |
| B_d1cand mixture      | 2.0586 |        2.1349 |           2.0512 |        1.7653 |        0.0881 |   0.0788 |   0.0983 |
| B_d2cand additive     | 2.0635 |        2.1382 |           2.0565 |        1.774  |        0.0833 |   0.0736 |   0.0931 |
| B_d2cand mixture      | 2.038  |        2.1204 |           2.0259 |        1.7505 |        0.1088 |   0.0979 |   0.1206 |
| B_d1+d2 cand additive | 2.0609 |        2.1381 |           2.0537 |        1.7622 |        0.0858 |   0.076  |   0.096  |
| B_d1+d2 cand mixture  | 2.0336 |        2.117  |           2.0214 |        1.7433 |        0.1131 |   0.1019 |   0.1251 |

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

| model                 |   band |   tau |   iterations |   beta_1 |    pi_0 |    pi_1 |   beta_2 |    pi_2 |
|:----------------------|-------:|------:|-------------:|---------:|--------:|--------:|---------:|--------:|
| B_d1full additive     |   1000 | 1.578 |          101 |    0.514 | nan     | nan     |  nan     | nan     |
| B_d1full additive     |   1200 | 1.309 |          101 |    0.58  | nan     | nan     |  nan     | nan     |
| B_d1full additive     |   1400 | 1.173 |          101 |    0.535 | nan     | nan     |  nan     | nan     |
| B_d1full additive     |   1600 | 2.103 |          101 |    0.646 | nan     | nan     |  nan     | nan     |
| B_d1full additive     |   1800 | 0.429 |          101 |    0.551 | nan     | nan     |  nan     | nan     |
| B_d1full additive     |   2000 | 0.442 |          101 |    0.536 | nan     | nan     |  nan     | nan     |
| B_d1full additive     |   2200 | 0.464 |          101 |    0.677 | nan     | nan     |  nan     | nan     |
| B_d1full mixture      |   1000 | 1.054 |          148 |    1.474 |   0.579 |   0.421 |  nan     | nan     |
| B_d1full mixture      |   1200 | 0.662 |          148 |    1.968 |   0.574 |   0.426 |  nan     | nan     |
| B_d1full mixture      |   1400 | 0.782 |          148 |    1.635 |   0.506 |   0.494 |  nan     | nan     |
| B_d1full mixture      |   1600 | 1.543 |          148 |    1.198 |   0.347 |   0.653 |  nan     | nan     |
| B_d1full mixture      |   1800 | 0.495 |          148 |    1.713 |   0.469 |   0.531 |  nan     | nan     |
| B_d1full mixture      |   2000 | 0.757 |          148 |    1.463 |   0.355 |   0.645 |  nan     | nan     |
| B_d1full mixture      |   2200 | 0.722 |          148 |    1.126 |   0.231 |   0.769 |  nan     | nan     |
| B_d1cand additive     |   1000 | 1.636 |          108 |    0.366 | nan     | nan     |  nan     | nan     |
| B_d1cand additive     |   1200 | 1.296 |          108 |    0.447 | nan     | nan     |  nan     | nan     |
| B_d1cand additive     |   1400 | 1.093 |          108 |    0.405 | nan     | nan     |  nan     | nan     |
| B_d1cand additive     |   1600 | 1.909 |          108 |    0.456 | nan     | nan     |  nan     | nan     |
| B_d1cand additive     |   1800 | 0.75  |          108 |    0.407 | nan     | nan     |  nan     | nan     |
| B_d1cand additive     |   2000 | 1.233 |          108 |    0.419 | nan     | nan     |  nan     | nan     |
| B_d1cand additive     |   2200 | 1.534 |          108 |    0.512 | nan     | nan     |  nan     | nan     |
| B_d1cand mixture      |   1000 | 1.269 |          109 |    0.924 |   0.535 |   0.465 |  nan     | nan     |
| B_d1cand mixture      |   1200 | 1.176 |          109 |    1.33  |   0.589 |   0.411 |  nan     | nan     |
| B_d1cand mixture      |   1400 | 1.126 |          109 |    1.083 |   0.526 |   0.474 |  nan     | nan     |
| B_d1cand mixture      |   1600 | 1.358 |          109 |    1.026 |   0.487 |   0.513 |  nan     | nan     |
| B_d1cand mixture      |   1800 | 0.748 |          109 |    1.245 |   0.594 |   0.406 |  nan     | nan     |
| B_d1cand mixture      |   2000 | 1.156 |          109 |    0.981 |   0.376 |   0.624 |  nan     | nan     |
| B_d1cand mixture      |   2200 | 1.263 |          109 |    0.841 |   0.288 |   0.712 |  nan     | nan     |
| B_d2cand additive     |   1000 | 1.784 |           78 |    0.357 | nan     | nan     |  nan     | nan     |
| B_d2cand additive     |   1200 | 1.733 |           78 |    0.432 | nan     | nan     |  nan     | nan     |
| B_d2cand additive     |   1400 | 1.389 |           78 |    0.411 | nan     | nan     |  nan     | nan     |
| B_d2cand additive     |   1600 | 2.137 |           78 |    0.458 | nan     | nan     |  nan     | nan     |
| B_d2cand additive     |   1800 | 1.572 |           78 |    0.428 | nan     | nan     |  nan     | nan     |
| B_d2cand additive     |   2000 | 1.387 |           78 |    0.413 | nan     | nan     |  nan     | nan     |
| B_d2cand additive     |   2200 | 1.787 |           78 |    0.487 | nan     | nan     |  nan     | nan     |
| B_d2cand mixture      |   1000 | 1.066 |          127 |    1.16  |   0.613 |   0.387 |  nan     | nan     |
| B_d2cand mixture      |   1200 | 1.177 |          127 |    1.259 |   0.553 |   0.447 |  nan     | nan     |
| B_d2cand mixture      |   1400 | 1.37  |          127 |    0.876 |   0.431 |   0.569 |  nan     | nan     |
| B_d2cand mixture      |   1600 | 1.194 |          127 |    1.131 |   0.52  |   0.48  |  nan     | nan     |
| B_d2cand mixture      |   1800 | 0.788 |          127 |    1.175 |   0.536 |   0.464 |  nan     | nan     |
| B_d2cand mixture      |   2000 | 1.099 |          127 |    0.906 |   0.335 |   0.665 |  nan     | nan     |
| B_d2cand mixture      |   2200 | 1.208 |          127 |    0.844 |   0.305 |   0.695 |  nan     | nan     |
| B_d1+d2 cand additive |   1000 | 1.612 |           68 |    0.122 | nan     | nan     |    0.268 | nan     |
| B_d1+d2 cand additive |   1200 | 1.338 |           68 |    0.197 | nan     | nan     |    0.282 | nan     |
| B_d1+d2 cand additive |   1400 | 1.192 |           68 |    0.128 | nan     | nan     |    0.318 | nan     |
| B_d1+d2 cand additive |   1600 | 1.862 |           68 |    0.138 | nan     | nan     |    0.356 | nan     |
| B_d1+d2 cand additive |   1800 | 0.974 |           68 |    0.134 | nan     | nan     |    0.32  | nan     |
| B_d1+d2 cand additive |   2000 | 1.097 |           68 |    0.117 | nan     | nan     |    0.329 | nan     |
| B_d1+d2 cand additive |   2200 | 1.496 |           68 |    0.166 | nan     | nan     |    0.369 | nan     |
| B_d1+d2 cand mixture  |   1000 | 1.036 |          154 |    1.143 |   0.579 |   0.098 |  nan     |   0.323 |
| B_d1+d2 cand mixture  |   1200 | 1.016 |          154 |    1.394 |   0.539 |   0.144 |  nan     |   0.317 |
| B_d1+d2 cand mixture  |   1400 | 1.216 |          154 |    0.921 |   0.407 |   0.175 |  nan     |   0.418 |
| B_d1+d2 cand mixture  |   1600 | 1.215 |          154 |    0.869 |   0.341 |   0.158 |  nan     |   0.5   |
| B_d1+d2 cand mixture  |   1800 | 0.615 |          154 |    1.181 |   0.489 |   0.118 |  nan     |   0.392 |
| B_d1+d2 cand mixture  |   2000 | 0.891 |          154 |    1.007 |   0.306 |   0.202 |  nan     |   0.492 |
| B_d1+d2 cand mixture  |   2200 | 0.959 |          154 |    0.887 |   0.251 |   0.207 |  nan     |   0.542 |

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

