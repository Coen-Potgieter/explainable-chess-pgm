# Variant B (principles looked ahead) vs A and Stockfish, on top of v3f

M10 subsample: train 10,500, validation 7,000. Per-band weights, L2 1e-4. B uses the frozen v3f depth-0 evaluator (new-data HIER fit) without swing/threat/mate_threat at the leaves; τ_b, β_b and π_b fitted per band. gain = NLL improvement over v3f (positive = better), 90% interval resampling games.

| model                                  |    nll |   nll_opening |   nll_middlegame |   nll_endgame |   gain_vs_v3f |       lo |       hi |
|:---------------------------------------|-------:|--------------:|-----------------:|--------------:|--------------:|---------:|---------:|
| v3f                                    | 2.1467 |        2.1759 |           2.1651 |        1.8797 |      nan      | nan      | nan      |
| A_d1+d2+d3 additive                    | 2.1035 |        2.1439 |           2.1183 |        1.811  |        0.0433 |   0.0302 |   0.0565 |
| B_d1full mixture                       | 2.0499 |        2.1327 |           2.0372 |        1.7656 |        0.0968 |   0.0867 |   0.1072 |
| B_d2full mixture                       | 2.0124 |        2.1006 |           1.9927 |        1.7545 |        0.1344 |   0.1217 |   0.1474 |
| B_d3ab mixture                         | 1.9979 |        2.0945 |           1.9734 |        1.7375 |        0.1489 |   0.1351 |   0.1616 |
| B_d4ab mixture                         | 1.9801 |        2.0773 |           1.9529 |        1.7369 |        0.1666 |   0.1534 |   0.1814 |
| B_d5ab mixture                         | 1.9704 |        2.0703 |           1.9429 |        1.7166 |        0.1763 |   0.1616 |   0.191  |
| B_d1+d2 full mixture                   | 2.01   |        2.0981 |           1.991  |        1.7486 |        0.1367 |   0.1234 |   0.1497 |
| B_d1full+d2full+d3ab+d4ab+d5ab mixture | 1.9653 |        2.0639 |           1.9392 |        1.7076 |        0.1814 |   0.1663 |   0.197  |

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

| model                                  |   band |   tau |   iterations |   beta_1 |   pi_0 |   pi_1 |    pi_2 |    pi_3 |    pi_4 |    pi_5 |
|:---------------------------------------|-------:|------:|-------------:|---------:|-------:|-------:|--------:|--------:|--------:|--------:|
| B_d1full mixture                       |   1000 | 1.054 |          148 |    1.474 |  0.579 |  0.421 | nan     | nan     | nan     | nan     |
| B_d1full mixture                       |   1200 | 0.662 |          148 |    1.968 |  0.574 |  0.426 | nan     | nan     | nan     | nan     |
| B_d1full mixture                       |   1400 | 0.782 |          148 |    1.635 |  0.506 |  0.494 | nan     | nan     | nan     | nan     |
| B_d1full mixture                       |   1600 | 1.543 |          148 |    1.198 |  0.347 |  0.653 | nan     | nan     | nan     | nan     |
| B_d1full mixture                       |   1800 | 0.495 |          148 |    1.713 |  0.469 |  0.531 | nan     | nan     | nan     | nan     |
| B_d1full mixture                       |   2000 | 0.757 |          148 |    1.463 |  0.355 |  0.645 | nan     | nan     | nan     | nan     |
| B_d1full mixture                       |   2200 | 0.722 |          148 |    1.126 |  0.231 |  0.769 | nan     | nan     | nan     | nan     |
| B_d2full mixture                       |   1000 | 0.679 |          156 |    1.845 |  0.553 |  0.447 | nan     | nan     | nan     | nan     |
| B_d2full mixture                       |   1200 | 0.759 |          156 |    1.792 |  0.412 |  0.588 | nan     | nan     | nan     | nan     |
| B_d2full mixture                       |   1400 | 0.772 |          156 |    1.467 |  0.384 |  0.616 | nan     | nan     | nan     | nan     |
| B_d2full mixture                       |   1600 | 1.571 |          156 |    1.323 |  0.253 |  0.747 | nan     | nan     | nan     | nan     |
| B_d2full mixture                       |   1800 | 0.547 |          156 |    1.701 |  0.351 |  0.649 | nan     | nan     | nan     | nan     |
| B_d2full mixture                       |   2000 | 0.612 |          156 |    1.598 |  0.249 |  0.751 | nan     | nan     | nan     | nan     |
| B_d2full mixture                       |   2200 | 0.602 |          156 |    1.267 |  0.177 |  0.823 | nan     | nan     | nan     | nan     |
| B_d3ab mixture                         |   1000 | 0.799 |          116 |    1.567 |  0.494 |  0.506 | nan     | nan     | nan     | nan     |
| B_d3ab mixture                         |   1200 | 0.793 |          116 |    1.835 |  0.445 |  0.555 | nan     | nan     | nan     | nan     |
| B_d3ab mixture                         |   1400 | 0.905 |          116 |    1.448 |  0.39  |  0.61  | nan     | nan     | nan     | nan     |
| B_d3ab mixture                         |   1600 | 1.284 |          116 |    1.274 |  0.239 |  0.761 | nan     | nan     | nan     | nan     |
| B_d3ab mixture                         |   1800 | 0.539 |          116 |    1.789 |  0.388 |  0.612 | nan     | nan     | nan     | nan     |
| B_d3ab mixture                         |   2000 | 0.528 |          116 |    1.811 |  0.296 |  0.704 | nan     | nan     | nan     | nan     |
| B_d3ab mixture                         |   2200 | 0.549 |          116 |    1.229 |  0.116 |  0.884 | nan     | nan     | nan     | nan     |
| B_d4ab mixture                         |   1000 | 0.67  |          106 |    1.749 |  0.513 |  0.487 | nan     | nan     | nan     | nan     |
| B_d4ab mixture                         |   1200 | 0.689 |          106 |    2.04  |  0.48  |  0.52  | nan     | nan     | nan     | nan     |
| B_d4ab mixture                         |   1400 | 0.762 |          106 |    1.596 |  0.441 |  0.559 | nan     | nan     | nan     | nan     |
| B_d4ab mixture                         |   1600 | 0.921 |          106 |    1.504 |  0.329 |  0.671 | nan     | nan     | nan     | nan     |
| B_d4ab mixture                         |   1800 | 0.654 |          106 |    1.652 |  0.338 |  0.662 | nan     | nan     | nan     | nan     |
| B_d4ab mixture                         |   2000 | 0.577 |          106 |    1.782 |  0.281 |  0.719 | nan     | nan     | nan     | nan     |
| B_d4ab mixture                         |   2200 | 0.595 |          106 |    1.34  |  0.108 |  0.892 | nan     | nan     | nan     | nan     |
| B_d5ab mixture                         |   1000 | 0.779 |          125 |    1.671 |  0.512 |  0.488 | nan     | nan     | nan     | nan     |
| B_d5ab mixture                         |   1200 | 0.722 |          125 |    1.934 |  0.457 |  0.543 | nan     | nan     | nan     | nan     |
| B_d5ab mixture                         |   1400 | 0.814 |          125 |    1.525 |  0.396 |  0.604 | nan     | nan     | nan     | nan     |
| B_d5ab mixture                         |   1600 | 0.915 |          125 |    1.576 |  0.368 |  0.632 | nan     | nan     | nan     | nan     |
| B_d5ab mixture                         |   1800 | 0.706 |          125 |    1.623 |  0.334 |  0.666 | nan     | nan     | nan     | nan     |
| B_d5ab mixture                         |   2000 | 0.467 |          125 |    2.063 |  0.32  |  0.68  | nan     | nan     | nan     | nan     |
| B_d5ab mixture                         |   2200 | 0.608 |          125 |    1.434 |  0.113 |  0.887 | nan     | nan     | nan     | nan     |
| B_d1+d2 full mixture                   |   1000 | 0.669 |          155 |    1.944 |  0.55  |  0.062 |   0.388 | nan     | nan     | nan     |
| B_d1+d2 full mixture                   |   1200 | 0.675 |          155 |    2.051 |  0.43  |  0.108 |   0.462 | nan     | nan     | nan     |
| B_d1+d2 full mixture                   |   1400 | 0.712 |          155 |    1.646 |  0.403 |  0.13  |   0.467 | nan     | nan     | nan     |
| B_d1+d2 full mixture                   |   1600 | 1.532 |          155 |    1.365 |  0.255 |  0.078 |   0.667 | nan     | nan     | nan     |
| B_d1+d2 full mixture                   |   1800 | 0.51  |          155 |    1.701 |  0.303 |  0.114 |   0.583 | nan     | nan     | nan     |
| B_d1+d2 full mixture                   |   2000 | 0.581 |          155 |    1.709 |  0.247 |  0.103 |   0.65  | nan     | nan     | nan     |
| B_d1+d2 full mixture                   |   2200 | 0.549 |          155 |    1.341 |  0.165 |  0.145 |   0.69  | nan     | nan     | nan     |
| B_d1full+d2full+d3ab+d4ab+d5ab mixture |   1000 | 0.596 |          239 |    1.95  |  0.498 |  0.018 |   0.106 |   0.026 |   0.206 |   0.145 |
| B_d1full+d2full+d3ab+d4ab+d5ab mixture |   1200 | 0.611 |          239 |    2.278 |  0.44  |  0.046 |   0.098 |   0.028 |   0.152 |   0.236 |
| B_d1full+d2full+d3ab+d4ab+d5ab mixture |   1400 | 0.705 |          239 |    1.701 |  0.373 |  0.036 |   0.151 |   0.019 |   0.035 |   0.385 |
| B_d1full+d2full+d3ab+d4ab+d5ab mixture |   1600 | 0.829 |          239 |    1.208 |  0.103 |  0.038 |   0.028 |   0.1   |   0.383 |   0.35  |
| B_d1full+d2full+d3ab+d4ab+d5ab mixture |   1800 | 0.563 |          239 |    1.783 |  0.274 |  0.053 |   0.163 |   0.017 |   0.198 |   0.295 |
| B_d1full+d2full+d3ab+d4ab+d5ab mixture |   2000 | 0.417 |          239 |    2.214 |  0.258 |  0.054 |   0.107 |   0.032 |   0.073 |   0.476 |
| B_d1full+d2full+d3ab+d4ab+d5ab mixture |   2200 | 0.497 |          239 |    1.495 |  0.086 |  0.051 |   0.009 |   0.01  |   0.2   |   0.643 |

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

