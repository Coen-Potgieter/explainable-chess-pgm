# Phase schemes (new_v3: data/v3/processed, features v3)

Validation, 56,000 positions; train 420,000. HIER_v2 recipe per scheme. dnll = scheme minus 'three' (negative = better), 90% interval resampling games. Training positions per six-scheme cell: mid_queens 165,386, opening 137,624, end_rook 47,881, mid_noqueens 38,010, end_minor 25,908, end_queen 5,191.

| model   |    nll |   top1 |   top3 |   nll_opening |   nll_middlegame |   nll_endgame |   mle_nll |   cells |   seconds |     dnll |   dnll_lo |   dnll_hi |
|:--------|-------:|-------:|-------:|--------------:|-----------------:|--------------:|----------:|--------:|----------:|---------:|----------:|----------:|
| three   | 2.0526 | 0.4017 | 0.6761 |        1.9785 |           2.1505 |        1.7639 |    2.057  |       3 |      2024 | nan      |  nan      |  nan      |
| none    | 2.0811 | 0.3954 | 0.6681 |        2.0109 |           2.169  |        1.8301 |    2.0813 |       1 |      2464 |   0.0285 |    0.0267 |    0.0302 |
| six     | 2.0446 | 0.4019 | 0.6764 |        1.9783 |           2.1402 |        1.7483 |    2.0553 |       6 |      1396 |  -0.008  |   -0.009  |   -0.007  |

