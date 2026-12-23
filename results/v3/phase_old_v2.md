# Phase schemes (old_v2: data/processed, features v2)

Validation, 27,760 positions; train 225,350. HIER_v2 recipe per scheme. dnll = scheme minus 'three' (negative = better), 90% interval resampling games. Training positions per six-scheme cell: mid_queens 99,677, opening 81,518, mid_noqueens 27,590, end_rook 9,745, end_minor 5,800, end_queen 1,020.

| model   |    nll |   top1 |   top3 |   nll_opening |   nll_middlegame |   nll_endgame |   mle_nll |   cells |   seconds |     dnll |   dnll_lo |   dnll_hi |
|:--------|-------:|-------:|-------:|--------------:|-----------------:|--------------:|----------:|--------:|----------:|---------:|----------:|----------:|
| three   | 2.1872 | 0.3572 | 0.6413 |        2.3062 |           2.1705 |        1.7531 |    2.1896 |       3 |       858 | nan      |  nan      |  nan      |
| none    | 2.2351 | 0.3438 | 0.6234 |        2.3697 |           2.1957 |        1.8941 |    2.2351 |       1 |       785 |   0.0479 |    0.0442 |    0.0512 |
| six     | 2.1814 | 0.3594 | 0.643  |        2.3058 |           2.1613 |        1.748  |    2.188  |       6 |       479 |  -0.0058 |   -0.0073 |   -0.004  |

