# Feature sets (new, scheme six)

Validation; dnll = set minus v2 (negative = better), 90% interval resampling games.

| model   |    nll |   top1 |   top3 |   nll_opening |   nll_middlegame |   nll_endgame |   features |   seconds |     dnll |   dnll_lo |   dnll_hi |
|:--------|-------:|-------:|-------:|--------------:|-----------------:|--------------:|-----------:|----------:|---------:|----------:|----------:|
| v2      | 2.1509 | 0.3661 | 0.6502 |        2.3134 |           2.1511 |        1.7576 |         34 |      1615 | nan      |  nan      |  nan      |
| v3base  | 2.1646 | 0.3659 | 0.6456 |        2.3247 |           2.1653 |        1.7743 |         35 |      1584 |   0.0138 |    0.0111 |    0.0163 |
| v3      | 2.0446 | 0.4019 | 0.6764 |        1.9783 |           2.1402 |        1.7483 |         47 |      2356 |  -0.1062 |   -0.1109 |   -0.1021 |

