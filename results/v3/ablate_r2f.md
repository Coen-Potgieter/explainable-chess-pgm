# Drop-one / drop-group ablation (r2f, set v3f, scheme six)

Validation; dnll = model without the feature(s) minus the full v3f model (positive = the feature helps). SVI 400 steps per fit.

| model                      |    nll |   top1 |   top3 |   nll_opening |   nll_middlegame |   nll_endgame |     dnll |   dnll_lo |   dnll_hi |   seconds |
|:---------------------------|-------:|-------:|-------:|--------------:|-----------------:|--------------:|---------:|----------:|----------:|----------:|
| full                       | 2.0462 | 0.4011 | 0.6762 |        1.9794 |           2.142  |        1.7504 | nan      |  nan      |  nan      |       nan |
| drop s_king_engaged_end    | 2.0479 | 0.4006 | 0.6753 |        1.9794 |           2.1419 |        1.7648 |   0.0017 |    0.0013 |    0.0021 |       784 |
| drop m_pop_gap             | 2.0467 | 0.4012 | 0.6758 |        1.9809 |           2.142  |        1.7503 |   0.0004 |    0.0002 |    0.0007 |       817 |
| drop s_rook_seventh_active | 2.0472 | 0.4014 | 0.6759 |        1.9795 |           2.1432 |        1.7519 |   0.0009 |    0.0005 |    0.0013 |       712 |
| drop group:popularity      | 2.1215 | 0.3727 | 0.6533 |        2.235  |           2.1418 |        1.7498 |   0.0753 |    0.0723 |    0.0785 |       520 |
| drop group:king_safety     | 2.0509 | 0.4012 | 0.6748 |        1.9808 |           2.1485 |        1.7544 |   0.0047 |    0.0039 |    0.0054 |       537 |

