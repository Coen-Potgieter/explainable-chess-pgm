# Drop-one / drop-group ablation (r2, set v3r, scheme six)

Validation; dnll = model without the feature(s) minus the full v3r model (positive = the feature helps). SVI 400 steps per fit.

| model                      |    nll |   top1 |   top3 |   nll_opening |   nll_middlegame |   nll_endgame |     dnll |   dnll_lo |   dnll_hi |   seconds |
|:---------------------------|-------:|-------:|-------:|--------------:|-----------------:|--------------:|---------:|----------:|----------:|----------:|
| full                       | 2.0476 | 0.4002 | 0.6759 |        1.979  |           2.1418 |        1.7641 | nan      |  nan      |  nan      |       nan |
| drop m_pop_gap             | 2.0481 | 0.4003 | 0.6756 |        1.9806 |           2.1418 |        1.7642 |   0.0005 |    0.0002 |    0.0007 |       938 |
| drop s_minor_balance       | 2.0477 | 0.4003 | 0.6756 |        1.979  |           2.1418 |        1.7642 |   0      |   -0.0001 |    0.0001 |       809 |
| drop s_minor_x_locks       | 2.0477 | 0.4004 | 0.6756 |        1.979  |           2.1418 |        1.7641 |   0      |   -0.0001 |    0.0002 |       658 |
| drop s_minor_x_pawns       | 2.0477 | 0.4003 | 0.6757 |        1.9791 |           2.1418 |        1.7642 |   0      |   -0.0001 |    0.0001 |       573 |
| drop s_rook_seventh_active | 2.0486 | 0.4006 | 0.6758 |        1.9791 |           2.143  |        1.7654 |   0.0009 |    0.0005 |    0.0013 |       562 |
| drop s_king_exposure_q     | 2.0478 | 0.4003 | 0.6758 |        1.9792 |           2.1418 |        1.7647 |   0.0001 |   -0      |    0.0003 |       553 |
| drop group:popularity      | 2.1224 | 0.3719 | 0.6526 |        2.2328 |           2.1416 |        1.7636 |   0.0748 |    0.0718 |    0.0779 |       578 |
| drop group:king_safety     | 2.0532 | 0.4001 | 0.6743 |        1.9804 |           2.1484 |        1.7751 |   0.0056 |    0.0047 |    0.0064 |       505 |
| drop group:minor_balance   | 2.0478 | 0.4006 | 0.6755 |        1.9792 |           2.1419 |        1.7644 |   0.0002 |    0      |    0.0004 |       525 |

