# Variant B mixtures: NLL, top-1 and top-3 (M10 subsample, validation 7,000 positions)

`scripts/topk_b.py`: refit as fit_b.py; every legal move scored with the full mixture probability. Ties share credit.

| model                                            |    nll |   top1 |   top3 |   iterations |
|:-------------------------------------------------|-------:|-------:|-------:|-------------:|
| v3f                                              | 2.1467 | 0.3752 | 0.6516 |          nan |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12 mixture | 2.0007 | 0.4099 | 0.6916 |          161 |
| B_d3_rd6c_fv12 mixture                           | 2.0126 | 0.4081 | 0.6916 |          114 |

