# Variant B mixtures: NLL, top-1 and top-3 (M10 subsample, validation 7,000 positions)

`scripts/topk_b.py`: refit as fit_b.py; every legal move scored with the full mixture probability. Ties share credit.

| model                                                         |    nll |   top1 |   top3 |   iterations |
|:--------------------------------------------------------------|-------:|-------:|-------:|-------------:|
| v3f                                                           | 2.1467 | 0.3752 | 0.6516 |          nan |
| B_d4_rd6c_fv12 mixture                                        | 1.9982 | 0.413  | 0.691  |          118 |
| B_d1_rd6c_fv12+d2_rd6c_fv12+d3_rd6c_fv12+d4_rd6c_fv12 mixture | 1.9853 | 0.4156 | 0.6951 |          223 |

