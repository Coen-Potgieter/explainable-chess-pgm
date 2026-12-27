# Variant B mixtures: NLL, top-1 and top-3 (M10 subsample, validation 7,000 positions)

`scripts/topk_b.py`: refit as fit_b.py; every legal move scored with the full mixture probability. Ties share credit.

| model                  |    nll |   top1 |   top3 |   iterations |
|:-----------------------|-------:|-------:|-------:|-------------:|
| v3f                    | 2.1467 | 0.3752 | 0.6516 |          nan |
| B_d2_rd6c_fv12 mixture | 2.0217 | 0.4028 | 0.6792 |          148 |

