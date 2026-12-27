# Variant B mixtures: NLL, top-1 and top-3 (M10 subsample, validation 7,000 positions)

`scripts/topk_b.py`: refit as fit_b.py; every legal move scored with the full mixture probability. Ties share credit.

| model                                  |    nll |   top1 |   top3 |   iterations |
|:---------------------------------------|-------:|-------:|-------:|-------------:|
| v3f                                    | 2.1467 | 0.3752 | 0.6516 |          nan |
| B_d1full mixture                       | 2.0499 | 0.3973 | 0.6739 |          148 |
| B_d2full mixture                       | 2.0124 | 0.4034 | 0.6824 |          156 |
| B_d3ab mixture                         | 1.9979 | 0.4106 | 0.6916 |          116 |
| B_d4ab mixture                         | 1.9801 | 0.4102 | 0.6936 |          106 |
| B_d5ab mixture                         | 1.9704 | 0.4161 | 0.7016 |          125 |
| B_d1full+d2full+d3ab+d4ab+d5ab mixture | 1.9653 | 0.4181 | 0.7034 |          239 |

