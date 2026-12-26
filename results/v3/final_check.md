# Final evaluation, check positions (docs/design.md §3.14)

7,000 positions, new data. FINAL = official v3f weights (full training split, hierarchical, six cells) held fixed + B + careless, B's parameters fitted on 20,000 new training positions. Rows without 'official' refit their weights on those 20,000 (the B development recipe). Maia: pretrained. NLL / top-k weighted by `w` (v3 protocol) unless marked; gain = NLL improvement over v3f refit on 20k, 90% intervals resampling games.

| model                                              |    nll |   top1 |   top3 |   nll (unweighted) |   top1 (unweighted) |   gain vs v3f |       lo |       hi |
|:---------------------------------------------------|-------:|-------:|-------:|-------------------:|--------------------:|--------------:|---------:|---------:|
| v3f                                                | 2.0694 | 0.3989 | 0.6631 |             2.042  |              0.4024 |      nan      | nan      | nan      |
| v3f + B                                            | 1.9378 | 0.4142 | 0.6957 |             1.9175 |              0.4166 |        0.1316 |   0.119  |   0.144  |
| v3f + B + careless (weights refit on 20k)          | 1.9163 | 0.4198 | 0.6967 |             1.8978 |              0.4219 |        0.1531 |   0.1404 |   0.1661 |
| official v3f + B                                   | 1.9327 | 0.426  | 0.7051 |             1.9074 |              0.4298 |        0.1367 |   0.125  |   0.148  |
| FINAL: official v3f + B + careless                 | 1.9181 | 0.4303 | 0.7026 |             1.8927 |              0.4341 |        0.1512 |   0.139  |   0.1632 |
| official v3f (hierarchical, six cells, full train) | 2.0228 | 0.41   | 0.6776 |             1.9914 |              0.4139 |        0.0466 |   0.0405 |   0.0528 |

## NLL by phase (unweighted within phase) and top-1

| model                                              |   nll opening |   nll middlegame |   nll endgame |   top1 opening |   top1 middlegame |   top1 endgame |
|:---------------------------------------------------|--------------:|-----------------:|--------------:|---------------:|------------------:|---------------:|
| v3f                                                |        2.0279 |           2.151  |        1.7629 |         0.4112 |            0.3859 |         0.4326 |
| v3f + B                                            |        1.9706 |           1.9805 |        1.6484 |         0.3904 |            0.4145 |         0.4687 |
| v3f + B + careless (weights refit on 20k)          |        1.9704 |           1.9489 |        1.6278 |         0.3945 |            0.421  |         0.4727 |
| official v3f + B                                   |        1.949  |           1.9931 |        1.595  |         0.417  |            0.4182 |         0.4845 |
| FINAL: official v3f + B + careless                 |        1.9398 |           1.9772 |        1.5744 |         0.4252 |            0.4216 |         0.4845 |
| official v3f (hierarchical, six cells, full train) |        1.9789 |           2.1152 |        1.6682 |         0.4227 |            0.3957 |         0.4489 |

## NLL by band (weighted)

| model                                              |   1000 |   1200 |   1400 |   1600 |   1800 |   2000 |   2200 |
|:---------------------------------------------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| v3f                                                | 2.1335 | 2.0657 | 1.9981 | 2.0806 | 2.0581 | 2.0694 | 2.083  |
| v3f + B                                            | 2.0679 | 1.9679 | 1.9057 | 1.9605 | 1.8906 | 1.9081 | 1.8629 |
| v3f + B + careless (weights refit on 20k)          | 2.0562 | 1.9406 | 1.8689 | 1.9382 | 1.8826 | 1.8856 | 1.8425 |
| official v3f + B                                   | 2.0477 | 1.9714 | 1.8975 | 1.9495 | 1.8698 | 1.9118 | 1.8801 |
| FINAL: official v3f + B + careless                 | 2.0458 | 1.9482 | 1.8754 | 1.9425 | 1.8458 | 1.9052 | 1.8629 |
| official v3f (hierarchical, six cells, full train) | 2.0934 | 2.0357 | 1.9602 | 2.0375 | 1.9793 | 2.0166 | 2.0378 |

## Top-1 by band (weighted)

| model                                              |   1000 |   1200 |   1400 |   1600 |   1800 |   2000 |   2200 |
|:---------------------------------------------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| v3f                                                | 0.3847 | 0.4375 | 0.4165 | 0.394  | 0.4188 | 0.372  | 0.3691 |
| v3f + B                                            | 0.3999 | 0.4387 | 0.4192 | 0.3951 | 0.4357 | 0.4083 | 0.4045 |
| v3f + B + careless (weights refit on 20k)          | 0.409  | 0.4562 | 0.4253 | 0.3884 | 0.4332 | 0.4131 | 0.4154 |
| official v3f + B                                   | 0.3964 | 0.4596 | 0.4333 | 0.4115 | 0.4542 | 0.4103 | 0.4185 |
| FINAL: official v3f + B + careless                 | 0.4082 | 0.4665 | 0.4423 | 0.4116 | 0.4602 | 0.4046 | 0.4206 |
| official v3f (hierarchical, six cells, full train) | 0.3889 | 0.4508 | 0.4221 | 0.3942 | 0.4319 | 0.3837 | 0.3993 |

## Fitted shares by band (final model)

|   band |   careless share |   no lookahead |   depth 1 |   depth 2 |   depth 3 |   tau |   beta |
|-------:|-----------------:|---------------:|----------:|----------:|----------:|------:|-------:|
|   1000 |            0.164 |          0.723 |     0.033 |     0.105 |     0.139 | 0.495 |  3.099 |
|   1200 |            0.156 |          0.687 |     0.071 |     0.07  |     0.171 | 0.55  |  2.335 |
|   1400 |            0.186 |          0.647 |     0.069 |     0.048 |     0.236 | 0.423 |  2.527 |
|   1600 |            0.2   |          0.575 |     0.132 |     0.077 |     0.216 | 0.328 |  2.077 |
|   1800 |            0.21  |          0.531 |     0.094 |     0.095 |     0.28  | 0.415 |  1.958 |
|   2000 |            0.2   |          0.523 |     0.087 |     0.122 |     0.267 | 0.421 |  2.228 |
|   2200 |            0.229 |          0.471 |     0.143 |     0.101 |     0.285 | 0.347 |  2.283 |

