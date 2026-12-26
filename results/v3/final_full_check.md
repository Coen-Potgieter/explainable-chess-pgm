# Final evaluation, full_check positions (docs/design.md §3.14)

7,000 positions, new data. Every model fitted on the whole training split (420,000 positions; B searches on the cloud). Both variants are two-stage (leaf evaluator frozen). fixed: the official v3f weights (hierarchical, six cells) held fixed, only B's own parameters fitted (the final model, without careless). refit weights: root weights per band refitted together with B's parameters (ablation). careless rows: ablation. v3f = weights per band, maximum likelihood, on the training split. NLL / top-k weighted by `w` unless marked; gain = NLL improvement over v3f, 90% intervals resampling games.

| model                                              |    nll |   top1 |   top3 |   nll (unweighted) |   top1 (unweighted) |   gain vs v3f |       lo |       hi |
|:---------------------------------------------------|-------:|-------:|-------:|-------------------:|--------------------:|--------------:|---------:|---------:|
| v3f                                                | 2.0627 | 0.4005 | 0.6667 |             2.0353 |              0.4041 |      nan      | nan      | nan      |
| refit weights: v3f + B                             | 1.9298 | 0.4194 | 0.6962 |             1.9093 |              0.4219 |        0.1328 |   0.1203 |   0.1449 |
| refit weights: v3f + B + careless                  | 1.9082 | 0.4236 | 0.6997 |             1.8893 |              0.4258 |        0.1544 |   0.1418 |   0.1674 |
| fixed: official v3f + B                            | 1.9324 | 0.4271 | 0.7061 |             1.9071 |              0.4314 |        0.1303 |   0.1183 |   0.1412 |
| fixed: official v3f + B + careless                 | 1.9179 | 0.4295 | 0.7033 |             1.8925 |              0.4334 |        0.1448 |   0.1325 |   0.1566 |
| official v3f (hierarchical, six cells, full train) | 2.0228 | 0.41   | 0.6776 |             1.9914 |              0.4139 |        0.0399 |   0.0344 |   0.0455 |

## NLL by phase (unweighted within phase) and top-1

| model                                              |   nll opening |   nll middlegame |   nll endgame |   top1 opening |   top1 middlegame |   top1 endgame |
|:---------------------------------------------------|--------------:|-----------------:|--------------:|---------------:|------------------:|---------------:|
| v3f                                                |        2.0231 |           2.144  |        1.7535 |         0.4179 |            0.3857 |         0.4311 |
| refit weights: v3f + B                             |        1.9634 |           1.9729 |        1.6368 |         0.4026 |            0.4173 |         0.4687 |
| refit weights: v3f + B + careless                  |        1.9581 |           1.9433 |        1.6175 |         0.4035 |            0.423  |         0.4727 |
| fixed: official v3f + B                            |        1.9479 |           1.9929 |        1.5958 |         0.4229 |            0.417  |         0.4861 |
| fixed: official v3f + B + careless                 |        1.9387 |           1.9771 |        1.5752 |         0.4256 |            0.4205 |         0.483  |
| official v3f (hierarchical, six cells, full train) |        1.9789 |           2.1152 |        1.6682 |         0.4227 |            0.3957 |         0.4489 |

## NLL by band (weighted)

| model                                              |   1000 |   1200 |   1400 |   1600 |   1800 |   2000 |   2200 |
|:---------------------------------------------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| v3f                                                | 2.1252 | 2.0658 | 2.0004 | 2.0765 | 2.0412 | 2.0576 | 2.0741 |
| refit weights: v3f + B                             | 2.0579 | 1.9684 | 1.9025 | 1.9555 | 1.8806 | 1.8962 | 1.8468 |
| refit weights: v3f + B + careless                  | 2.0438 | 1.9376 | 1.8664 | 1.9324 | 1.8695 | 1.8762 | 1.8318 |
| fixed: official v3f + B                            | 2.0458 | 1.9713 | 1.8968 | 1.9501 | 1.8708 | 1.9111 | 1.8797 |
| fixed: official v3f + B + careless                 | 2.0439 | 1.9468 | 1.8751 | 1.9428 | 1.8472 | 1.906  | 1.8622 |
| official v3f (hierarchical, six cells, full train) | 2.0934 | 2.0357 | 1.9602 | 2.0375 | 1.9793 | 2.0166 | 2.0378 |

## Top-1 by band (weighted)

| model                                              |   1000 |   1200 |   1400 |   1600 |   1800 |   2000 |   2200 |
|:---------------------------------------------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| v3f                                                | 0.3862 | 0.4426 | 0.4167 | 0.3923 | 0.42   | 0.3722 | 0.3741 |
| refit weights: v3f + B                             | 0.4028 | 0.4411 | 0.4251 | 0.4118 | 0.4362 | 0.4135 | 0.4063 |
| refit weights: v3f + B + careless                  | 0.4134 | 0.4473 | 0.4268 | 0.4166 | 0.4343 | 0.4173 | 0.4103 |
| fixed: official v3f + B                            | 0.4078 | 0.4611 | 0.4333 | 0.4073 | 0.4571 | 0.4056 | 0.4197 |
| fixed: official v3f + B + careless                 | 0.4056 | 0.4651 | 0.4453 | 0.4128 | 0.4596 | 0.4047 | 0.4152 |
| official v3f (hierarchical, six cells, full train) | 0.3889 | 0.4508 | 0.4221 | 0.3942 | 0.4319 | 0.3837 | 0.3993 |

## Fitted parameters by band

| model                              |   band |   careless share |   its kappa |   no lookahead |   depth 1 |   depth 2 |   depth 3 |   tau |   beta |
|:-----------------------------------|-------:|-----------------:|------------:|---------------:|----------:|----------:|----------:|------:|-------:|
| refit weights: v3f + B             |   1000 |          nan     |     nan     |          0.538 |     0.141 |     0.122 |     0.199 | 0.652 |  1.888 |
| refit weights: v3f + B             |   1200 |          nan     |     nan     |          0.454 |     0.177 |     0.123 |     0.246 | 0.657 |  1.69  |
| refit weights: v3f + B             |   1400 |          nan     |     nan     |          0.412 |     0.174 |     0.116 |     0.298 | 0.629 |  1.642 |
| refit weights: v3f + B             |   1600 |          nan     |     nan     |          0.339 |     0.199 |     0.123 |     0.339 | 0.611 |  1.455 |
| refit weights: v3f + B             |   1800 |          nan     |     nan     |          0.289 |     0.189 |     0.142 |     0.38  | 0.601 |  1.46  |
| refit weights: v3f + B             |   2000 |          nan     |     nan     |          0.226 |     0.197 |     0.152 |     0.425 | 0.546 |  1.467 |
| refit weights: v3f + B             |   2200 |          nan     |     nan     |          0.163 |     0.198 |     0.146 |     0.493 | 0.558 |  1.483 |
| refit weights: v3f + B + careless  |   1000 |            0.164 |       0.256 |          0.515 |     0.144 |     0.122 |     0.219 | 0.725 |  1.874 |
| refit weights: v3f + B + careless  |   1200 |            0.155 |       0.256 |          0.433 |     0.178 |     0.124 |     0.266 | 0.751 |  1.7   |
| refit weights: v3f + B + careless  |   1400 |            0.132 |       0.256 |          0.4   |     0.171 |     0.113 |     0.315 | 0.7   |  1.675 |
| refit weights: v3f + B + careless  |   1600 |            0.109 |       0.256 |          0.326 |     0.2   |     0.12  |     0.354 | 0.662 |  1.496 |
| refit weights: v3f + B + careless  |   1800 |            0.097 |       0.256 |          0.267 |     0.193 |     0.142 |     0.398 | 0.64  |  1.473 |
| refit weights: v3f + B + careless  |   2000 |            0.093 |       0.256 |          0.203 |     0.2   |     0.149 |     0.448 | 0.582 |  1.486 |
| refit weights: v3f + B + careless  |   2200 |            0.085 |       0.256 |          0.148 |     0.203 |     0.144 |     0.505 | 0.564 |  1.526 |
| fixed: official v3f + B            |   1000 |          nan     |     nan     |          0.746 |     0.062 |     0.068 |     0.123 | 0.518 |  2.657 |
| fixed: official v3f + B            |   1200 |          nan     |     nan     |          0.699 |     0.079 |     0.067 |     0.154 | 0.507 |  2.385 |
| fixed: official v3f + B            |   1400 |          nan     |     nan     |          0.671 |     0.073 |     0.06  |     0.195 | 0.479 |  2.246 |
| fixed: official v3f + B            |   1600 |          nan     |     nan     |          0.623 |     0.09  |     0.065 |     0.222 | 0.477 |  1.96  |
| fixed: official v3f + B            |   1800 |          nan     |     nan     |          0.576 |     0.083 |     0.085 |     0.256 | 0.477 |  1.862 |
| fixed: official v3f + B            |   2000 |          nan     |     nan     |          0.54  |     0.085 |     0.084 |     0.291 | 0.454 |  1.88  |
| fixed: official v3f + B            |   2200 |          nan     |     nan     |          0.506 |     0.08  |     0.074 |     0.341 | 0.466 |  1.899 |
| fixed: official v3f + B + careless |   1000 |            0.171 |       3.163 |          0.741 |     0.063 |     0.072 |     0.124 | 0.456 |  3.051 |
| fixed: official v3f + B + careless |   1200 |            0.183 |       3.163 |          0.689 |     0.079 |     0.076 |     0.156 | 0.444 |  2.691 |
| fixed: official v3f + B + careless |   1400 |            0.188 |       3.163 |          0.659 |     0.072 |     0.075 |     0.193 | 0.405 |  2.581 |
| fixed: official v3f + B + careless |   1600 |            0.198 |       3.163 |          0.61  |     0.088 |     0.081 |     0.221 | 0.402 |  2.27  |
| fixed: official v3f + B + careless |   1800 |            0.204 |       3.163 |          0.56  |     0.082 |     0.101 |     0.257 | 0.402 |  2.135 |
| fixed: official v3f + B + careless |   2000 |            0.22  |       3.163 |          0.521 |     0.081 |     0.103 |     0.295 | 0.378 |  2.175 |
| fixed: official v3f + B + careless |   2200 |            0.228 |       3.163 |          0.486 |     0.077 |     0.096 |     0.341 | 0.394 |  2.223 |


## Selection rule (design §3.14)

SELECTION RULE (check): refit weights minus fixed = +0.0025 [-0.0061, +0.0111] nats (switch needs > 0.01 and interval above 0) -> final model: fixed: official v3f + B
