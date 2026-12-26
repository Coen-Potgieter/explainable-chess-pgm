# Final evaluation, full_test positions (docs/design.md §3.14)

56,000 positions, new data. Every model fitted on the whole training split (420,000 positions; B searches on the cloud). Both variants are two-stage (leaf evaluator frozen). fixed: the official v3f weights (hierarchical, six cells) held fixed, only B's own parameters fitted (the final model, without careless). refit weights: root weights per band refitted together with B's parameters (ablation). careless rows: ablation. v3f = weights per band, maximum likelihood, on the training split. NLL / top-k weighted by `w` unless marked; gain = NLL improvement over v3f, 90% intervals resampling games.

| model                                              |    nll |   top1 |   top3 |   nll (unweighted) |   top1 (unweighted) |   gain vs v3f |       lo |       hi |
|:---------------------------------------------------|-------:|-------:|-------:|-------------------:|--------------------:|--------------:|---------:|---------:|
| v3f                                                | 2.0837 | 0.3909 | 0.6654 |             2.0589 |              0.3936 |      nan      | nan      | nan      |
| refit weights: v3f + B                             | 1.9406 | 0.4221 | 0.7032 |             1.921  |              0.4236 |        0.1431 |   0.1387 |   0.1477 |
| refit weights: v3f + B + careless                  | 1.9169 | 0.4265 | 0.7054 |             1.8986 |              0.4279 |        0.1668 |   0.1621 |   0.1716 |
| fixed: official v3f + B                            | 1.9487 | 0.4271 | 0.7059 |             1.9234 |              0.4314 |        0.1349 |   0.1305 |   0.1391 |
| fixed: official v3f + B + careless                 | 1.9347 | 0.4284 | 0.7051 |             1.9093 |              0.4323 |        0.1489 |   0.1444 |   0.1532 |
| official v3f (hierarchical, six cells, full train) | 2.0502 | 0.3993 | 0.6735 |             2.0219 |              0.4035 |        0.0335 |   0.0315 |   0.0353 |
| Maia-1 (matched net)                               | 1.4875 | 0.5185 | 0.8009 |             1.4679 |              0.5229 |        0.5961 |   0.5877 |   0.6041 |

## NLL by phase (unweighted within phase) and top-1

| model                                              |   nll opening |   nll middlegame |   nll endgame |   top1 opening |   top1 middlegame |   top1 endgame |
|:---------------------------------------------------|--------------:|-----------------:|--------------:|---------------:|------------------:|---------------:|
| v3f                                                |        2.0189 |           2.1674 |        1.8362 |         0.414  |            0.3772 |         0.4009 |
| refit weights: v3f + B                             |        1.9432 |           1.9912 |        1.6882 |         0.4097 |            0.4216 |         0.4546 |
| refit weights: v3f + B + careless                  |        1.9291 |           1.9616 |        1.6705 |         0.4145 |            0.426  |         0.4581 |
| fixed: official v3f + B                            |        1.9326 |           2.02   |        1.6429 |         0.4322 |            0.4146 |         0.4756 |
| fixed: official v3f + B + careless                 |        1.922  |           2.0056 |        1.6228 |         0.4333 |            0.4167 |         0.4732 |
| official v3f (hierarchical, six cells, full train) |        1.9805 |           2.145  |        1.7618 |         0.4243 |            0.3807 |         0.4276 |
| Maia-1 (matched net)                               |        1.5069 |           1.5361 |        1.2099 |         0.5058 |            0.5102 |         0.589  |

## NLL by band (weighted)

| model                                              |   1000 |   1200 |   1400 |   1600 |   1800 |   2000 |   2200 |
|:---------------------------------------------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| v3f                                                | 2.1168 | 2.1002 | 2.0894 | 2.076  | 2.0862 | 2.0561 | 2.0609 |
| refit weights: v3f + B                             | 2.0296 | 1.9991 | 1.9729 | 1.9405 | 1.9297 | 1.8798 | 1.8324 |
| refit weights: v3f + B + careless                  | 2.0046 | 1.9686 | 1.946  | 1.9089 | 1.9095 | 1.8642 | 1.8164 |
| fixed: official v3f + B                            | 2.026  | 1.9983 | 1.9684 | 1.9429 | 1.932  | 1.8992 | 1.8742 |
| fixed: official v3f + B + careless                 | 2.0183 | 1.9844 | 1.9548 | 1.9279 | 1.9204 | 1.8856 | 1.8518 |
| official v3f (hierarchical, six cells, full train) | 2.0828 | 2.0716 | 2.0533 | 2.0435 | 2.0499 | 2.0235 | 2.0266 |
| Maia-1 (matched net)                               | 1.5875 | 1.5431 | 1.5115 | 1.4811 | 1.4746 | 1.3986 | 1.4162 |

## Top-1 by band (weighted)

| model                                              |   1000 |   1200 |   1400 |   1600 |   1800 |   2000 |   2200 |
|:---------------------------------------------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| v3f                                                | 0.3875 | 0.3937 | 0.3971 | 0.402  | 0.3832 | 0.3852 | 0.3877 |
| refit weights: v3f + B                             | 0.4083 | 0.4116 | 0.4168 | 0.4351 | 0.4184 | 0.4264 | 0.438  |
| refit weights: v3f + B + careless                  | 0.413  | 0.4184 | 0.4221 | 0.4408 | 0.4206 | 0.4316 | 0.4391 |
| fixed: official v3f + B                            | 0.4138 | 0.4245 | 0.4285 | 0.4304 | 0.423  | 0.4332 | 0.4367 |
| fixed: official v3f + B + careless                 | 0.4126 | 0.4254 | 0.4283 | 0.4301 | 0.4247 | 0.4365 | 0.4411 |
| official v3f (hierarchical, six cells, full train) | 0.3996 | 0.4018 | 0.4026 | 0.4116 | 0.3873 | 0.3951 | 0.3968 |
| Maia-1 (matched net)                               | 0.493  | 0.5113 | 0.5147 | 0.5221 | 0.5166 | 0.5408 | 0.5309 |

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

