# Final test-split results

Fitted on train; hyperparameters fixed on validation; test used once. NLL intervals are 90% bootstrap intervals over positions.

| model              |    nll |   top1 |   top3 |   nll_q05 |   nll_q95 |     n |
|:-------------------|-------:|-------:|-------:|----------:|----------:|------:|
| B0_uniform         | 3.3077 | 0.0505 | 0.1449 |    3.3011 |    3.3142 | 26890 |
| B1_material        | 2.8853 | 0.1749 | 0.3034 |    2.8731 |    2.8974 | 26890 |
| T_tactical         | 2.4483 | 0.3022 | 0.5218 |    2.4339 |    2.4623 | 26890 |
| P_principle        | 2.9568 | 0.1805 | 0.3953 |    2.9455 |    2.9679 | 26890 |
| TP_full            | 2.2325 | 0.3449 | 0.6214 |    2.2188 |    2.247  | 26890 |
| TPx_full_phase     | 2.1884 | 0.3573 | 0.6381 |    2.174  |    2.202  | 26890 |
| HIER_v2_plugin     | 2.1859 | 0.3597 | 0.6394 |    2.1714 |    2.2006 | 26890 |
| HIER_v2_predictive | 2.1855 | 0.3597 | 0.6394 |    2.1704 |    2.2    | 26890 |

Expected calibration error of HIER_v2_plugin over all legal moves: 0.0043

## by_band

| model          | band_label   |    nll |   top1 |   top3 |    n |
|:---------------|:-------------|-------:|-------:|-------:|-----:|
| B0_uniform     | 1000-1199    | 3.2768 | 0.0535 | 0.1534 | 3920 |
| B0_uniform     | 1200-1399    | 3.2917 | 0.0517 | 0.1484 | 3820 |
| B0_uniform     | 1400-1599    | 3.3092 | 0.0504 | 0.1452 | 4090 |
| B0_uniform     | 1600-1799    | 3.305  | 0.0514 | 0.1471 | 3480 |
| B0_uniform     | 1800-1999    | 3.2992 | 0.052  | 0.149  | 3970 |
| B0_uniform     | 2000-2199    | 3.3469 | 0.0464 | 0.1335 | 3540 |
| B0_uniform     | 2200-2399    | 3.3272 | 0.0478 | 0.1373 | 4070 |
| T_tactical     | 1000-1199    | 2.4396 | 0.3183 | 0.5464 | 3920 |
| T_tactical     | 1200-1399    | 2.4666 | 0.3081 | 0.5222 | 3820 |
| T_tactical     | 1400-1599    | 2.4688 | 0.299  | 0.5114 | 4090 |
| T_tactical     | 1600-1799    | 2.4422 | 0.3173 | 0.5295 | 3480 |
| T_tactical     | 1800-1999    | 2.4229 | 0.2988 | 0.5239 | 3970 |
| T_tactical     | 2000-2199    | 2.4284 | 0.2983 | 0.5124 | 3540 |
| T_tactical     | 2200-2399    | 2.4663 | 0.278  | 0.5078 | 4070 |
| P_principle    | 1000-1199    | 2.9373 | 0.1765 | 0.4165 | 3920 |
| P_principle    | 1200-1399    | 2.9413 | 0.1822 | 0.4122 | 3820 |
| P_principle    | 1400-1599    | 2.9708 | 0.1743 | 0.3838 | 4090 |
| P_principle    | 1600-1799    | 2.9663 | 0.1813 | 0.3931 | 3480 |
| P_principle    | 1800-1999    | 2.9357 | 0.188  | 0.4018 | 3970 |
| P_principle    | 2000-2199    | 2.9678 | 0.1902 | 0.3863 | 3540 |
| P_principle    | 2200-2399    | 2.9786 | 0.1728 | 0.3737 | 4070 |
| TP_full        | 1000-1199    | 2.2449 | 0.3515 | 0.6402 | 3920 |
| TP_full        | 1200-1399    | 2.2614 | 0.3395 | 0.6225 | 3820 |
| TP_full        | 1400-1599    | 2.2508 | 0.3434 | 0.6113 | 4090 |
| TP_full        | 1600-1799    | 2.218  | 0.3599 | 0.6245 | 3480 |
| TP_full        | 1800-1999    | 2.2068 | 0.3393 | 0.6243 | 3970 |
| TP_full        | 2000-2199    | 2.1958 | 0.352  | 0.6135 | 3540 |
| TP_full        | 2200-2399    | 2.2442 | 0.3316 | 0.6139 | 4070 |
| HIER_v2_plugin | 1000-1199    | 2.2167 | 0.3598 | 0.646  | 3920 |
| HIER_v2_plugin | 1200-1399    | 2.2166 | 0.3585 | 0.6398 | 3820 |
| HIER_v2_plugin | 1400-1599    | 2.2091 | 0.3587 | 0.632  | 4090 |
| HIER_v2_plugin | 1600-1799    | 2.1687 | 0.3673 | 0.6444 | 3480 |
| HIER_v2_plugin | 1800-1999    | 2.1568 | 0.3588 | 0.6404 | 3970 |
| HIER_v2_plugin | 2000-2199    | 2.1401 | 0.3698 | 0.6355 | 3540 |
| HIER_v2_plugin | 2200-2399    | 2.1871 | 0.3472 | 0.6382 | 4070 |

## by_phase

| model          | phase      |    nll |   top1 |   top3 |     n |
|:---------------|:-----------|-------:|-------:|-------:|------:|
| B0_uniform     | endgame    | 2.5228 | 0.1038 | 0.2986 |  2093 |
| B0_uniform     | middlegame | 3.3598 | 0.0508 | 0.1437 | 15140 |
| B0_uniform     | opening    | 3.396  | 0.0384 | 0.1134 |  9657 |
| T_tactical     | endgame    | 1.9863 | 0.3436 | 0.6053 |  2093 |
| T_tactical     | middlegame | 2.285  | 0.3606 | 0.6014 | 15140 |
| T_tactical     | opening    | 2.8045 | 0.2016 | 0.3788 |  9657 |
| P_principle    | endgame    | 2.4514 | 0.221  | 0.4228 |  2093 |
| P_principle    | middlegame | 3.0832 | 0.169  | 0.3488 | 15140 |
| P_principle    | opening    | 2.8681 | 0.1899 | 0.4621 |  9657 |
| TP_full        | endgame    | 1.96   | 0.3638 | 0.6415 |  2093 |
| TP_full        | middlegame | 2.1809 | 0.3746 | 0.6361 | 15140 |
| TP_full        | opening    | 2.3723 | 0.2941 | 0.594  |  9657 |
| HIER_v2_plugin | endgame    | 1.8277 | 0.4256 | 0.7172 |  2093 |
| HIER_v2_plugin | middlegame | 2.1575 | 0.3806 | 0.6437 | 15140 |
| HIER_v2_plugin | opening    | 2.3081 | 0.3127 | 0.6158 |  9657 |

## by_phase_quiet

| model          | phase      | quiet    |    nll |   top1 |   top3 |    n |
|:---------------|:-----------|:---------|-------:|-------:|-------:|-----:|
| B0_uniform     | endgame    | quiet    | 2.5952 | 0.0917 | 0.2679 | 1202 |
| B0_uniform     | endgame    | tactical | 2.4251 | 0.1203 | 0.34   |  891 |
| B0_uniform     | middlegame | quiet    | 3.5056 | 0.0315 | 0.0942 | 5756 |
| B0_uniform     | middlegame | tactical | 3.2704 | 0.0626 | 0.1741 | 9384 |
| B0_uniform     | opening    | quiet    | 3.4049 | 0.0342 | 0.1026 | 6470 |
| B0_uniform     | opening    | tactical | 3.378  | 0.0468 | 0.1354 | 3187 |
| T_tactical     | endgame    | quiet    | 2.3011 | 0.2198 | 0.4706 | 1202 |
| T_tactical     | endgame    | tactical | 1.5615 | 0.5106 | 0.7869 |  891 |
| T_tactical     | middlegame | quiet    | 3.0057 | 0.1922 | 0.3783 | 5756 |
| T_tactical     | middlegame | tactical | 1.843  | 0.4639 | 0.7384 | 9384 |
| T_tactical     | opening    | quiet    | 3.1749 | 0.1058 | 0.2415 | 6470 |
| T_tactical     | opening    | tactical | 2.0527 | 0.396  | 0.6578 | 3187 |
| P_principle    | endgame    | quiet    | 2.5645 | 0.1923 | 0.388  | 1202 |
| P_principle    | endgame    | tactical | 2.2988 | 0.2596 | 0.4697 |  891 |
| P_principle    | middlegame | quiet    | 3.2722 | 0.1231 | 0.2728 | 5756 |
| P_principle    | middlegame | tactical | 2.9672 | 0.1972 | 0.3955 | 9384 |
| P_principle    | opening    | quiet    | 2.833  | 0.1817 | 0.4797 | 6470 |
| P_principle    | opening    | tactical | 2.9395 | 0.2065 | 0.4263 | 3187 |
| TP_full        | endgame    | quiet    | 2.2412 | 0.2567 | 0.536  | 1202 |
| TP_full        | endgame    | tactical | 1.5807 | 0.5083 | 0.7839 |  891 |
| TP_full        | middlegame | quiet    | 2.7722 | 0.2207 | 0.4562 | 5756 |
| TP_full        | middlegame | tactical | 1.8183 | 0.4691 | 0.7464 | 9384 |
| TP_full        | opening    | quiet    | 2.6105 | 0.2284 | 0.5366 | 6470 |
| TP_full        | opening    | tactical | 1.8886 | 0.4277 | 0.7107 | 3187 |
| HIER_v2_plugin | endgame    | quiet    | 2.0667 | 0.3332 | 0.6407 | 1202 |
| HIER_v2_plugin | endgame    | tactical | 1.5055 | 0.5503 | 0.8204 |  891 |
| HIER_v2_plugin | middlegame | quiet    | 2.7501 | 0.2317 | 0.4743 | 5756 |
| HIER_v2_plugin | middlegame | tactical | 1.794  | 0.4719 | 0.7477 | 9384 |
| HIER_v2_plugin | opening    | quiet    | 2.5322 | 0.243  | 0.5616 | 6470 |
| HIER_v2_plugin | opening    | tactical | 1.853  | 0.4542 | 0.7256 | 3187 |

## Engine comparison (engine test subsample)

| model                      |    nll |   nll_q05 |   nll_q95 |   top1 |   top3 |    n |
|:---------------------------|-------:|----------:|----------:|-------:|-------:|-----:|
| B2_engine_softmax          | 2.4305 |    2.3968 |    2.4621 | 0.37   | 0.6352 | 7000 |
| TP_full (engine subsample) | 2.2796 |    2.2509 |    2.3075 | 0.3363 | 0.6007 | 7000 |
| E+TP                       | 2.109  |    2.0787 |    2.1416 | 0.3941 | 0.6618 | 7000 |
