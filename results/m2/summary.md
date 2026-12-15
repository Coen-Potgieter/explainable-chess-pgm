# M2 results (validation split)

L2 = 0.0001 (chosen on validation NLL from [0.0001, 0.001, 0.01]).

## overall

| model          |    nll |   top1 |   top3 |     n |
|:---------------|-------:|-------:|-------:|------:|
| B0_uniform     | 3.311  | 0.05   | 0.1437 | 27760 |
| B1_material    | 2.8832 | 0.1744 | 0.302  | 27760 |
| T_tactical     | 2.4499 | 0.3018 | 0.5235 | 27760 |
| P_principle    | 2.9636 | 0.1815 | 0.3985 | 27760 |
| TP_full        | 2.2351 | 0.3443 | 0.623  | 27760 |
| TPx_full_phase | 2.1896 | 0.3558 | 0.6401 | 27760 |

## by_band

| model          | band_label   |    nll |   top1 |   top3 |    n |
|:---------------|:-------------|-------:|-------:|-------:|-----:|
| B0_uniform     | 1000-1199    | 3.2825 | 0.0536 | 0.1521 | 3820 |
| B0_uniform     | 1200-1399    | 3.2701 | 0.053  | 0.1532 | 3900 |
| B0_uniform     | 1400-1599    | 3.3124 | 0.0502 | 0.1439 | 3910 |
| B0_uniform     | 1600-1799    | 3.3228 | 0.0493 | 0.141  | 3820 |
| B0_uniform     | 1800-1999    | 3.3176 | 0.0492 | 0.1421 | 4050 |
| B0_uniform     | 2000-2199    | 3.3294 | 0.0477 | 0.1384 | 4010 |
| B0_uniform     | 2200-2399    | 3.3388 | 0.0474 | 0.1365 | 4250 |
| B1_material    | 1000-1199    | 2.889  | 0.1934 | 0.3293 | 3820 |
| B1_material    | 1200-1399    | 2.8524 | 0.1881 | 0.3169 | 3900 |
| B1_material    | 1400-1599    | 2.8973 | 0.1729 | 0.2993 | 3910 |
| B1_material    | 1600-1799    | 2.8769 | 0.1716 | 0.2998 | 3820 |
| B1_material    | 1800-1999    | 2.888  | 0.1711 | 0.2962 | 4050 |
| B1_material    | 2000-2199    | 2.8774 | 0.1675 | 0.2927 | 4010 |
| B1_material    | 2200-2399    | 2.8999 | 0.1582 | 0.2825 | 4250 |
| T_tactical     | 1000-1199    | 2.4606 | 0.3042 | 0.5319 | 3820 |
| T_tactical     | 1200-1399    | 2.4022 | 0.3126 | 0.5403 | 3900 |
| T_tactical     | 1400-1599    | 2.4715 | 0.3029 | 0.5267 | 3910 |
| T_tactical     | 1600-1799    | 2.4306 | 0.3098 | 0.5259 | 3820 |
| T_tactical     | 1800-1999    | 2.4454 | 0.2979 | 0.5221 | 4050 |
| T_tactical     | 2000-2199    | 2.462  | 0.2992 | 0.5142 | 4010 |
| T_tactical     | 2200-2399    | 2.4743 | 0.288  | 0.5055 | 4250 |
| P_principle    | 1000-1199    | 2.9335 | 0.1729 | 0.4186 | 3820 |
| P_principle    | 1200-1399    | 2.9113 | 0.1891 | 0.4122 | 3900 |
| P_principle    | 1400-1599    | 2.9736 | 0.1726 | 0.3944 | 3910 |
| P_principle    | 1600-1799    | 3      | 0.1813 | 0.3898 | 3820 |
| P_principle    | 1800-1999    | 2.9618 | 0.189  | 0.4066 | 4050 |
| P_principle    | 2000-2199    | 2.9505 | 0.1834 | 0.3955 | 4010 |
| P_principle    | 2200-2399    | 3.0107 | 0.1815 | 0.3747 | 4250 |
| TP_full        | 1000-1199    | 2.2466 | 0.3432 | 0.6355 | 3820 |
| TP_full        | 1200-1399    | 2.1792 | 0.3576 | 0.6452 | 3900 |
| TP_full        | 1400-1599    | 2.2563 | 0.3367 | 0.621  | 3910 |
| TP_full        | 1600-1799    | 2.2369 | 0.348  | 0.6188 | 3820 |
| TP_full        | 1800-1999    | 2.2243 | 0.3481 | 0.6263 | 4050 |
| TP_full        | 2000-2199    | 2.2339 | 0.3496 | 0.6212 | 4010 |
| TP_full        | 2200-2399    | 2.2662 | 0.3278 | 0.5955 | 4250 |
| TPx_full_phase | 1000-1199    | 2.2055 | 0.3487 | 0.6509 | 3820 |
| TPx_full_phase | 1200-1399    | 2.1375 | 0.3727 | 0.6596 | 3900 |
| TPx_full_phase | 1400-1599    | 2.2137 | 0.3529 | 0.6372 | 3910 |
| TPx_full_phase | 1600-1799    | 2.1914 | 0.356  | 0.6384 | 3820 |
| TPx_full_phase | 1800-1999    | 2.1808 | 0.3537 | 0.6456 | 4050 |
| TPx_full_phase | 2000-2199    | 2.1759 | 0.3687 | 0.6365 | 4010 |
| TPx_full_phase | 2200-2399    | 2.2204 | 0.3393 | 0.6148 | 4250 |

## by_phase

| model          | phase      |    nll |   top1 |   top3 |     n |
|:---------------|:-----------|-------:|-------:|-------:|------:|
| B0_uniform     | endgame    | 2.4882 | 0.1078 | 0.31   |  2144 |
| B0_uniform     | middlegame | 3.3661 | 0.0502 | 0.142  | 15614 |
| B0_uniform     | opening    | 3.4014 | 0.0373 | 0.1108 | 10002 |
| B1_material    | endgame    | 2.1978 | 0.2325 | 0.4438 |  2144 |
| B1_material    | middlegame | 2.8354 | 0.2085 | 0.3412 | 15614 |
| B1_material    | opening    | 3.1048 | 0.1088 | 0.2103 | 10002 |
| T_tactical     | endgame    | 1.9278 | 0.3568 | 0.6202 |  2144 |
| T_tactical     | middlegame | 2.2963 | 0.3571 | 0.6018 | 15614 |
| T_tactical     | opening    | 2.8016 | 0.2039 | 0.3806 | 10002 |
| P_principle    | endgame    | 2.4185 | 0.2192 | 0.4513 |  2144 |
| P_principle    | middlegame | 3.105  | 0.1691 | 0.3468 | 15614 |
| P_principle    | opening    | 2.8597 | 0.1927 | 0.4679 | 10002 |
| TP_full        | endgame    | 1.8959 | 0.382  | 0.6597 |  2144 |
| TP_full        | middlegame | 2.1952 | 0.3735 | 0.6339 | 15614 |
| TP_full        | opening    | 2.37   | 0.2904 | 0.5981 | 10002 |
| TPx_full_phase | endgame    | 1.7803 | 0.4425 | 0.7207 |  2144 |
| TPx_full_phase | middlegame | 2.1705 | 0.3779 | 0.6403 | 15614 |
| TPx_full_phase | opening    | 2.3071 | 0.3028 | 0.6226 | 10002 |

## by_quiet

| model          | quiet    |    nll |   top1 |   top3 |     n |
|:---------------|:---------|-------:|-------:|-------:|------:|
| B0_uniform     | quiet    | 3.3732 | 0.0384 | 0.1143 | 13980 |
| B0_uniform     | tactical | 3.248  | 0.0618 | 0.1736 | 13780 |
| B1_material    | quiet    | 3.1845 | 0.0482 | 0.1433 | 13980 |
| B1_material    | tactical | 2.5776 | 0.3025 | 0.4629 | 13780 |
| T_tactical     | quiet    | 3.0228 | 0.1495 | 0.323  | 13980 |
| T_tactical     | tactical | 1.8687 | 0.4564 | 0.727  | 13780 |
| P_principle    | quiet    | 2.9987 | 0.1608 | 0.388  | 13980 |
| P_principle    | tactical | 2.9279 | 0.2024 | 0.4091 | 13780 |
| TP_full        | quiet    | 2.6509 | 0.2253 | 0.499  | 13980 |
| TP_full        | tactical | 1.8132 | 0.4649 | 0.7488 | 13780 |
| TPx_full_phase | quiet    | 2.5897 | 0.2396 | 0.5251 | 13980 |
| TPx_full_phase | tactical | 1.7837 | 0.4738 | 0.7568 | 13780 |

## by_phase_quiet

| model          | phase      | quiet    |    nll |   top1 |   top3 |    n |
|:---------------|:-----------|:---------|-------:|-------:|-------:|-----:|
| B0_uniform     | endgame    | quiet    | 2.5691 | 0.0948 | 0.2765 | 1192 |
| B0_uniform     | endgame    | tactical | 2.387  | 0.124  | 0.352  |  952 |
| B0_uniform     | middlegame | quiet    | 3.5044 | 0.0316 | 0.0945 | 6028 |
| B0_uniform     | middlegame | tactical | 3.2792 | 0.0619 | 0.1719 | 9586 |
| B0_uniform     | opening    | quiet    | 3.3981 | 0.0345 | 0.1034 | 6760 |
| B0_uniform     | opening    | tactical | 3.4083 | 0.0432 | 0.1261 | 3242 |
| B1_material    | endgame    | quiet    | 2.42   | 0.1109 | 0.3217 | 1192 |
| B1_material    | endgame    | tactical | 1.9195 | 0.3847 | 0.5968 |  952 |
| B1_material    | middlegame | quiet    | 3.2621 | 0.0437 | 0.1305 | 6028 |
| B1_material    | middlegame | tactical | 2.567  | 0.3121 | 0.4737 | 9586 |
| B1_material    | opening    | quiet    | 3.25   | 0.0411 | 0.1233 | 6760 |
| B1_material    | opening    | tactical | 2.802  | 0.2498 | 0.3917 | 3242 |
| T_tactical     | endgame    | quiet    | 2.2897 | 0.2176 | 0.4743 | 1192 |
| T_tactical     | endgame    | tactical | 1.4746 | 0.531  | 0.8029 |  952 |
| T_tactical     | middlegame | quiet    | 3.0083 | 0.1848 | 0.379  | 6028 |
| T_tactical     | middlegame | tactical | 1.8485 | 0.4654 | 0.7419 | 9586 |
| T_tactical     | opening    | quiet    | 3.1649 | 0.106  | 0.2463 | 6760 |
| T_tactical     | opening    | tactical | 2.044  | 0.4081 | 0.6607 | 3242 |
| P_principle    | endgame    | quiet    | 2.5474 | 0.1903 | 0.3958 | 1192 |
| P_principle    | endgame    | tactical | 2.257  | 0.2554 | 0.5207 |  952 |
| P_principle    | middlegame | quiet    | 3.282  | 0.1241 | 0.2761 | 6028 |
| P_principle    | middlegame | tactical | 2.9936 | 0.1974 | 0.3913 | 9586 |
| P_principle    | opening    | quiet    | 2.8257 | 0.1883 | 0.4865 | 6760 |
| P_principle    | opening    | tactical | 2.9307 | 0.2017 | 0.4291 | 3242 |
| TP_full        | endgame    | quiet    | 2.2233 | 0.2541 | 0.5303 | 1192 |
| TP_full        | endgame    | tactical | 1.486  | 0.5422 | 0.8216 |  952 |
| TP_full        | middlegame | quiet    | 2.7938 | 0.2185 | 0.4451 | 6028 |
| TP_full        | middlegame | tactical | 1.8188 | 0.4711 | 0.7527 | 9586 |
| TP_full        | opening    | quiet    | 2.5989 | 0.2264 | 0.5416 | 6760 |
| TP_full        | opening    | tactical | 1.8928 | 0.424  | 0.7161 | 3242 |
| TPx_full_phase | endgame    | quiet    | 2.0883 | 0.3335 | 0.62   | 1192 |
| TPx_full_phase | endgame    | tactical | 1.3948 | 0.579  | 0.8468 |  952 |
| TPx_full_phase | middlegame | quiet    | 2.7667 | 0.2216 | 0.4537 | 6028 |
| TPx_full_phase | middlegame | tactical | 1.7955 | 0.4762 | 0.7576 | 9586 |
| TPx_full_phase | opening    | quiet    | 2.5202 | 0.2391 | 0.572  | 6760 |
| TPx_full_phase | opening    | tactical | 1.8628 | 0.4358 | 0.7281 | 3242 |

