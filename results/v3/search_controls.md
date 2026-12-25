# Controls for the B mixture: shape-only mixture and Stockfish as a mixture

M10 subsample: train 10,500, validation 7,000. Recipe as search_B.md (per-band weights, L2 1e-4, w from v3f). mixscale = v3f mixed with flattened copies of itself (no lookahead). SF/A mixture = v3f mixed with v3f + λ·(pawns lost, blunder flag). Gains are NLL improvements, 90% intervals resampling games.

| model                 |    nll |   gain_vs_v3f |       lo |       hi |
|:----------------------|-------:|--------------:|---------:|---------:|
| v3f                   | 2.1467 |      nan      | nan      | nan      |
| mixscale 2 components | 2.1247 |        0.0221 |   0.0164 |   0.0284 |
| mixscale 3 components | 2.1207 |        0.026  |   0.0195 |   0.0324 |
| SF_d1 mixture         | 1.9668 |        0.18   |   0.1651 |   0.1952 |
| SF_d2 mixture         | 1.9476 |        0.1991 |   0.1856 |   0.2137 |
| SF_d4 mixture         | 1.9459 |        0.2008 |   0.1867 |   0.2167 |
| SF_d6 mixture         | 1.9407 |        0.206  |   0.1911 |   0.2204 |
| SF_d10 mixture        | 1.9286 |        0.2181 |   0.2015 |   0.2347 |
| A_d1 mixture          | 2.0821 |        0.0646 |   0.0548 |   0.0747 |
| A_d2 mixture          | 2.0651 |        0.0816 |   0.0718 |   0.0918 |
| A_d3 mixture          | 2.052  |        0.0948 |   0.0845 |   0.1062 |
| B_d1full mixture      | 2.0499 |        0.0968 |   0.0863 |   0.1085 |
| B_d2cand mixture      | 2.038  |        0.1088 |   0.098  |   0.119  |
| B_d1+d2 cand mixture  | 2.0336 |        0.1131 |   0.102  |   0.1244 |

## Paired comparisons (gain of the first model over the second)

| model                | vs                    |   gain |      lo |     hi |
|:---------------------|:----------------------|-------:|--------:|-------:|
| B_d1full mixture     | mixscale 2 components | 0.0748 |  0.0637 | 0.0861 |
| B_d2cand mixture     | mixscale 2 components | 0.0867 |  0.0746 | 0.0981 |
| B_d1+d2 cand mixture | mixscale 3 components | 0.0871 |  0.0753 | 0.0991 |
| SF_d1 mixture        | mixscale 2 components | 0.1579 |  0.1427 | 0.1726 |
| SF_d2 mixture        | mixscale 2 components | 0.177  |  0.1633 | 0.1914 |
| SF_d10 mixture       | mixscale 2 components | 0.196  |  0.1796 | 0.2131 |
| A_d3 mixture         | mixscale 2 components | 0.0727 |  0.0612 | 0.0835 |
| B_d1full mixture     | A_d1 mixture          | 0.0322 |  0.0198 | 0.043  |
| B_d2cand mixture     | A_d2 mixture          | 0.0271 |  0.0168 | 0.0386 |
| B_d1full mixture     | A_d3 mixture          | 0.0021 | -0.0099 | 0.0136 |
| B_d1+d2 cand mixture | A_d3 mixture          | 0.0184 |  0.0066 | 0.0289 |
| SF_d10 mixture       | SF_d2 mixture         | 0.019  |  0.0054 | 0.0326 |
| SF_d2 mixture        | B_d2cand mixture      | 0.0903 |  0.0768 | 0.1057 |
| SF_d2 mixture        | B_d1+d2 cand mixture  | 0.086  |  0.0704 | 0.1006 |

## Fitted parameters by band

| model                 |   band |   iterations |   pi_0 |   pi_1 |   kappa_1 |    pi_2 |   kappa_2 |   lambda_loss |   lambda_blunder |
|:----------------------|-------:|-------------:|-------:|-------:|----------:|--------:|----------:|--------------:|-----------------:|
| mixscale 2 components |   1000 |          167 |  0.943 |  0.057 |     0.196 | nan     |   nan     |       nan     |          nan     |
| mixscale 2 components |   1200 |          167 |  0.914 |  0.086 |     0.197 | nan     |   nan     |       nan     |          nan     |
| mixscale 2 components |   1400 |          167 |  0.805 |  0.195 |     0.347 | nan     |   nan     |       nan     |          nan     |
| mixscale 2 components |   1600 |          167 |  0.926 |  0.074 |     0.218 | nan     |   nan     |       nan     |          nan     |
| mixscale 2 components |   1800 |          167 |  0.927 |  0.073 |     0.211 | nan     |   nan     |       nan     |          nan     |
| mixscale 2 components |   2000 |          167 |  0.908 |  0.092 |     0.278 | nan     |   nan     |       nan     |          nan     |
| mixscale 2 components |   2200 |          167 |  0.942 |  0.058 |     0.258 | nan     |   nan     |       nan     |          nan     |
| mixscale 3 components |   1000 |          300 |  0.408 |  0.572 |     2.647 |   0.019 |     0.13  |       nan     |          nan     |
| mixscale 3 components |   1200 |          300 |  0.251 |  0.727 |     2.718 |   0.021 |     0.052 |       nan     |          nan     |
| mixscale 3 components |   1400 |          300 |  0.323 |  0.563 |     2.718 |   0.114 |     0.604 |       nan     |          nan     |
| mixscale 3 components |   1600 |          300 |  0.242 |  0.737 |     2.718 |   0.021 |     0.096 |       nan     |          nan     |
| mixscale 3 components |   1800 |          300 |  0.158 |  0.815 |     2.718 |   0.027 |     0.333 |       nan     |          nan     |
| mixscale 3 components |   2000 |          300 |  0.192 |  0.775 |     2.718 |   0.033 |     0.447 |       nan     |          nan     |
| mixscale 3 components |   2200 |          300 |  0.186 |  0.792 |     2.718 |   0.021 |     0.462 |       nan     |          nan     |
| SF_d1 mixture         |   1000 |          217 |  0.431 |  0.569 |   nan     | nan     |   nan     |        -3.596 |            0.099 |
| SF_d1 mixture         |   1200 |          217 |  0.516 |  0.484 |   nan     | nan     |   nan     |        -7.272 |           -2.653 |
| SF_d1 mixture         |   1400 |          217 |  0.573 |  0.427 |   nan     | nan     |   nan     |        -9.216 |           -1.659 |
| SF_d1 mixture         |   1600 |          217 |  0.395 |  0.605 |   nan     | nan     |   nan     |        -7.851 |           -2.428 |
| SF_d1 mixture         |   1800 |          217 |  0.355 |  0.645 |   nan     | nan     |   nan     |        -8.602 |           -2.458 |
| SF_d1 mixture         |   2000 |          217 |  0.349 |  0.651 |   nan     | nan     |   nan     |        -9.781 |           -2.459 |
| SF_d1 mixture         |   2200 |          217 |  0.277 |  0.723 |   nan     | nan     |   nan     |        -7.878 |           -3.168 |
| SF_d2 mixture         |   1000 |          141 |  0.459 |  0.541 |   nan     | nan     |   nan     |        -3.585 |            0.616 |
| SF_d2 mixture         |   1200 |          141 |  0.464 |  0.536 |   nan     | nan     |   nan     |        -5.138 |           -2.032 |
| SF_d2 mixture         |   1400 |          141 |  0.429 |  0.571 |   nan     | nan     |   nan     |        -5.104 |           -2.719 |
| SF_d2 mixture         |   1600 |          141 |  0.307 |  0.693 |   nan     | nan     |   nan     |        -5.495 |           -2.522 |
| SF_d2 mixture         |   1800 |          141 |  0.277 |  0.723 |   nan     | nan     |   nan     |        -6.038 |           -2.023 |
| SF_d2 mixture         |   2000 |          141 |  0.225 |  0.775 |   nan     | nan     |   nan     |        -6.78  |           -2.445 |
| SF_d2 mixture         |   2200 |          141 |  0.169 |  0.831 |   nan     | nan     |   nan     |        -6.849 |           -3.342 |
| SF_d4 mixture         |   1000 |          158 |  0.468 |  0.532 |   nan     | nan     |   nan     |        -4.804 |            1     |
| SF_d4 mixture         |   1200 |          158 |  0.366 |  0.634 |   nan     | nan     |   nan     |        -4.254 |           -2.987 |
| SF_d4 mixture         |   1400 |          158 |  0.403 |  0.597 |   nan     | nan     |   nan     |        -5.698 |           -2.275 |
| SF_d4 mixture         |   1600 |          158 |  0.329 |  0.671 |   nan     | nan     |   nan     |        -6.46  |           -2.355 |
| SF_d4 mixture         |   1800 |          158 |  0.271 |  0.729 |   nan     | nan     |   nan     |        -6.8   |           -2.81  |
| SF_d4 mixture         |   2000 |          158 |  0.217 |  0.783 |   nan     | nan     |   nan     |        -7.225 |           -3.084 |
| SF_d4 mixture         |   2200 |          158 |  0.13  |  0.87  |   nan     | nan     |   nan     |        -6.408 |           -4.693 |
| SF_d6 mixture         |   1000 |          300 |  0.395 |  0.605 |   nan     | nan     |   nan     |        -3.596 |            0.435 |
| SF_d6 mixture         |   1200 |          300 |  0.311 |  0.689 |   nan     | nan     |   nan     |        -4.71  |            0.967 |
| SF_d6 mixture         |   1400 |          300 |  0.394 |  0.606 |   nan     | nan     |   nan     |        -4.812 |           -2.803 |
| SF_d6 mixture         |   1600 |          300 |  0.244 |  0.756 |   nan     | nan     |   nan     |        -5.86  |            0.682 |
| SF_d6 mixture         |   1800 |          300 |  0.259 |  0.741 |   nan     | nan     |   nan     |        -5.859 |           -3.16  |
| SF_d6 mixture         |   2000 |          300 |  0.205 |  0.795 |   nan     | nan     |   nan     |        -6.758 |           -3.572 |
| SF_d6 mixture         |   2200 |          300 |  0.195 |  0.805 |   nan     | nan     |   nan     |        -8.367 |           -4.57  |
| SF_d10 mixture        |   1000 |          157 |  0.486 |  0.514 |   nan     | nan     |   nan     |        -5.272 |           -1.431 |
| SF_d10 mixture        |   1200 |          157 |  0.388 |  0.612 |   nan     | nan     |   nan     |        -5.429 |           -3.507 |
| SF_d10 mixture        |   1400 |          157 |  0.416 |  0.584 |   nan     | nan     |   nan     |        -6.653 |           -2.867 |
| SF_d10 mixture        |   1600 |          157 |  0.311 |  0.689 |   nan     | nan     |   nan     |        -6.504 |           -3.876 |
| SF_d10 mixture        |   1800 |          157 |  0.247 |  0.753 |   nan     | nan     |   nan     |        -6.375 |           -3.896 |
| SF_d10 mixture        |   2000 |          157 |  0.234 |  0.766 |   nan     | nan     |   nan     |        -9.221 |           -4.123 |
| SF_d10 mixture        |   2200 |          157 |  0.183 |  0.817 |   nan     | nan     |   nan     |        -9.657 |           -5.031 |
| A_d1 mixture          |   1000 |          209 |  0.492 |  0.508 |   nan     | nan     |   nan     |        -8.307 |           -1.32  |
| A_d1 mixture          |   1200 |          209 |  0.257 |  0.743 |   nan     | nan     |   nan     |        -5.831 |           -1.423 |
| A_d1 mixture          |   1400 |          209 |  0.402 |  0.598 |   nan     | nan     |   nan     |        -7.558 |            1.224 |
| A_d1 mixture          |   1600 |          209 |  0.176 |  0.824 |   nan     | nan     |   nan     |        -6.416 |           -2.736 |
| A_d1 mixture          |   1800 |          209 |  0.182 |  0.818 |   nan     | nan     |   nan     |        -7.496 |           -1.343 |
| A_d1 mixture          |   2000 |          209 |  0.14  |  0.86  |   nan     | nan     |   nan     |        -6.705 |           -1.765 |
| A_d1 mixture          |   2200 |          209 |  0.131 |  0.869 |   nan     | nan     |   nan     |        -6.298 |           -3.11  |
| A_d2 mixture          |   1000 |          169 |  0.502 |  0.498 |   nan     | nan     |   nan     |        -6.96  |           -1.663 |
| A_d2 mixture          |   1200 |          169 |  0.344 |  0.656 |   nan     | nan     |   nan     |        -6.257 |           -1.756 |
| A_d2 mixture          |   1400 |          169 |  0.452 |  0.548 |   nan     | nan     |   nan     |        -7.62  |           -0.948 |
| A_d2 mixture          |   1600 |          169 |  0.232 |  0.768 |   nan     | nan     |   nan     |        -6.688 |           -2.812 |
| A_d2 mixture          |   1800 |          169 |  0.225 |  0.775 |   nan     | nan     |   nan     |        -7.278 |           -2.575 |
| A_d2 mixture          |   2000 |          169 |  0.201 |  0.799 |   nan     | nan     |   nan     |        -7.638 |           -2.467 |
| A_d2 mixture          |   2200 |          169 |  0.127 |  0.873 |   nan     | nan     |   nan     |        -6.397 |           -3.76  |
| A_d3 mixture          |   1000 |          156 |  0.523 |  0.477 |   nan     | nan     |   nan     |        -7.789 |           -1.129 |
| A_d3 mixture          |   1200 |          156 |  0.381 |  0.619 |   nan     | nan     |   nan     |        -6.852 |           -2.047 |
| A_d3 mixture          |   1400 |          156 |  0.448 |  0.552 |   nan     | nan     |   nan     |        -7.112 |           -1.8   |
| A_d3 mixture          |   1600 |          156 |  0.3   |  0.7   |   nan     | nan     |   nan     |        -7.342 |           -2.872 |
| A_d3 mixture          |   1800 |          156 |  0.228 |  0.772 |   nan     | nan     |   nan     |        -7.451 |           -3.077 |
| A_d3 mixture          |   2000 |          156 |  0.174 |  0.826 |   nan     | nan     |   nan     |        -7.069 |           -3.054 |
| A_d3 mixture          |   2200 |          156 |  0.126 |  0.874 |   nan     | nan     |   nan     |        -7.294 |           -4.47  |

