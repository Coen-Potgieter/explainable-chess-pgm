# Joint fit of variant B with tied weights (docs/design.md §3.9)

M10 subsample: train 10,500, validation 7,000. Per-band weights, L2 1e-4, mixtures. 1 = current B (two-stage, frozen full-data evaluator with phase cells); 2 = tied two-stage (v frozen at the subsample's v3f fit, β = 1); 3 = joint (r, p, v, τ, π together, β = 1); 4 = joint with free β. Root φ̃ consistency (dataset vs Rust, 300 rows): 6.4e-07.

| model                      |    nll |   gain_vs_v3f |       lo |       hi |
|:---------------------------|-------:|--------------:|---------:|---------:|
| v3f                        | 2.1467 |      nan      | nan      | nan      |
| d1full: 1 current B        | 2.0499 |        0.0968 |   0.0868 |   0.1066 |
| d1full: 2 tied two-stage   | 2.0559 |        0.0908 |   0.0816 |   0.1007 |
| d1full: 3 joint            | 2.052  |        0.0947 |   0.0824 |   0.1072 |
| d1full: 4 joint, free β    | 2.0538 |        0.093  |   0.0801 |   0.1046 |
| d1d2full: 1 current B      | 2.01   |        0.1367 |   0.1249 |   0.1497 |
| d1d2full: 2 tied two-stage | 2.0226 |        0.1242 |   0.1131 |   0.1355 |
| d1d2full: 3 joint          | 2.0137 |        0.133  |   0.12   |   0.1467 |
| d1d2full: 4 joint, free β  | 2.0131 |        0.1336 |   0.1202 |   0.148  |

## Paired comparisons (gain of the first over the second)

| set      | model            | vs               |    gain |      lo |      hi |
|:---------|:-----------------|:-----------------|--------:|--------:|--------:|
| d1full   | 3 joint          | 2 tied two-stage |  0.0039 | -0.0031 |  0.0092 |
| d1full   | 3 joint          | 1 current B      | -0.0022 | -0.0097 |  0.0041 |
| d1full   | 4 joint, free β  | 3 joint          | -0.0017 | -0.0047 |  0.0018 |
| d1full   | 2 tied two-stage | 1 current B      | -0.006  | -0.011  | -0.0013 |
| d1d2full | 3 joint          | 2 tied two-stage |  0.0089 |  0.0021 |  0.0156 |
| d1d2full | 3 joint          | 1 current B      | -0.0037 | -0.0109 |  0.0036 |
| d1d2full | 4 joint, free β  | 3 joint          |  0.0006 | -0.0042 |  0.0051 |
| d1d2full | 2 tied two-stage | 1 current B      | -0.0126 | -0.0188 | -0.0062 |

## Alternating rounds (training NLL with leaves re-searched under the fitted v)

| set      | model           |   round |   train_nll |   iterations |
|:---------|:----------------|--------:|------------:|-------------:|
| d1d2full | 3 joint         |       1 |     1.96058 |          166 |
| d1d2full | 3 joint         |       2 |     1.95896 |           98 |
| d1d2full | 3 joint         |       3 |     1.9587  |           79 |
| d1d2full | 3 joint         |       4 |     1.95864 |           57 |
| d1d2full | 4 joint, free β |       1 |     1.95606 |          196 |
| d1d2full | 4 joint, free β |       2 |     1.95331 |          101 |
| d1d2full | 4 joint, free β |       3 |     1.95299 |           71 |
| d1d2full | 4 joint, free β |       4 |     1.95288 |           54 |
| d1d2full | 4 joint, free β |       5 |     1.95295 |           47 |

## Parameters by band

| model                      |   band |   tau |   pi_0 |   pi_1 |    beta |    pi_2 |
|:---------------------------|-------:|------:|-------:|-------:|--------:|--------:|
| d1full: 2 tied two-stage   |   1000 | 1.331 |  0.487 |  0.513 | nan     | nan     |
| d1full: 2 tied two-stage   |   1200 | 1.039 |  0.368 |  0.632 | nan     | nan     |
| d1full: 2 tied two-stage   |   1400 | 1.107 |  0.402 |  0.598 | nan     | nan     |
| d1full: 2 tied two-stage   |   1600 | 1.64  |  0.336 |  0.664 | nan     | nan     |
| d1full: 2 tied two-stage   |   1800 | 0.018 |  0.336 |  0.664 | nan     | nan     |
| d1full: 2 tied two-stage   |   2000 | 0.631 |  0.303 |  0.697 | nan     | nan     |
| d1full: 2 tied two-stage   |   2200 | 0.419 |  0.289 |  0.711 | nan     | nan     |
| d1full: 3 joint            |   1000 | 1.337 |  0.482 |  0.518 | nan     | nan     |
| d1full: 3 joint            |   1200 | 0.955 |  0.37  |  0.63  | nan     | nan     |
| d1full: 3 joint            |   1400 | 1.317 |  0.437 |  0.563 | nan     | nan     |
| d1full: 3 joint            |   1600 | 2.113 |  0.318 |  0.682 | nan     | nan     |
| d1full: 3 joint            |   1800 | 0.018 |  0.307 |  0.693 | nan     | nan     |
| d1full: 3 joint            |   2000 | 0.728 |  0.28  |  0.72  | nan     | nan     |
| d1full: 3 joint            |   2200 | 0.815 |  0.194 |  0.806 | nan     | nan     |
| d1full: 4 joint, free β    |   1000 | 1.092 |  0.599 |  0.401 |   1.543 | nan     |
| d1full: 4 joint, free β    |   1200 | 0.59  |  0.549 |  0.451 |   2.038 | nan     |
| d1full: 4 joint, free β    |   1400 | 0.796 |  0.564 |  0.436 |   1.78  | nan     |
| d1full: 4 joint, free β    |   1600 | 2.311 |  0.264 |  0.736 |   0.857 | nan     |
| d1full: 4 joint, free β    |   1800 | 0.232 |  0.478 |  0.522 |   1.781 | nan     |
| d1full: 4 joint, free β    |   2000 | 0.611 |  0.382 |  0.618 |   1.559 | nan     |
| d1full: 4 joint, free β    |   2200 | 0.773 |  0.143 |  0.857 |   0.839 | nan     |
| d1d2full: 2 tied two-stage |   1000 | 0.577 |  0.412 |  0.024 | nan     |   0.564 |
| d1d2full: 2 tied two-stage |   1200 | 0.966 |  0.267 |  0.088 | nan     |   0.645 |
| d1d2full: 2 tied two-stage |   1400 | 0.694 |  0.314 |  0.112 | nan     |   0.574 |
| d1d2full: 2 tied two-stage |   1600 | 1.642 |  0.226 |  0.027 | nan     |   0.748 |
| d1d2full: 2 tied two-stage |   1800 | 0.25  |  0.213 |  0.174 | nan     |   0.613 |
| d1d2full: 2 tied two-stage |   2000 | 0.401 |  0.187 |  0.068 | nan     |   0.744 |
| d1d2full: 2 tied two-stage |   2200 | 0.278 |  0.169 |  0.047 | nan     |   0.785 |
| d1d2full: 3 joint          |   1000 | 0.557 |  0.426 |  0.037 | nan     |   0.537 |
| d1d2full: 3 joint          |   1200 | 0.74  |  0.279 |  0.079 | nan     |   0.642 |
| d1d2full: 3 joint          |   1400 | 1.061 |  0.322 |  0.1   | nan     |   0.578 |
| d1d2full: 3 joint          |   1600 | 2.198 |  0.206 |  0.03  | nan     |   0.764 |
| d1d2full: 3 joint          |   1800 | 0.551 |  0.23  |  0.07  | nan     |   0.7   |
| d1d2full: 3 joint          |   2000 | 0.679 |  0.186 |  0.101 | nan     |   0.713 |
| d1d2full: 3 joint          |   2200 | 0.622 |  0.141 |  0.087 | nan     |   0.771 |
| d1d2full: 4 joint, free β  |   1000 | 0.372 |  0.612 |  0.12  |   2.8   |   0.268 |
| d1d2full: 4 joint, free β  |   1200 | 0.552 |  0.409 |  0.087 |   1.977 |   0.504 |
| d1d2full: 4 joint, free β  |   1400 | 0.759 |  0.482 |  0.124 |   1.843 |   0.393 |
| d1d2full: 4 joint, free β  |   1600 | 2.11  |  0.224 |  0.037 |   1.047 |   0.739 |
| d1d2full: 4 joint, free β  |   1800 | 0.586 |  0.348 |  0.098 |   1.497 |   0.555 |
| d1d2full: 4 joint, free β  |   2000 | 0.604 |  0.267 |  0.158 |   1.523 |   0.575 |
| d1d2full: 4 joint, free β  |   2200 | 0.538 |  0.08  |  0.1   |   0.837 |   0.82  |

## Joint minus depth-0 position weights (standardised, mean over bands)

|                       |   d1d2full |   d1full |
|:----------------------|-----------:|---------:|
| s_material            |      0.986 |    0.737 |
| s_mated               |      0.116 |    0.079 |
| s_center_control      |      0.133 |    0.104 |
| s_mobility            |      0.292 |   -0.025 |
| s_opp_mobility        |      0.013 |   -0.063 |
| s_king_shield         |      0.073 |    0.04  |
| s_king_pressure       |      0.151 |    0.054 |
| s_isolated            |     -0.099 |   -0.057 |
| s_doubled             |     -0.042 |   -0.095 |
| s_passed              |      0.361 |    0.232 |
| s_undeveloped         |     -0.081 |   -0.001 |
| s_rook_files          |      0.058 |    0.023 |
| s_king_centre_end     |     -0.034 |    0.005 |
| s_king_centre_mid     |     -0.02  |    0.06  |
| s_simplify            |      0.374 |   -0.258 |
| s_outposts            |      0.049 |    0.011 |
| s_bishop_pair         |     -0.006 |   -0.044 |
| s_king_pawn_dist_end  |     -0.01  |    0.047 |
| s_rook_seventh_active |      0.028 |    0.033 |
| s_king_engaged_end    |      0.051 |    0.037 |

