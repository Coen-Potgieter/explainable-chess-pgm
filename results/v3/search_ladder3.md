# Depth ladder with candidate search (docs/design.md §3.11)

M10 subsample, validation 7,000 positions. Selection `rd6c_fv12`: the opponent's replies = forcing + the 6 most dangerous quiet replies (lowest depth-1 value), the rest at depth 1 with a calibrated shift; our moves = forcing + the 12 quiet moves with the highest static value. First opponent reply soft (τ_b), later ones hard. Each depth: mixture of depth 0 and that depth; gain over v3f; step_gain = gain over the previous depth (last row: over the best single depth). 90% intervals resample games.

| model                  |    nll |   gain_vs_v3f |     lo |     hi |   step_gain |   step_lo |   step_hi |
|:-----------------------|-------:|--------------:|-------:|-------:|------------:|----------:|----------:|
| depth 1 (d1_rd6c_fv12) | 2.0499 |        0.0968 | 0.0868 | 0.1066 |    nan      |  nan      |  nan      |
| depth 2 (d2_rd6c_fv12) | 2.0217 |        0.125  | 0.113  | 0.1371 |      0.0282 |    0.0199 |    0.036  |
| depth 3 (d3_rd6c_fv12) | 2.0126 |        0.1342 | 0.1213 | 0.1459 |      0.0091 |    0.0036 |    0.015  |
| all depths (1+2+3)     | 2.0007 |        0.146  | 0.1332 | 0.1583 |      0.0119 |    0.0079 |    0.0157 |
| full width: d1full     | 2.0499 |        0.0968 | 0.0865 | 0.1069 |    nan      |  nan      |  nan      |
| full width: d2full     | 2.0124 |        0.1344 | 0.1217 | 0.1472 |    nan      |  nan      |  nan      |

## Mixture over all depths: parameters by band (pi_0 = no lookahead, pi_k = depth 1, 2, 3 in order)

|   band |   tau |   beta_1 |   pi_0 |   pi_1 |   pi_2 |   pi_3 |
|-------:|------:|---------:|-------:|-------:|-------:|-------:|
|   1000 | 0.554 |    1.652 |  0.511 |  0.097 |  0.231 |  0.161 |
|   1200 | 0.678 |    2.166 |  0.471 |  0.12  |  0.182 |  0.227 |
|   1400 | 0.637 |    1.738 |  0.439 |  0.179 |  0.113 |  0.269 |
|   1600 | 1.178 |    1.141 |  0.201 |  0.124 |  0.114 |  0.561 |
|   1800 | 0.477 |    1.74  |  0.316 |  0.196 |  0.185 |  0.302 |
|   2000 | 0.57  |    1.784 |  0.265 |  0.143 |  0.189 |  0.402 |
|   2200 | 0.482 |    1.318 |  0.121 |  0.175 |  0.16  |  0.544 |

