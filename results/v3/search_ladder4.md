# Depth ladder with candidate search (docs/design.md §3.11)

M10 subsample, validation 7,000 positions. Selection `rd6c_fv12`: the opponent's replies = forcing + the 6 most dangerous quiet replies (lowest depth-1 value), the rest at depth 1 with a calibrated shift; our moves = forcing + the 12 quiet moves with the highest static value. First opponent reply soft (τ_b), later ones hard. Each depth: mixture of depth 0 and that depth; gain over v3f; step_gain = gain over the previous depth (last row: over the best single depth). 90% intervals resample games.

| model                  |    nll |   gain_vs_v3f |     lo |     hi |   step_gain |   step_lo |   step_hi |
|:-----------------------|-------:|--------------:|-------:|-------:|------------:|----------:|----------:|
| depth 1 (d1_rd6c_fv12) | 2.0499 |        0.0968 | 0.0868 | 0.1066 |    nan      |  nan      |  nan      |
| depth 2 (d2_rd6c_fv12) | 2.0217 |        0.125  | 0.113  | 0.1371 |      0.0282 |    0.0199 |    0.036  |
| depth 3 (d3_rd6c_fv12) | 2.0126 |        0.1342 | 0.1213 | 0.1459 |      0.0091 |    0.0036 |    0.015  |
| depth 4 (d4_rd6c_fv12) | 1.9982 |        0.1485 | 0.1358 | 0.1611 |      0.0143 |    0.0087 |    0.0205 |
| all depths (1+2+3+4)   | 1.9853 |        0.1614 | 0.148  | 0.176  |      0.0129 |    0.0086 |    0.0178 |

## Mixture over all depths: parameters by band (pi_0 = no lookahead, pi_k = depth 1, 2, 3, 4 in order)

|   band |   tau |   beta_1 |   pi_0 |   pi_1 |   pi_2 |   pi_3 |   pi_4 |
|-------:|------:|---------:|-------:|-------:|-------:|-------:|-------:|
|   1000 | 0.478 |    1.765 |  0.509 |  0.101 |  0.16  |  0.032 |  0.197 |
|   1200 | 0.662 |    2.228 |  0.466 |  0.129 |  0.104 |  0.07  |  0.23  |
|   1400 | 0.553 |    1.935 |  0.464 |  0.168 |  0.077 |  0.103 |  0.187 |
|   1600 | 0.932 |    1.112 |  0.126 |  0.194 |  0.027 |  0.131 |  0.522 |
|   1800 | 0.516 |    1.707 |  0.293 |  0.205 |  0.104 |  0.072 |  0.325 |
|   2000 | 0.541 |    1.82  |  0.248 |  0.153 |  0.094 |  0.188 |  0.318 |
|   2200 | 0.482 |    1.317 |  0.092 |  0.182 |  0.02  |  0.135 |  0.572 |

