# Full width at depths 1, 2, 3, 4, 5 (docs/design.md §3.12)

M10 subsample, validation 7,000 positions; searches on the cloud (exact alpha-beta for depth 3 and up, bit-identical to plain full width). Each depth: mixture of depth 0 and that depth, fitted as §3.7 (`fit_b.py --suffix _rs --out _fullwidth --mixture-only`). step_gain = gain over the previous depth (all-depths row: over the best single depth). 90% intervals resample games.

| model                                |    nll |   gain_vs_v3f |     lo |     hi |   step_gain |   step_lo |   step_hi |
|:-------------------------------------|-------:|--------------:|-------:|-------:|------------:|----------:|----------:|
| depth 1, full width (d1full)         | 2.0499 |        0.0968 | 0.0868 | 0.1066 |    nan      |  nan      |  nan      |
| depth 2, full width (d2full)         | 2.0124 |        0.1344 | 0.1222 | 0.1472 |      0.0375 |    0.0295 |    0.0453 |
| depth 3, full width (d3ab)           | 1.9979 |        0.1489 | 0.1351 | 0.1616 |      0.0145 |    0.0082 |    0.0209 |
| depth 4, full width (d4ab)           | 1.9801 |        0.1666 | 0.1519 | 0.1801 |      0.0177 |    0.0119 |    0.0242 |
| depth 5, full width (d5ab)           | 1.9704 |        0.1763 | 0.1617 | 0.1914 |      0.0097 |    0.0048 |    0.0146 |
| all depths (1+2+3+4+5)               | 1.9653 |        0.1814 | 0.1672 | 0.1962 |      0.0051 |    0.0007 |    0.0092 |
| candidates, depth 3 (reference)      | 2.0126 |        0.1342 | 0.1221 | 0.1454 |    nan      |  nan      |  nan      |
| candidates, depths 1+2+3 (reference) | 2.0007 |        0.146  | 0.1328 | 0.1592 |    nan      |  nan      |  nan      |

## Hypotheses

- H35 (full width beats candidates at depth 3 by > 0.005): +0.0147 [+0.0101, +0.0194]: holds
- H36 (step gains keep shrinking): 1→2 +0.0375 [+0.0295, +0.0453], 2→3 +0.0145 [+0.0082, +0.0209], 3→4 +0.0177 [+0.0119, +0.0242], 4→5 +0.0097 [+0.0048, +0.0146]: fails
- H37 (descriptive; weight on deeper components rises with rating): no lookahead 0.50 at 1000 → 0.09 at 2200; depth >= 3 0.38 → 0.85

## Mixture over all depths: parameters by band (pi_0 = no lookahead, pi_k = depth 1, 2, 3, 4, 5 in order)

|   band |   tau |   beta_1 |   pi_0 |   pi_1 |   pi_2 |   pi_3 |   pi_4 |   pi_5 |   share depth >= 3 |
|-------:|------:|---------:|-------:|-------:|-------:|-------:|-------:|-------:|-------------------:|
|   1000 | 0.596 |    1.95  |  0.498 |  0.018 |  0.106 |  0.026 |  0.206 |  0.145 |              0.378 |
|   1200 | 0.611 |    2.278 |  0.44  |  0.046 |  0.098 |  0.028 |  0.152 |  0.236 |              0.416 |
|   1400 | 0.705 |    1.701 |  0.373 |  0.036 |  0.151 |  0.019 |  0.035 |  0.385 |              0.439 |
|   1600 | 0.829 |    1.208 |  0.103 |  0.038 |  0.028 |  0.1   |  0.383 |  0.35  |              0.832 |
|   1800 | 0.563 |    1.783 |  0.274 |  0.053 |  0.163 |  0.017 |  0.198 |  0.295 |              0.511 |
|   2000 | 0.417 |    2.214 |  0.258 |  0.054 |  0.107 |  0.032 |  0.073 |  0.476 |              0.581 |
|   2200 | 0.497 |    1.495 |  0.086 |  0.051 |  0.009 |  0.01  |  0.2   |  0.643 |              0.854 |

