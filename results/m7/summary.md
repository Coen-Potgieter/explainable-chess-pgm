# M7 results: latent styles (validation split)

TPx reference (band × phase weights, no mixture): NLL 2.1896.

- `nll_prior`: each move scored with the band's mixing weights (the honest per-move score).
- `nll_loo`: each move scored after updating the class probabilities on the same player's *other* sampled moves in that game.
- `nll_ctrl`: the same update, but on moves from a random other game of the same band.
- `persistence` = nll_ctrl − nll_loo: the gain from knowing *this* player-game, net of any generic effect of conditioning.

| kind   | level    |   K |   nll_prior |   prior_seed_range |   nll_loo |   nll_ctrl |   seeds |   gain_vs_tpx |   persistence |
|:-------|:---------|----:|------------:|-------------------:|----------:|-----------:|--------:|--------------:|--------------:|
| hybrid | decision |   2 |      2.1302 |             0.0003 |    2.3476 |     2.3616 |       2 |        0.0594 |        0.014  |
| hybrid | decision |   3 |      2.1062 |             0.0047 |    2.3585 |     2.3706 |       2 |        0.0834 |        0.0122 |
| hybrid | decision |   4 |      2.0888 |             0.0003 |    2.3795 |     2.4036 |       2 |        0.1008 |        0.0241 |
| hybrid | decision |   6 |      2.0741 |             0.0039 |    2.4585 |     2.4633 |       2 |        0.1155 |        0.0048 |
| hybrid | decision |   8 |      2.065  |             0.0008 |    2.4857 |     2.5048 |       2 |        0.1246 |        0.0192 |
| hybrid | group    |   2 |      2.1505 |             0.0002 |    2.1671 |     2.1768 |       2 |        0.0391 |        0.0097 |
| hybrid | group    |   3 |      2.1403 |             0.0021 |    2.1629 |     2.1718 |       2 |        0.0493 |        0.0089 |
| hybrid | group    |   4 |      2.1314 |             0.0031 |    2.161  |     2.1731 |       2 |        0.0582 |        0.0121 |
| styles | decision |   1 |      2.1973 |             0      |    2.1973 |     2.1973 |       1 |       -0.0077 |        0      |
| styles | decision |   2 |      2.1367 |             0.0006 |    2.345  |     2.3575 |       2 |        0.0528 |        0.0126 |
| styles | decision |   3 |      2.1054 |             0.0026 |    2.3343 |     2.3532 |       2 |        0.0842 |        0.019  |
| styles | decision |   4 |      2.0926 |             0.0026 |    2.3763 |     2.3892 |       2 |        0.097  |        0.0129 |
| styles | group    |   2 |      2.152  |             0      |    2.1683 |     2.1786 |       2 |        0.0376 |        0.0103 |
| styles | group    |   3 |      2.1415 |             0.0022 |    2.1627 |     2.1736 |       2 |        0.048  |        0.0109 |
| styles | group    |   4 |      2.1331 |             0.0022 |    2.1603 |     2.1747 |       2 |        0.0565 |        0.0145 |


## Decision-level model analysed: styles, K = 4 (seed 1)

- NLL prior 2.0913, LOO 2.3792, control 2.3879.
- Gain from the player's other moves: -0.2879 nats [90% CI -0.3002, -0.2743].
- Persistence (control − LOO): +0.0087 nats [90% CI -0.0057, +0.0228]. Intervals resample whole player-games.
- **Mixed-membership persistence** (θ_g ~ Dirichlet(α π_b) per player-game; α fitted on train by leave-one-out = 39.8): validation NLL 2.0913 vs 2.0913 without it, gain -0.0001 [90% CI -0.0004, +0.0002]. Shuffled-group control 2.0915; persistence (control − real) +0.0002 [-0.0002, +0.0006].
  Player-games in validation have 5.0 sampled moves on average.
- Stability vs seed 0: mean correlation of matched class weights 0.903; mixing weights [0.4690000116825104, 0.10700000077486038, 0.2460000067949295, 0.17900000512599945] vs [0.4359999895095825, 0.10999999940395355, 0.29600000381469727, 0.1589999943971634].

Mixing weights π by band:

| band      |   class 0 |   class 1 |   class 2 |   class 3 |
|:----------|----------:|----------:|----------:|----------:|
| 1000-1199 |     0.357 |     0.202 |     0.262 |     0.178 |
| 1200-1399 |     0.393 |     0.151 |     0.283 |     0.173 |
| 1400-1599 |     0.417 |     0.121 |     0.297 |     0.165 |
| 1600-1799 |     0.446 |     0.094 |     0.303 |     0.156 |
| 1800-1999 |     0.474 |     0.073 |     0.301 |     0.152 |
| 2000-2199 |     0.489 |     0.065 |     0.31  |     0.136 |
| 2200-2399 |     0.475 |     0.06  |     0.315 |     0.15  |

Features whose weights differ most between classes (mean over bands and phases, standardised units):

| feature        | phrase                                |     0 |     1 |     2 |     3 |
|:---------------|:--------------------------------------|------:|------:|------:|------:|
| hangs_value    | leaves material hanging               | -4.39 | -0.56 | -2.22 | -1.26 |
| see_gain       | wins material (after exchanges)       |  5.03 |  1.44 |  3.68 |  3.84 |
| center_control | controls the centre                   |  0.49 | -0.07 |  1.03 | -0.38 |
| escapes        | rescues a piece that was under attack |  0.22 | -0.02 |  1.02 |  1.26 |
| is_capture     | is a capture                          |  0.49 |  0.34 |  0.14 | -0.57 |
| advance        | advances a piece                      | -0.37 |  0.08 | -0.06 |  0.57 |
| threat_value   | creates a threat on enemy material    |  0.01 |  0.24 |  0.86 |  0.93 |
| allows_mate    | allows mate in one                    | -0.41 |  0.06 | -0.81 | -0.31 |
| opp_mobility   | leaves the opponent more moves        | -0.93 | -0.14 | -0.65 | -0.16 |
| early_queen    | brings the queen out early            | -0.14 |  0.02 | -0.6  |  0.18 |
| mobility       | increases own mobility                |  0.93 |  0.45 |  0.62 |  0.19 |
| piece_bishop   | moves a bishop                        | -0.2  |  0.05 | -0.4  |  0.3  |

Mean class responsibility (posterior class probability given the chosen move):

| by             | value      |    r0 |    r1 |    r2 |    r3 |
|:---------------|:-----------|------:|------:|------:|------:|
| clock_quintile | 0          | 0.444 | 0.105 | 0.299 | 0.153 |
| clock_quintile | 1          | 0.432 | 0.111 | 0.299 | 0.159 |
| clock_quintile | 2          | 0.431 | 0.114 | 0.296 | 0.159 |
| clock_quintile | 3          | 0.438 | 0.112 | 0.288 | 0.162 |
| clock_quintile | 4          | 0.441 | 0.109 | 0.294 | 0.156 |
| phase          | endgame    | 0.447 | 0.098 | 0.299 | 0.156 |
| phase          | middlegame | 0.438 | 0.107 | 0.299 | 0.156 |
| phase          | opening    | 0.434 | 0.117 | 0.288 | 0.161 |
| tactical       | False      | 0.436 | 0.102 | 0.303 | 0.159 |
| tactical       | True       | 0.438 | 0.119 | 0.287 | 0.157 |
| band           | 0          | 0.358 | 0.206 | 0.264 | 0.173 |
| band           | 1          | 0.393 | 0.154 | 0.285 | 0.168 |
| band           | 2          | 0.416 | 0.125 | 0.292 | 0.167 |
| band           | 3          | 0.444 | 0.096 | 0.295 | 0.165 |
| band           | 4          | 0.472 | 0.075 | 0.301 | 0.151 |
| band           | 5          | 0.486 | 0.064 | 0.314 | 0.135 |
| band           | 6          | 0.482 | 0.061 | 0.311 | 0.147 |

## Group-level model analysed: hybrid, K = 4 (seed 0)

- NLL prior 2.1329, LOO 2.1590, control 2.1717.
- Gain from the player's other moves: -0.0261 nats [90% CI -0.0306, -0.0213].
- Persistence (control − LOO): +0.0127 nats [90% CI +0.0073, +0.0179]. Intervals resample whole player-games.
- Stability vs seed 1: mean correlation of matched class weights 0.926; mixing weights [0.20200000703334808, 0.4569999873638153, 0.1679999977350235, 0.1720000058412552] vs [0.17299999296665192, 0.49900001287460327, 0.1509999930858612, 0.1770000010728836].

Mixing weights π by band:

| band      |   class 0 |   class 1 |   class 2 |   class 3 |
|:----------|----------:|----------:|----------:|----------:|
| 1000-1199 |     0.221 |     0.343 |     0.258 |     0.178 |
| 1200-1399 |     0.187 |     0.427 |     0.217 |     0.17  |
| 1400-1599 |     0.176 |     0.477 |     0.168 |     0.178 |
| 1600-1799 |     0.194 |     0.512 |     0.116 |     0.178 |
| 1800-1999 |     0.147 |     0.579 |     0.114 |     0.16  |
| 2000-2199 |     0.148 |     0.571 |     0.089 |     0.191 |
| 2200-2399 |     0.139 |     0.583 |     0.097 |     0.182 |

Features whose weights differ most between classes (mean over bands and phases, standardised units):

| feature             | phrase                                |     0 |     1 |     2 |     3 |
|:--------------------|:--------------------------------------|------:|------:|------:|------:|
| see_gain            | wins material (after exchanges)       |  3.49 |  4.79 |  1.56 |  2.99 |
| hangs_value         | leaves material hanging               | -1.23 | -3.79 | -1.16 | -1.91 |
| creates_isolated    | creates isolated pawns                | -0.02 | -0.01 |  0.18 | -0.49 |
| allows_mate         | allows mate in one                    | -0.14 | -0.78 | -0.14 | -0.27 |
| opp_mobility        | leaves the opponent more moves        | -0.51 | -0.84 | -0.24 | -0.34 |
| simplify_when_ahead | trades pieces when ahead              |  0.24 | -0.08 |  0.09 | -0.27 |
| is_check            | gives check                           |  0.13 | -0.29 |  0.01 |  0.05 |
| escapes             | rescues a piece that was under attack |  0.62 |  0.42 |  0.26 |  0.23 |
| threat_value        | creates a threat on enemy material    |  0.49 |  0.33 |  0.25 |  0.6  |
| center_control      | controls the centre                   |  0.16 |  0.39 |  0.16 |  0.5  |
| mobility            | increases own mobility                |  0.5  |  0.75 |  0.51 |  0.51 |
| is_capture          | is a capture                          |  0.31 |  0.35 |  0.3  |  0.1  |

Mean class responsibility (posterior class probability given the chosen move and the player's other moves):

| by             | value      |    r0 |    r1 |    r2 |    r3 |
|:---------------|:-----------|------:|------:|------:|------:|
| clock_quintile | 0          | 0.176 | 0.524 | 0.129 | 0.17  |
| clock_quintile | 1          | 0.175 | 0.503 | 0.14  | 0.182 |
| clock_quintile | 2          | 0.185 | 0.496 | 0.151 | 0.169 |
| clock_quintile | 3          | 0.182 | 0.486 | 0.157 | 0.175 |
| clock_quintile | 4          | 0.178 | 0.484 | 0.169 | 0.168 |
| phase          | endgame    | 0.174 | 0.545 | 0.118 | 0.162 |
| phase          | middlegame | 0.175 | 0.507 | 0.142 | 0.176 |
| phase          | opening    | 0.188 | 0.475 | 0.166 | 0.17  |
| tactical       | False      | 0.177 | 0.51  | 0.139 | 0.174 |
| tactical       | True       | 0.182 | 0.487 | 0.159 | 0.172 |
| band           | 0          | 0.224 | 0.339 | 0.272 | 0.165 |
| band           | 1          | 0.184 | 0.445 | 0.209 | 0.162 |
| band           | 2          | 0.184 | 0.47  | 0.174 | 0.172 |
| band           | 3          | 0.212 | 0.502 | 0.114 | 0.172 |
| band           | 4          | 0.159 | 0.563 | 0.116 | 0.162 |
| band           | 5          | 0.142 | 0.583 | 0.085 | 0.19  |
| band           | 6          | 0.156 | 0.573 | 0.084 | 0.187 |

Mean entropy of the group-level class posterior: 0.771 nats (max 1.386). Low entropy means the player-game's style is identifiable.
