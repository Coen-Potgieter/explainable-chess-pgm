# Numbers quoted in the paper that no other script writes

`scripts/paper_numbers.py`.

## Final fit: the depth-3 share among the lookahead components
From the fitted parameters in `results/v3/final_full_test.md` (fixed: official v3f + B): depth 3 / (depth 1 + depth 2 + depth 3).

|   band |   no lookahead |   depth 3 |   depth 3 among lookahead |   tau |   beta |
|-------:|---------------:|----------:|--------------------------:|------:|-------:|
|   1000 |          0.746 |     0.123 |                     0.486 | 0.518 |  2.657 |
|   1200 |          0.699 |     0.154 |                     0.513 | 0.507 |  2.385 |
|   1400 |          0.671 |     0.195 |                     0.595 | 0.479 |  2.246 |
|   1600 |          0.623 |     0.222 |                     0.589 | 0.477 |  1.96  |
|   1800 |          0.576 |     0.256 |                     0.604 | 0.477 |  1.862 |
|   2000 |          0.54  |     0.291 |                     0.633 | 0.454 |  1.88  |
|   2200 |          0.506 |     0.341 |                     0.689 | 0.466 |  1.899 |
## Cost of the selection against full width (development sample)
7,000 validation positions; each depth mixed with depth 0; selection NLL minus full-width NLL, paired, 90% intervals resampling games (`run_m10.boot_gain`, seed 0).

|   depth |   selection NLL |   full-width NLL |   cost of the selection |     lo |     hi |
|--------:|----------------:|-----------------:|------------------------:|-------:|-------:|
|       2 |          2.0217 |           2.0124 |                  0.0093 | 0.005  | 0.014  |
|       3 |          2.0126 |           1.9979 |                  0.0147 | 0.0104 | 0.0195 |
|       4 |          1.9982 |           1.9801 |                  0.0181 | 0.0122 | 0.0241 |
## The Two Knights example (explanations section)
FEN `r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4`, demo model (`web/public/model`), `web_v3.contrast` with bands 1200 and 2000.

- favourite at 1200: Ng5; at 2000: d3
- P(2000's favourite) at 1200, 2000: 0.216, 0.487
- P(1200's favourite) at 1200, 2000: 0.355, 0.199
- change in log odds from principles: 1.337 (factor 3.81)
- change in log odds from lookahead: 0.059 (factor 1.06)
- largest principle terms (difference in weights times difference in features, towards the 2000's favourite):
  - {"value": 0.36230462403443126, "lo": 0.3322538769011229, "hi": 0.39611907086025583, "credible": true, "feature": "habit", "phrase": "", "compare": "", "binary": false, "x_a": 0.0, "x_c": 0.0, "dw": 0.0, "piece_a": "pawn", "piece_c": "knight"}
  - {"value": 0.14021192384235565, "lo": 0.12335271747297769, "hi": 0.15687215991931866, "credible": true, "feature": "m_pop_band", "phrase": "is popular at this rating in this opening", "compare": "is a more common choice at this rating in this opening", "binary": false, "x_a": -0.784948748254214, "x_c": -1.3834988941650914, "dw": 0.4963177335262299}
  - {"value": 0.12257277492479585, "lo": 0.09267878445021903, "hi": 0.16288522646237097, "credible": true, "feature": "s_center_control", "phrase": "controls the centre", "compare": "controls the centre more", "binary": false, "x_a": 0.0, "x_c": -2.0, "dw": 0.1384110601246357}
  - {"value": -0.06513489789094196, "lo": -0.08000654932649838, "hi": -0.050123143598028504, "credible": true, "feature": "m_pop_gap", "phrase": "is favoured more by 2200+ players than by this rating", "compare": "is more of a 2200+ favourite, relative to this rating,", "binary": false, "x_a": 0.16740430843721987, "x_c": -0.1511456664816162, "dw": -0.2130759136751294}
  - {"value": 0.05697692498677597, "lo": 0.03309997496893712, "hi": 0.08789760173618147, "credible": true, "feature": "s_king_pressure", "phrase": "puts pressure on the enemy king", "compare": "puts more pressure on the enemy king", "binary": false, "x_a": 1.0, "x_c": 2.0, "dw": -0.08867717787623405}
  - {"value": 0.04013056861244171, "lo": 0.026572472279865218, "hi": 0.05330744548168614, "credible": true, "feature": "s_threat", "phrase": "creates a threat", "compare": "creates bigger threats", "binary": false, "x_a": 0.0, "x_c": 1.0, "dw": -0.07199599698185921}
  - {"value": 0.038054210989497225, "lo": 0.027420544453267224, "hi": 0.05097201331942179, "credible": true, "feature": "m_advance", "phrase": "advances a piece", "compare": "moves a piece further forward", "binary": false, "x_a": 0.14285714285714285, "x_c": 0.2857142857142857, "dw": -0.05913535550236702}
  - {"value": -0.01423888953095953, "lo": -0.01698489081082032, "hi": -0.010947694560918316, "credible": true, "feature": "s_opp_mobility", "phrase": "gives the opponent more moves", "compare": "gives the opponent more moves", "binary": false, "x_a": 2.9, "x_c": 2.8, "dw": -0.15068786203861237}
## Stockfish depth-10 mixture: top-1 and top-3 (development sample)
7,000 validation positions; refitted with the recipe of `scripts/fit_controls.py` (SF_d10 mixture).

NLL 1.9286, top-1 0.4359, top-3 0.7127 (157 iterations)
## Test split: uniform baseline and paired gains
56,000 test positions, weighted by `w`. Uniform: log of the number of legal moves, and 1 / that number for top-1. Gains in nats; 90% intervals resampling games (as everywhere else) and, as a check, resampling players (9,149 movers, 14,000 games).

| quantity                                         |   value |       lo |       hi |   lo (players) |   hi (players) |
|:-------------------------------------------------|--------:|---------:|---------:|---------------:|---------------:|
| uniform over legal moves: NLL                    |  3.2712 | nan      | nan      |       nan      |       nan      |
| uniform over legal moves: top-1                  |  0.0542 | nan      | nan      |       nan      |       nan      |
| lookahead: official v3f minus final              |  0.1015 |   0.0975 |   0.1056 |         0.0975 |         0.1055 |
| final against per-band maximum likelihood (v3f)  |  0.1349 |   0.1305 |   0.1391 |         0.1305 |         0.1392 |
| official v3f against per-band maximum likelihood |  0.0335 |   0.0315 |   0.0353 |         0.0314 |         0.0354 |
| final minus Maia-1                               |  0.4612 |   0.4529 |   0.4691 |         0.453  |         0.4697 |
## Selected weights of the official v3f fit, by band
`data/v3/fits/r2f_v3f_six.npz`, 200 posterior draws; weights per standard deviation of the feature.

| feature          | cell                      | stat   |   1000 |   1200 |   1400 |   1600 |   1800 |   2000 |   2200 |
|:-----------------|:--------------------------|:-------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| s_material       | opening                   | mean   |   3.67 |   4.04 |   4.27 |   4.55 |   4.68 |   5.09 |   5.3  |
| s_material       | opening                   | median |   3.67 |   4.04 |   4.27 |   4.55 |   4.69 |   5.09 |   5.3  |
| s_material       | middlegame with queens    | mean   |   2.23 |   2.69 |   2.86 |   3.47 |   3.69 |   3.75 |   3.77 |
| s_material       | middlegame with queens    | median |   2.23 |   2.69 |   2.86 |   3.47 |   3.69 |   3.75 |   3.76 |
| s_material       | queen endgame             | mean   |   1.43 |   1.53 |   1.83 |   1.61 |   1.66 |   1.74 |   1.87 |
| s_material       | queen endgame             | median |   1.43 |   1.53 |   1.83 |   1.61 |   1.66 |   1.73 |   1.87 |
| s_material       | rook endgame              | mean   |   2.85 |   3.2  |   3.67 |   3.8  |   4.19 |   3.99 |   4.15 |
| s_material       | rook endgame              | median |   2.85 |   3.2  |   3.67 |   3.8  |   4.19 |   3.99 |   4.16 |
| s_material       | minor-piece endgame       | mean   |   2.44 |   2.79 |   3.43 |   4.04 |   4.5  |   4.76 |   4.84 |
| s_material       | minor-piece endgame       | median |   2.44 |   2.78 |   3.42 |   4.03 |   4.49 |   4.75 |   4.83 |
| s_swing          | opening                   | mean   |   2.78 |   3    |   3.36 |   3.75 |   4.15 |   4.15 |   4.25 |
| s_swing          | opening                   | median |   2.78 |   3    |   3.36 |   3.75 |   4.15 |   4.15 |   4.25 |
| s_swing          | middlegame with queens    | mean   |   2.19 |   2.49 |   2.73 |   3.09 |   3.38 |   3.43 |   3.54 |
| s_swing          | middlegame with queens    | median |   2.19 |   2.49 |   2.73 |   3.09 |   3.38 |   3.43 |   3.54 |
| s_swing          | queen endgame             | mean   |   2.15 |   2.34 |   2.65 |   2.89 |   3.13 |   3.09 |   2.93 |
| s_swing          | queen endgame             | median |   2.15 |   2.34 |   2.66 |   2.88 |   3.14 |   3.09 |   2.94 |
| s_swing          | rook endgame              | mean   |   3    |   3.42 |   3.65 |   3.85 |   4.05 |   4.06 |   3.9  |
| s_swing          | rook endgame              | median |   3    |   3.42 |   3.65 |   3.85 |   4.04 |   4.06 |   3.9  |
| s_swing          | minor-piece endgame       | mean   |   2.95 |   3.67 |   4.44 |   4.96 |   5.42 |   5.59 |   5.38 |
| s_swing          | minor-piece endgame       | median |   2.95 |   3.67 |   4.44 |   4.96 |   5.41 |   5.59 |   5.37 |
| m_pop_band       | opening                   | mean   |   1.71 |   1.77 |   1.85 |   1.86 |   1.99 |   2.26 |   2.62 |
| m_pop_band       | opening                   | median |   1.71 |   1.77 |   1.85 |   1.86 |   1.99 |   2.26 |   2.61 |
| m_pop_gap        | opening                   | mean   |  -0.04 |  -0.05 |  -0.08 |  -0.11 |  -0.18 |  -0.27 |  -0.13 |
| m_pop_gap        | opening                   | median |  -0.04 |  -0.06 |  -0.08 |  -0.11 |  -0.19 |  -0.27 |  -0.13 |
| s_center_control | opening                   | mean   |   0.14 |   0.15 |   0.16 |   0.2  |   0.22 |   0.29 |   0.33 |
| s_center_control | opening                   | median |   0.14 |   0.15 |   0.15 |   0.2  |   0.22 |   0.29 |   0.33 |
| s_center_control | rook endgame              | mean   |  -0.09 |  -0.08 |  -0.04 |  -0.04 |  -0.06 |  -0.1  |  -0.15 |
| s_center_control | rook endgame              | median |  -0.09 |  -0.08 |  -0.04 |  -0.04 |  -0.06 |  -0.1  |  -0.15 |
| s_center_control | minor-piece endgame       | mean   |  -0.14 |  -0.11 |  -0.15 |  -0.15 |  -0.08 |  -0.09 |  -0.08 |
| s_center_control | minor-piece endgame       | median |  -0.14 |  -0.11 |  -0.15 |  -0.15 |  -0.08 |  -0.09 |  -0.08 |
| s_threat         | opening                   | mean   |   0.3  |   0.28 |   0.25 |   0.22 |   0.23 |   0.21 |   0.21 |
| s_threat         | opening                   | median |   0.3  |   0.28 |   0.25 |   0.22 |   0.23 |   0.21 |   0.21 |
| s_king_pressure  | opening                   | mean   |  -0.07 |  -0.17 |  -0.2  |  -0.25 |  -0.25 |  -0.26 |  -0.34 |
| s_king_pressure  | opening                   | median |  -0.07 |  -0.17 |  -0.2  |  -0.25 |  -0.25 |  -0.26 |  -0.33 |
| s_king_shield    | opening                   | mean   |   0.19 |   0.26 |   0.3  |   0.27 |   0.3  |   0.33 |   0.38 |
| s_king_shield    | opening                   | median |   0.19 |   0.26 |   0.29 |   0.27 |   0.3  |   0.32 |   0.38 |
| s_king_shield    | middlegame with queens    | mean   |   0.17 |   0.28 |   0.34 |   0.48 |   0.45 |   0.48 |   0.47 |
| s_king_shield    | middlegame with queens    | median |   0.17 |   0.28 |   0.34 |   0.47 |   0.44 |   0.48 |   0.47 |
| s_king_shield    | middlegame without queens | mean   |   0.15 |   0.18 |   0.16 |   0.15 |   0.18 |   0.13 |   0.09 |
| s_king_shield    | middlegame without queens | median |   0.15 |   0.18 |   0.16 |   0.15 |   0.18 |   0.13 |   0.09 |
| s_king_shield    | queen endgame             | mean   |  -0.14 |  -0.19 |  -0.21 |  -0.17 |  -0.14 |  -0.24 |  -0.3  |
| s_king_shield    | queen endgame             | median |  -0.14 |  -0.18 |  -0.21 |  -0.17 |  -0.13 |  -0.23 |  -0.29 |
| s_king_shield    | rook endgame              | mean   |  -0.13 |  -0.17 |  -0.2  |  -0.21 |  -0.24 |  -0.19 |  -0.23 |
| s_king_shield    | rook endgame              | median |  -0.13 |  -0.16 |  -0.2  |  -0.21 |  -0.24 |  -0.19 |  -0.24 |
| s_king_shield    | minor-piece endgame       | mean   |  -0.31 |  -0.43 |  -0.35 |  -0.35 |  -0.34 |  -0.36 |  -0.32 |
| s_king_shield    | minor-piece endgame       | median |  -0.31 |  -0.44 |  -0.34 |  -0.35 |  -0.34 |  -0.36 |  -0.32 |
