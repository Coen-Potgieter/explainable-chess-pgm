# Candidate selection vs full width at depth 2 (docs/design.md §3.10)

M10 subsample, validation 7,000 positions; mixture of depth 0 and depth 2 (fit_b.py). gap = NLL minus d2full's (positive = worse), 90% interval resampling games; bar: gap < 0.01. Modes d2_r<replies>_f<follow-ups>: f = full width, hK / pK = forcing + K quiet moves by habit / policy, trailing r = unselected replies kept at depth 1. same_max: share of replies whose pruned max equals the full max (full-width replies only); mean_shortfall in evaluator units.

| mode         |    nll |   gain_vs_v3f |   leaves_M |   leaves_vs_full |   rust_s |      gap |       lo |       hi |   passes |   same_max |   mean_shortfall |
|:-------------|-------:|--------------:|-----------:|-----------------:|---------:|---------:|---------:|---------:|---------:|-----------:|-----------------:|
| d2full       | 2.0124 |        0.1344 |    18.2021 |           1      |      651 | nan      | nan      | nan      |      nan |   nan      |         nan      |
| d2_rd6c_ff   | 2.0166 |        0.1302 |    18.2021 |           1      |      181 |   0.0042 |   0.0016 |   0.0068 |        1 |   nan      |         nan      |
| d2_rf_fv12   | 2.0177 |        0.1291 |    18.2021 |           1      |      357 |   0.0053 |   0.0007 |   0.0095 |        1 |     0.9488 |           0.093  |
| d2_rd6_ff    | 2.0188 |        0.1279 |     4.8292 |           0.2653 |      163 |   0.0065 |   0.0023 |   0.0103 |        1 |   nan      |         nan      |
| d2_rd6c_fv12 | 2.0217 |        0.125  |    18.2021 |           1      |      133 |   0.0093 |   0.0049 |   0.014  |        1 |   nan      |         nan      |
| d2_rf_fv6    | 2.0254 |        0.1214 |    18.2021 |           1      |      264 |   0.013  |   0.0073 |   0.0184 |        0 |     0.9028 |           0.1893 |
| d2_rd6c_fv6  | 2.0304 |        0.1163 |    18.2021 |           1      |       92 |   0.018  |   0.0125 |   0.0237 |        0 |   nan      |         nan      |
| d2_rf_fh6    | 2.0313 |        0.1154 |    18.2021 |           1      |      172 |   0.019  |   0.0118 |   0.0259 |        0 |     0.608  |           0.4967 |
| d2_rh6_ff    | 2.035  |        0.1117 |     4.8292 |           0.2653 |      146 |   0.0226 |   0.0152 |   0.0302 |        0 |   nan      |         nan      |
| d2_rp6_fp6   | 2.0369 |        0.1099 |     4.8292 |           0.2653 |       70 |   0.0245 |   0.0172 |   0.0318 |        0 |   nan      |         nan      |
| d2_rh6r_fh6  | 2.0372 |        0.1096 |    18.2021 |           1      |       55 |   0.0248 |   0.0175 |   0.0318 |        0 |   nan      |         nan      |
| d2_rd6c_fv3  | 2.0372 |        0.1095 |    18.2021 |           1      |       80 |   0.0248 |   0.0176 |   0.0316 |        0 |   nan      |         nan      |
| d2_rh12_fh12 | 2.0373 |        0.1094 |     7.9649 |           0.4376 |      115 |   0.025  |   0.0179 |   0.0326 |        0 |   nan      |         nan      |
| d2cand       | 2.038  |        0.1088 |     4.8292 |           0.2653 |      nan |   0.0256 |   0.0176 |   0.0343 |        0 |   nan      |         nan      |

