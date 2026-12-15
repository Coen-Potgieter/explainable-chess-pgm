# M5 results (validation split)

Contrast: 1200-1399 vs 2000-2199.

| Metric | Value |
| --- | --- |
| positions | 27760 |
| contrast_top_move_differs | 4210 |
| contrast_share | 0.1517 |
| contrast_top_driver_credible_share | 0.9907 |
| stability_posterior_top_feature_agreement | 0.9636 |
| stability_subsample_top_feature_agreement | 0.9447 |
| stability_subsample_spearman_mean | 0.9993 |
| deletion_flip_rate_top | 0.5492 |
| deletion_flip_rate_random | 0.2188 |

## Most frequent top drivers of rating contrasts

The single largest term behind each contrast: the feature, and whether the stronger band is more drawn to or more put off by it than the weaker band.

| feature          | strong_band_is   | phrase                          |   count |   share |
|:-----------------|:-----------------|:--------------------------------|--------:|--------:|
| hangs_value      | more put off by  | leaves material hanging         |     636 |  0.1511 |
| is_check         | more put off by  | gives check                     |     586 |  0.1392 |
| see_gain         | more drawn to    | wins material (after exchanges) |     552 |  0.1311 |
| piece_knight     | more put off by  | moves a knight                  |     497 |  0.1181 |
| king_pressure    | more put off by  | attacks the enemy king          |     293 |  0.0696 |
| rook_open_file   | more drawn to    | puts a rook on an open file     |     199 |  0.0473 |
| develops         | more drawn to    | develops a minor piece          |     192 |  0.0456 |
| piece_bishop     | more put off by  | moves a bishop                  |     156 |  0.0371 |
| mobility         | more drawn to    | increases own mobility          |     128 |  0.0304 |
| opp_mobility     | more put off by  | leaves the opponent more moves  |     118 |  0.028  |
| is_capture       | more put off by  | is a capture                    |      93 |  0.0221 |
| center_control   | more drawn to    | controls the centre             |      88 |  0.0209 |
| creates_isolated | more put off by  | creates isolated pawns          |      78 |  0.0185 |
| passed_push      | more put off by  | pushes a passed pawn            |      75 |  0.0178 |
| creates_doubled  | more put off by  | creates doubled pawns           |      71 |  0.0169 |

See `examples.md` for worked examples.

## Stress test: credible top drivers under wider posteriors

Posterior deviations inflated by k to correct for mean-field SVI's narrow intervals (SVI/NUTS SD ratio: median 0.82, worst decile 0.46).

| k | Credible top-driver share |
| --- | --- |
| 1.00 | 0.991 |
| 1.22 | 0.982 |
| 2.17 | 0.943 |
