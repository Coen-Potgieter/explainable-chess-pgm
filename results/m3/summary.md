# M3 results (validation split)

- Independent band × phase MLE (L2 = 0.0001): val NLL = 2.1896
- Hierarchical random-walk model (v2), SVI posterior mean: val NLL = 2.1872

## Random-walk step size tau per feature (small = flat across rating)

| feature             |   tau_mean |   tau_q05 |   tau_q95 |
|:--------------------|-----------:|----------:|----------:|
| creates_doubled     |     0.0171 |    0.0159 |    0.0185 |
| early_queen         |     0.0178 |    0.0164 |    0.0194 |
| creates_isolated    |     0.0186 |    0.0162 |    0.0209 |
| center_pawn         |     0.02   |    0.0177 |    0.0225 |
| passed_push         |     0.0213 |    0.0192 |    0.0234 |
| is_mate             |     0.0263 |    0.0224 |    0.0303 |
| is_recapture        |     0.0299 |    0.0269 |    0.033  |
| promotes            |     0.0341 |    0.0274 |    0.0411 |
| rook_open_file      |     0.0352 |    0.0293 |    0.0422 |
| is_capture          |     0.0357 |    0.0334 |    0.0381 |
| king_activity       |     0.0396 |    0.0364 |    0.0429 |
| castles             |     0.0404 |    0.0374 |    0.0434 |
| piece_rook          |     0.0421 |    0.0367 |    0.0479 |
| piece_bishop        |     0.0424 |    0.0411 |    0.0437 |
| threat_value        |     0.0426 |    0.0379 |    0.0479 |
| retreat             |     0.0487 |    0.0423 |    0.0566 |
| piece_knight        |     0.0509 |    0.0495 |    0.0524 |
| is_check            |     0.052  |    0.0505 |    0.0534 |
| forfeits_castling   |     0.0526 |    0.0425 |    0.0643 |
| simplify_when_ahead |     0.0573 |    0.0508 |    0.0645 |
| king_exposure       |     0.0597 |    0.0445 |    0.0766 |
| advance             |     0.0616 |    0.0573 |    0.066  |
| piece_king          |     0.0617 |    0.0584 |    0.0652 |
| center_control      |     0.0619 |    0.0566 |    0.0669 |
| develops            |     0.0623 |    0.0603 |    0.0641 |
| piece_queen         |     0.0775 |    0.0688 |    0.0865 |
| escapes             |     0.0811 |    0.0723 |    0.0909 |
| king_shield         |     0.0839 |    0.0775 |    0.0908 |
| mobility            |     0.0867 |    0.0795 |    0.0938 |
| king_pressure       |     0.097  |    0.089  |    0.1039 |
| opp_mobility        |     0.1272 |    0.1235 |    0.1313 |
| allows_mate         |     0.1357 |    0.1264 |    0.1451 |
| see_gain            |     0.2559 |    0.2506 |    0.2617 |
| hangs_value         |     0.3313 |    0.3242 |    0.3387 |

## Learning curve: no pooling vs partial pooling

The baseline's L2 is tuned on validation from {1e-4, 1e-3, 1e-2, 1e-1} at each size. gain = MLE NLL - hierarchical NLL (positive = pooling helps); wins = seeds where it helps.

|   n_per_band |   mle_nll |   v1_nll |   v2_nll |   v1_gain |   v1_wins |   v2_gain |   v2_gain_sd |   v2_wins |   seeds |
|-------------:|----------:|---------:|---------:|----------:|----------:|----------:|-------------:|----------:|--------:|
|          250 |    2.4153 |   2.418  |   2.3419 |   -0.0027 |         3 |    0.0734 |       0.1008 |         4 |       5 |
|         1000 |    2.2594 |   2.2111 |   2.2071 |    0.0483 |         5 |    0.0523 |       0.0031 |         5 |       5 |
|         4000 |    2.2034 |   2.1944 |   2.1938 |    0.009  |         5 |    0.0096 |       0.0008 |         5 |       5 |

![weights vs rating](weights_vs_rating.png)

## Robustness in the scarce-data regime: prior scale and scoring rule (v2)

Mean validation NLL over 5 seeds:

|   n_per_band |    mle |   v2_s2_plugin |   v2_s2_predictive |   v2_s1_plugin |   v2_s1_predictive |
|-------------:|-------:|---------------:|-------------------:|---------------:|-------------------:|
|          250 | 2.4153 |         2.3419 |             2.2286 |         2.3406 |             2.2274 |
|         1000 | 2.2594 |         2.2071 |             2.1991 |         2.207  |             2.199  |

Seeds (of 5) where the hierarchical model beats the tuned MLE:

|   n_per_band |   v2_s2_plugin |   v2_s2_predictive |   v2_s1_plugin |   v2_s1_predictive |
|-------------:|---------------:|-------------------:|---------------:|-------------------:|
|          250 |              4 |                  5 |              4 |                  5 |
|         1000 |              5 |                  5 |              5 |                  5 |

Worst seed, NLL minus MLE NLL (positive = worse than MLE):

|   n_per_band |   v2_s2_plugin |   v2_s2_predictive |   v2_s1_plugin |   v2_s1_predictive |
|-------------:|---------------:|-------------------:|---------------:|-------------------:|
|          250 |         0.0844 |            -0.1662 |         0.0805 |            -0.1666 |
|         1000 |        -0.0477 |            -0.0567 |        -0.0478 |            -0.0567 |

## Is the predictive advantage just calibration? (oracle temperature on validation)

Mean over 3 seeds. `*_oracle_T` rescales plug-in utilities by the temperature that is best *on validation itself*, an upper bound for calibration alone. T > 1 = plug-in was overconfident.

|   n_per_band |   mle_plugin |   mle_oracle_T |   T_mle |   v2_plugin |   v2_oracle_T |   T_v2 |   v2_predictive |
|-------------:|-------------:|---------------:|--------:|------------:|--------------:|-------:|----------------:|
|          250 |       2.4063 |         2.3933 |   1.163 |      2.3818 |        2.3571 | 1.228  |          2.2313 |
|         1000 |       2.2599 |         2.255  |   1.096 |      2.2082 |        2.207  | 1.0458 |          2.1996 |

Full-data v2 posterior: plug-in 2.1872, oracle-T 2.1872 (T = 0.998), predictive 2.1867.

## Calibration check: mean-field SVI vs NUTS (middlegame, 1000 positions/band)

- NUTS: 2 chains × 400 draws, divergences = 4, max R-hat = 1.024, min ESS = 218
- Posterior SD ratio SVI/NUTS over all band × feature weights: 10% = 0.46, median = 0.82, 90% = 1.17
- |SVI mean - NUTS mean| in NUTS SDs: median = 0.30, 90% = 0.78
- Correlation of tau (SVI vs NUTS) across features: 0.98
