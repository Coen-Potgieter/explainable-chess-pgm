# Data lift (scheme six, scored on new validation)

Same features and recipe, fitted on the old training data (the v2 games re-featurised, data/v3/old/processed, 225k positions) or the new (data/v3/processed, 420k); both scored on the new validation split. dnll = new-data fit minus old-data fit (negative = the new data helps), 90% interval resampling games.

| model           |    nll |   top1 |   top3 |   nll_opening |   nll_middlegame |   nll_endgame |     dnll |   dnll_lo |   dnll_hi |
|:----------------|-------:|-------:|-------:|--------------:|-----------------:|--------------:|---------:|----------:|----------:|
| v2 old-data fit | 2.1525 | 0.3655 | 0.6505 |        2.3128 |           2.152  |        1.7681 | nan      |  nan      |  nan      |
| v2 new-data fit | 2.1509 | 0.3661 | 0.6502 |        2.3134 |           2.1511 |        1.7576 |  -0.0017 |   -0.0025 |   -0.0009 |
| v3 old-data fit | 2.0508 | 0.4026 | 0.6759 |        1.9915 |           2.1415 |        1.7611 | nan      |  nan      |  nan      |
| v3 new-data fit | 2.0446 | 0.4019 | 0.6764 |        1.9783 |           2.1402 |        1.7483 |  -0.0062 |   -0.0073 |   -0.0052 |

