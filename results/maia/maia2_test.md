# Maia-2 on the final test split

56,000 test positions of data/v3/final/ids.parquet (the same as results/v3/final_full_test.md). Maia-2 rapid (Tang et al. 2024, package maia2 0.11.0), raw policy masked to legal moves, no search, no game history (Maia-2 sees only the board). Real ratings: mover's and opponent's game ratings. Band-centre: the band centre for both, the information our model gets. NLL / top-k weighted by `w`; gain = NLL improvement over the named model, 90% intervals resampling games. For reference (final_full_test.md): final model 1.9487 / 0.4271 / 0.7059; Maia-1 1.4875 / 0.5185 / 0.8009.

| model                             |    nll |   top1 |   top3 |   nll (unweighted) | gain vs final model     | gain vs Maia-1             |
|:----------------------------------|-------:|-------:|-------:|-------------------:|:------------------------|:---------------------------|
| Maia-2 rapid, real ratings        | 1.5261 | 0.505  | 0.7885 |             1.5169 | 0.4226 [0.4138, 0.4304] | -0.0386 [-0.0436, -0.0335] |
| Maia-2 rapid, band-centre ratings | 1.5257 | 0.5058 | 0.7905 |             1.5162 | 0.4230 [0.4141, 0.4306] | -0.0382 [-0.0434, -0.0330] |

## NLL by band (weighted)

| model                                |   1000 |   1200 |   1400 |   1600 |   1800 |   2000 |   2200 |
|:-------------------------------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| Maia-2 rapid, real ratings           | 1.6761 | 1.597  | 1.5475 | 1.494  | 1.4825 | 1.436  | 1.4493 |
| Maia-2 rapid, band-centre ratings    | 1.6684 | 1.5974 | 1.5491 | 1.4962 | 1.4836 | 1.436  | 1.4493 |
| final model (principles + lookahead) | 2.026  | 1.9983 | 1.9684 | 1.9429 | 1.932  | 1.8992 | 1.8742 |
| Maia-1 (matched net)                 | 1.5875 | 1.5431 | 1.5115 | 1.4811 | 1.4746 | 1.3986 | 1.4162 |

