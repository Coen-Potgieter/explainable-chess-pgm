# Blunder rate by full-width depth (validation, 7,000 positions)

`scripts/blunders_depth.py`. Lichess's rule on Stockfish depth-10 scores (a drop in winning chances of ≥ 0.3 from the best move). Models refitted as `fit_b.py --suffix _rs --mixture-only` (each depth mixed with depth 0; the all-depths mixture). Percent of moves.

## A bot sampling from the model (humans: rate in the games)

| model      |   1000 |   1200 |   1400 |   1600 |   1800 |   2000 |   2200 |   all |
|:-----------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|------:|
| humans     |   10.4 |    8.1 |    7.9 |    6.9 |    6   |    5.3 |    3.3 |   6.8 |
| v3f        |   17   |   15.9 |   17   |   16   |   15.7 |   18.2 |   17.7 |  16.8 |
| depth 1    |   15.6 |   14.1 |   15.2 |   13.9 |   13.9 |   15.9 |   14.6 |  14.8 |
| depth 2    |   14.9 |   12.8 |   14.4 |   12.7 |   12.4 |   14.2 |   12.9 |  13.5 |
| depth 3    |   14.5 |   12.7 |   14.1 |   12.3 |   12.2 |   13.3 |   11.8 |  13   |
| depth 4    |   14   |   12.3 |   13.8 |   11.6 |   11.7 |   12.8 |   10.5 |  12.4 |
| depth 5    |   13.9 |   12   |   13.5 |   11.4 |   11.5 |   12.1 |   10   |  12.1 |
| all depths |   13.9 |   11.9 |   13.4 |   10.7 |   11.3 |   11.9 |    9.8 |  11.9 |

## A bot playing the model's most likely move

| model      |   1000 |   1200 |   1400 |   1600 |   1800 |   2000 |   2200 |   all |
|:-----------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|------:|
| v3f        |    8.7 |    9.6 |    9.6 |    9.6 |    9.8 |   10.5 |   11.9 |  10   |
| depth 1    |    7.7 |    7.5 |    8.1 |    6.2 |    7.2 |    8.1 |    7.9 |   7.5 |
| depth 2    |    6.2 |    6   |    7.7 |    5.2 |    6.4 |    6.8 |    6.6 |   6.4 |
| depth 3    |    5.4 |    5.4 |    7.2 |    5   |    6.4 |    5.4 |    5.7 |   5.8 |
| depth 4    |    5.5 |    5   |    7.1 |    3.9 |    6   |    5.1 |    5   |   5.4 |
| depth 5    |    4.8 |    4.9 |    6.6 |    3.8 |    5.7 |    4.7 |    4.5 |   5   |
| all depths |    5.1 |    4.7 |    6.8 |    4.2 |    5.5 |    5   |    4.2 |   5.1 |

