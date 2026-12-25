# Blunder rates: humans vs a bot sampling from each model (validation, 7,000 positions)

`scripts/blunders_final.py`. Lichess's rule on Stockfish depth-10 scores: a drop in winning chances of ≥ 0.3 (15 win-% points) from the best move is a blunder, ≥ 0.2 a mistake or worse. Model columns: the probability a bot sampling from the model plays such a move. Percent.

## Blunders

|   band |   positions |   human blunder |   v3f blunder |   B blunder |   B + careless blunder |
|-------:|------------:|----------------:|--------------:|------------:|-----------------------:|
|   1000 |        1000 |            10.4 |          17   |        14.7 |                   14.2 |
|   1200 |        1000 |             8.1 |          15.9 |        12.9 |                   12.2 |
|   1400 |        1000 |             7.9 |          17   |        14.4 |                   13.8 |
|   1600 |        1000 |             6.9 |          16   |        12.5 |                   12.3 |
|   1800 |        1000 |             6   |          15.7 |        12.3 |                   11.8 |
|   2000 |        1000 |             5.3 |          18.2 |        13.9 |                   13.9 |
|   2200 |        1000 |             3.3 |          17.7 |        12.4 |                   12.2 |

## Mistakes or worse

|   band |   human mistake+ |   v3f mistake+ |   B mistake+ |   B + careless mistake+ |
|-------:|-----------------:|---------------:|-------------:|------------------------:|
|   1000 |             15.1 |           23.8 |         21.1 |                    20.5 |
|   1200 |             12.7 |           22.3 |         18.9 |                    18.1 |
|   1400 |             11.9 |           23.7 |         20.8 |                    20.1 |
|   1600 |             11.3 |           22.8 |         18.9 |                    18.6 |
|   1800 |              9.4 |           23.1 |         18.9 |                    18.3 |
|   2000 |             10.1 |           26.7 |         21.5 |                    21.5 |
|   2200 |              7.1 |           25.6 |         19.6 |                    19.3 |

