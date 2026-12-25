# Where the bot's excess blunders come from (diagnostic)

`scripts/diag_blunders.py`, candidate final model (B + careless), 7,000 Stockfish-scored validation positions. Blunder: Lichess's rule (winning-chance drop ≥ 0.3 from the best move, depth 10).

## Blunder rate by how the bot chooses (percent) and win-% lost per move

| band   |   human |   bot: sample |   bot: top 3 |   bot: top move |   human win% lost |   sample win% lost |   top-move win% lost |   legal moves |   blunder moves |
|:-------|--------:|--------------:|-------------:|----------------:|------------------:|-------------------:|---------------------:|--------------:|----------------:|
| 1000   |    10.4 |          14.2 |          7.9 |             5.3 |               5.4 |                6.8 |                  3   |          30.7 |            14.1 |
| 1200   |     8.1 |          12.2 |          7.5 |             5.6 |               4.6 |                6   |                  3.3 |          30.2 |            13.5 |
| 1400   |     7.9 |          13.8 |          8.6 |             7.1 |               4.4 |                6.8 |                  3.5 |          31.2 |            14.5 |
| 1600   |     6.9 |          12.3 |          7.9 |             5.9 |               3.8 |                6   |                  3.5 |          30.6 |            14.1 |
| 1800   |     6   |          11.8 |          8   |             6.1 |               3.5 |                6   |                  3.5 |          30.9 |            15   |
| 2000   |     5.3 |          13.9 |          8.9 |             6.6 |               3.1 |                6.5 |                  3.6 |          31.2 |            15.8 |
| 2200   |     3.3 |          12.2 |          8.2 |             6.2 |               2.5 |                6.1 |                  3.5 |          31.5 |            15.7 |
| all    |     6.8 |          12.9 |          8.1 |             6.1 |               3.9 |                6.3 |                  3.4 |          30.9 |            14.7 |

## The sampling bot's blunder mass by the blunder move's model probability

`p in [a, b)`: blunder rate (percent) contributed by blunder moves whose model probability is in [a, b); `n [a, b)`: how many such moves per position.

| band   |   p in [0%, 1%) |   n [0%, 1%) |   p in [1%, 5%) |   n [1%, 5%) |   p in [5%, 20%) |   n [5%, 20%) |   p in [20%, 100%) |   n [20%, 100%) |
|:-------|----------------:|-------------:|----------------:|-------------:|-----------------:|--------------:|-------------------:|----------------:|
| 1000   |             2.6 |         11   |             5.8 |          2.7 |              3.7 |           0.4 |                2   |             0.1 |
| 1200   |             2.4 |         11.1 |             4.2 |          2   |              3.2 |           0.3 |                2.5 |             0.1 |
| 1400   |             2.8 |         11.7 |             4.8 |          2.3 |              3.4 |           0.4 |                2.8 |             0.1 |
| 1600   |             2.1 |         11.8 |             4   |          1.8 |              3.4 |           0.4 |                2.8 |             0.1 |
| 1800   |             1.8 |         12.8 |             3.8 |          1.7 |              3.5 |           0.4 |                2.8 |             0.1 |
| 2000   |             2.2 |         13.1 |             4.5 |          2.1 |              4.2 |           0.4 |                2.9 |             0.1 |
| 2200   |             1.8 |         13.4 |             4   |          1.8 |              3.7 |           0.4 |                2.7 |             0.1 |
| all    |             2.2 |         12.1 |             4.4 |          2.1 |              3.6 |           0.4 |                2.6 |             0.1 |

## Calibration by move quality (percent)

Mean model probability of a move vs the share of such moves humans played. Calibrated: equal.

| band   | moves         |   mean model p |   share played by humans |
|:-------|:--------------|---------------:|-------------------------:|
| 1000   | blunder moves |            1   |                      0.7 |
| 1000   | other moves   |            5.2 |                      5.4 |
| 1200   | blunder moves |            0.9 |                      0.6 |
| 1200   | other moves   |            5.3 |                      5.5 |
| 1400   | blunder moves |            1   |                      0.5 |
| 1400   | other moves   |            5.2 |                      5.5 |
| 1600   | blunder moves |            0.9 |                      0.5 |
| 1600   | other moves   |            5.3 |                      5.6 |
| 1800   | blunder moves |            0.8 |                      0.4 |
| 1800   | other moves   |            5.5 |                      5.9 |
| 2000   | blunder moves |            0.9 |                      0.3 |
| 2000   | other moves   |            5.6 |                      6.1 |
| 2200   | blunder moves |            0.8 |                      0.2 |
| 2200   | other moves   |            5.6 |                      6.1 |
| all    | blunder moves |            0.9 |                      0.5 |
| all    | other moves   |            5.4 |                      5.7 |

