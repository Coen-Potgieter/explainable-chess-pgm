# Cost of trimming the opening popularity tables (demo)

`scripts/pop_trim.py`. 7,000 check (validation) positions; the final model and the official v3f with popularity recomputed from tables that keep a (pool, line) only with at least `min games` games (rarer lines out of book). Cost = paired NLL increase against the exact counts (min games 1), 90% intervals resampling games. NLL weighted by `w`.

|   min games |   final NLL |   v3f NLL |   final top-1 |   final: cost vs exact |        lo |        hi |
|------------:|------------:|----------:|--------------:|-----------------------:|----------:|----------:|
|           1 |     1.93236 |   2.02277 |       0.42714 |              nan       | nan       | nan       |
|           2 |     1.93298 |   2.0235  |       0.42715 |                0.00062 |   3e-05   |   0.00115 |
|           5 |     1.93627 |   2.0271  |       0.42561 |                0.00391 |   0.00267 |   0.00528 |
|          10 |     1.93991 |   2.03072 |       0.42472 |                0.00755 |   0.00587 |   0.00939 |
|          20 |     1.94375 |   2.03471 |       0.42269 |                0.0114  |   0.009   |   0.01403 |
|          50 |     1.95061 |   2.04255 |       0.42079 |                0.01826 |   0.01507 |   0.02175 |
|         100 |     1.95507 |   2.04729 |       0.41949 |                0.02272 |   0.01895 |   0.02674 |

