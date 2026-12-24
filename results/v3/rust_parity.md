# Rust port vs Python reference: parity check

3,017 positions (17 edge cases, M10 validation FENs and positions after random play from them), seed 0. A position counts as a mismatch if anything differs.

| level | positions checked | mismatches |
|:--|--:|--:|
| moves | 3,017 | 0 |
| features | 3,017 | 0 |
| resolve | 3,017 | 0 |
| search | 3,000 | 0 |
| b_d1full | 150 | 0 |
| b_d1cand | 150 | 0 |
| b_d2cand | 50 | 0 |

Largest absolute difference: φ̃ 4.44e-16, ψ 0.00e+00, b_values leaves 1.78e-14.

