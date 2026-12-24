# Rust port vs Python reference: full M10-subsample search output

Each row is one (position, root move). A row matches when v0 and the sorted leaf values agree within the tolerance (values are stored as float32).

## d1full

- rows: Python 543,313, Rust 543,313, in both 543,313
- leaves: Python 18,202,129, Rust 18,202,129
- rows with a different number of leaves: 0
- rows with a value difference > 0.0001: 0
- positions with any mismatch: 0 of 17,500
- largest difference: v0 0.00e+00, leaf 0.00e+00

## d1cand

- rows: Python 543,313, Rust 543,313, in both 543,313
- leaves: Python 4,829,204, Rust 4,829,204
- rows with a different number of leaves: 0
- rows with a value difference > 0.0001: 0
- positions with any mismatch: 0 of 17,500
- largest difference: v0 0.00e+00, leaf 0.00e+00

## d2cand

- rows: Python 543,313, Rust 543,313, in both 543,313
- leaves: Python 4,829,204, Rust 4,829,204
- rows with a different number of leaves: 0
- rows with a value difference > 0.0001: 0
- positions with any mismatch: 0 of 17,500
- largest difference: v0 0.00e+00, leaf 0.00e+00

