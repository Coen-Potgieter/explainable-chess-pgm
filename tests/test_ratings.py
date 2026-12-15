import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from play_m10 import fit_ratings  # noqa: E402


def test_bradley_terry_recovers_ratings_through_a_chain():
    # "weak" never plays the anchor directly; it is placed through "mid".
    rng = np.random.default_rng(0)
    true = {"sf1500": 1500.0, "mid": 1300.0, "weak": 1000.0}
    rows = []
    for a, b, n in [("mid", "sf1500", 400), ("weak", "mid", 400)]:
        p = 1 / (1 + 10 ** ((true[b] - true[a]) / 400))
        for s in rng.random(n) < p:
            rows.append({"white": a, "black": b, "score_white": float(s)})
    est = fit_ratings(pd.DataFrame(rows), {"sf1500": 1500.0})
    assert abs(est["mid"] - 1300) < 60 and abs(est["weak"] - 1000) < 90
