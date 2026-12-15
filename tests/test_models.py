import numpy as np
import pytest

from ecp.clogit import fit_clogit
from ecp.metrics import log_softmax_np, per_position_metrics


def synthetic(n_pos=3000, F=3, groups=2, seed=0):
    rng = np.random.default_rng(seed)
    W_true = rng.normal(size=(groups, F)) * 1.5
    sizes = rng.integers(2, 30, size=n_pos)
    seg = np.repeat(np.arange(n_pos), sizes).astype(np.int32)
    X = rng.normal(size=(len(seg), F)).astype(np.float32)
    pos_group = rng.integers(0, groups, size=n_pos)
    u = (W_true[pos_group[seg]] * X).sum(1)
    lp = log_softmax_np(u, seg, n_pos)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    chosen = np.array([s + rng.choice(n, p=np.exp(lp[s:s + n])) for s, n in zip(starts, sizes)])
    return X, seg, chosen, pos_group, W_true


def test_clogit_recovers_weights():
    X, seg, chosen, pg, W_true = synthetic()
    m = fit_clogit(X, seg, chosen, pg, 2, ["a", "b", "c"], l2=0.0)
    assert np.allclose(m.W, W_true, atol=0.15)


def test_topk_exact_under_ties():
    # One position with 4 moves, all tied: top1 = 1/4, top3 = 3/4.
    u = np.zeros(4)
    seg = np.zeros(4, dtype=np.int32)
    r = per_position_metrics(u, seg, np.array([2]), k=3)
    assert r["top1"][0] == pytest.approx(0.25)
    assert r["top3"][0] == pytest.approx(0.75)
    assert r["nll"][0] == pytest.approx(np.log(4))


def test_topk_strict():
    u = np.array([3.0, 1.0, 2.0, 0.0])
    seg = np.zeros(4, dtype=np.int32)
    r = per_position_metrics(u, seg, np.array([2]), k=3)  # chosen ranks 2nd
    assert r["top1"][0] == 0 and r["top3"][0] == 1


def test_hier_svi_recovers_random_walk():
    from ecp.hier import fit_svi

    rng = np.random.default_rng(1)
    B, F, n_pos = 4, 2, 4000
    W_true = np.cumsum(rng.normal(scale=0.5, size=(B, 1, F)), axis=0) + np.array([1.0, -1.0])
    sizes = rng.integers(2, 20, size=n_pos)
    seg = np.repeat(np.arange(n_pos), sizes).astype(np.int32)
    X = rng.normal(size=(len(seg), F)).astype(np.float32)
    band = rng.integers(0, B, size=n_pos)
    phase = np.zeros(n_pos, dtype=int)
    u = (W_true[band[seg], 0] * X).sum(1)
    lp = log_softmax_np(u, seg, n_pos)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    chosen = np.array([s + rng.choice(n, p=np.exp(lp[s:s + n])) for s, n in zip(starts, sizes)])
    fit = fit_svi(X, seg, chosen, band, phase, B, 1, ["a", "b"], steps=1500, lr=0.03, log_every=0)
    assert np.allclose(fit.W_mean, W_true, atol=0.25)
    # Posterior intervals should be non-degenerate.
    assert (fit.W_draws.std(axis=0) > 0.01).all()


def test_hier_v2_runs_and_pools_phases():
    from ecp.hier import fit_svi, model_v2

    rng = np.random.default_rng(2)
    B, P, F, n_pos = 3, 2, 2, 3000
    W_true = np.broadcast_to(np.array([1.0, -0.5]), (B, P, F)).copy()
    sizes = rng.integers(2, 15, size=n_pos)
    seg = np.repeat(np.arange(n_pos), sizes).astype(np.int32)
    X = rng.normal(size=(len(seg), F)).astype(np.float32)
    band = rng.integers(0, B, size=n_pos)
    phase = (rng.random(n_pos) < 0.05).astype(int)  # phase 1 is rare
    u = (W_true[band[seg], phase[seg]] * X).sum(1)
    lp = log_softmax_np(u, seg, n_pos)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    chosen = np.array([s + rng.choice(n, p=np.exp(lp[s:s + n])) for s, n in zip(starts, sizes)])
    fit = fit_svi(X, seg, chosen, band, phase, B, P, ["a", "b"], steps=1500, lr=0.03, log_every=0,
                  model_fn=model_v2)
    assert np.allclose(fit.W_mean, W_true, atol=0.3)
