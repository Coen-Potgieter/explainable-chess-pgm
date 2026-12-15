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


def test_group_mixture_recovers_styles_and_persistence():
    """Two styles held fixed per group: the group-level fit should recover them, and
    conditioning on a group's other moves should beat the prior."""
    from ecp.mixture import chosen_class_logp, decision_nll, fit_mixture, loo_group_nll

    rng = np.random.default_rng(3)
    F, n_groups, T = 2, 1500, 5
    W_k = np.array([[2.0, 0.0], [0.0, 2.0]])
    n_pos = n_groups * T
    group = np.repeat(np.arange(n_groups), T)
    z = rng.integers(0, 2, size=n_groups)[group]
    sizes = rng.integers(3, 15, size=n_pos)
    seg = np.repeat(np.arange(n_pos), sizes).astype(np.int32)
    X = rng.normal(size=(len(seg), F)).astype(np.float32)
    u = (W_k[z[seg]] * X).sum(1)
    lp = log_softmax_np(u, seg, n_pos)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    chosen = np.array([s + rng.choice(n, p=np.exp(lp[s:s + n])) for s, n in zip(starts, sizes)])
    band = np.zeros(n_pos, dtype=int)
    phase = np.zeros(n_pos, dtype=int)
    fit = fit_mixture(X, seg, chosen, band, phase, group, B=1, P=1, K=2, kind="styles", level="group",
                      l2=0.0, seed=0, init_scale=1.0)
    W_hat = fit.D[:, 0]
    W_hat = W_hat[np.argsort(-W_hat[:, 0])]  # undo label switching
    assert np.allclose(W_hat, W_k, atol=0.35)
    lpc = chosen_class_logp(fit, X, seg, chosen, band, phase)
    assert loo_group_nll(fit, lpc, band, group).mean() < decision_nll(fit, lpc, band).mean() - 0.05


def test_mixed_membership_limits():
    """α → ∞ recovers the per-decision mixture; persistent styles favour small α."""
    from ecp.mixture import MixtureFit, decision_nll, fit_alpha, mixed_membership_nll

    rng = np.random.default_rng(0)
    K, n_groups, T = 2, 400, 5
    group = np.repeat(np.arange(n_groups), T)
    z = rng.integers(0, K, n_groups)[group]
    lp = np.where(np.arange(K)[None] == z[:, None], -1.0, -3.0) + rng.normal(scale=0.3, size=(len(z), K))
    band = np.zeros(len(z), dtype=int)
    fit = MixtureFit("styles", "decision", K, np.zeros((1, K)), np.zeros((K, 1, 1)), None, 0.0, 0)
    assert np.allclose(mixed_membership_nll(fit, lp, band, group, 1e9), decision_nll(fit, lp, band), atol=1e-6)
    alpha, _ = fit_alpha(fit, lp, band, group)
    assert alpha < 10
    assert mixed_membership_nll(fit, lp, band, group, alpha).mean() < decision_nll(fit, lp, band).mean()
