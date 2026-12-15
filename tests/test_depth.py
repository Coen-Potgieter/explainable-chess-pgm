import chess
import numpy as np

from ecp.depth import DepthData, DepthFit, _Graph, evaluate, fit_depth
from ecp.lookahead import MOVE_FEATURES, STATE_FEATURES, expand, state_features


def _synthetic(kind, n=3000, moves=5, replies=4, B=2, seed=0):
    rng = np.random.default_rng(seed)
    M, S = 3, 4
    r = rng.normal(size=(B, M))
    v = rng.normal(size=(B, S)) * 1.5
    band = np.sort(rng.integers(0, B, n))
    n_moves = np.full(n, moves)
    n_rep = np.full(n * moves, replies)
    psi = rng.normal(size=(n * moves, M)).astype(np.float32)
    phi0 = rng.normal(size=(n * moves, S)).astype(np.float32)
    phi1 = rng.normal(size=(n * moves * replies, S)).astype(np.float32)
    d = DepthData(psi, phi0, phi1, n_rep, n_moves, np.zeros(n, np.int64), band, np.arange(n).astype(str))
    true = DepthFit(kind, r, v, np.full(B, np.log(0.5)), np.zeros(B), 0.0, 0)
    lp = np.asarray(_Graph(d, B).row_logp(true.r, true.v, true.log_tau, kind)).reshape(n, moves)
    p = np.exp(lp)
    d.chosen = np.array([rng.choice(moves, p=q / q.sum()) for q in p])
    return d, true


def test_depth1_model_is_recovered_and_beats_depth0():
    d, true = _synthetic("d1")
    f0 = fit_depth(d, 2, "d0")
    f1 = fit_depth(d, 2, "d1", init=f0)
    assert evaluate(f1, d, 2)["nll"].mean() < evaluate(f0, d, 2)["nll"].mean() - 0.05
    assert np.corrcoef(f1.v.ravel(), true.v.ravel())[0, 1] > 0.9
    assert np.all(np.abs(f1.tau - 0.5) < 0.25)


def test_mix_prefers_depth0_when_data_has_no_lookahead():
    d, _ = _synthetic("d0", seed=1)
    f = fit_depth(d, 2, "mix", init=fit_depth(d, 2, "d0"))
    assert np.all(f.pi0 > 0.8)


def test_state_features_are_from_the_root_movers_perspective():
    # White to move can take an undefended queen on d5 with the e4 pawn.
    b = chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")
    phi = dict(zip(STATE_FEATURES, state_features(b, chess.WHITE, 0.0)))
    assert phi["swing"] == 9 and phi["material"] == -8
    phi_b = dict(zip(STATE_FEATURES, state_features(b, chess.BLACK, 0.0)))
    assert phi_b["swing"] == -9 and phi_b["material"] == 8
    moves, psi, phi0, phi1, counts = expand(b, None, depth=1)
    assert len(psi[0]) == len(MOVE_FEATURES) and len(phi1) == sum(counts)
    after = dict(zip(STATE_FEATURES, phi0[[m.uci() for m in moves].index("e4d5")]))
    assert after["material"] == 1 and after["swing"] == 0


def test_mate_reply_is_seen_one_move_ahead():
    # Back rank: after a quiet ...a6, White has Re8#. ...h6 makes luft.
    b = chess.Board("6k1/p4ppp/8/8/8/8/8/4R1K1 b - - 0 1")
    moves, psi, phi0, phi1, counts = expand(b, None, depth=1)
    ucis = [m.uci() for m in moves]
    mated = np.asarray(phi1)[:, STATE_FEATURES.index("mated")]
    starts = np.r_[0, np.cumsum(counts)[:-1]]

    def worst(u):
        i = ucis.index(u)
        return mated[starts[i]:starts[i] + counts[i]].min()

    assert worst("a7a6") == -1 and worst("h7h6") == 0


def test_numpy_policy_matches_fitting_graph():
    from ecp.lookahead import move_values
    b = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    moves, psi, phi0, phi1, counts = expand(b, None, depth=1)
    rng = np.random.default_rng(3)
    std = {"psi_mean": rng.normal(size=len(MOVE_FEATURES)), "psi_std": np.full(len(MOVE_FEATURES), 2.0),
           "phi_mean": rng.normal(size=len(STATE_FEATURES)), "phi_std": np.full(len(STATE_FEATURES), 3.0)}
    r, v, tau = rng.normal(size=len(MOVE_FEATURES)), rng.normal(size=len(STATE_FEATURES)), 0.7
    z = lambda a, m, s: ((np.asarray(a, np.float64) - std[m]) / std[s]).astype(np.float32)  # noqa: E731
    d = DepthData(z(psi, "psi_mean", "psi_std"), z(phi0, "phi_mean", "phi_std"), z(phi1, "phi_mean", "phi_std"),
                  np.asarray(counts), np.array([len(moves)]), np.array([0]), np.array([0]), np.array(["x"]))
    lp = np.asarray(_Graph(d, 1).row_logp(r[None].astype(np.float32), v[None].astype(np.float32),
                                          np.array([np.log(tau)], np.float32), "d1"))
    _, q = move_values(b, None, r, v, tau, std, depth=1)
    lq = q - q.max() - np.log(np.exp(q - q.max()).sum())
    assert np.allclose(lp, lq, atol=1e-3)
