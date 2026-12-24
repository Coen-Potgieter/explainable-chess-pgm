"""M9: fitting choice models with and without one reply of lookahead (see lookahead.py).

Per rating band b, with move habits r_b, evaluator v_b, opponent temperature τ_b and
depth mix π_b:

    d0:   Q(a) = r_b·ψ(a) + v_b·φ(s_a)
    d1:   Q(a) = r_b·ψ(a) + softmin_τ_b { v_b·φ(s_{a a'}) : replies a' }   (v_b·φ(s_a) if the game ended)
    mix:  P(a) = π_b P_d0(a) + (1 - π_b) P_d1(a)        (the same r_b and v_b at both depths)
    mixscale (control): π_b P_d0(a) + (1 - π_b) softmax(κ_b Q_0)(a), the same parameter count
          as mix, but the second component has no lookahead (κ_b is stored in log_tau)

Positions must be sorted by band so that each band's leaves are one contiguous slice (the
evaluator is applied band by band, which avoids materialising a per-leaf weight array).
Fitted by L-BFGS on mean NLL + 0.5·l2·(|r|² + |v|²).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from ecp.clogit import segment_log_softmax


@dataclass
class DepthData:
    psi: np.ndarray  # (R, M) move habits, standardised
    phi0: np.ndarray  # (R, S) state after the move, standardised
    phi1: np.ndarray  # (L, S) state after each reply, standardised with phi0's statistics
    n_replies: np.ndarray  # (R,)
    n_moves: np.ndarray  # (N,)
    chosen: np.ndarray  # (N,) index of the chosen move within its position
    band: np.ndarray  # (N,) sorted ascending
    pos_id: np.ndarray  # (N,)

    @property
    def seg(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.n_moves)), self.n_moves)

    @property
    def chosen_row(self) -> np.ndarray:
        return np.r_[0, np.cumsum(self.n_moves)[:-1]] + self.chosen


@dataclass
class Standardiser:
    psi_mean: np.ndarray
    psi_std: np.ndarray
    phi_mean: np.ndarray
    phi_std: np.ndarray


def load_npz(path, st: Standardiser | None = None) -> tuple[DepthData, Standardiser]:
    """Load data/processed/m9/{split}.npz, reorder positions by band, and standardise
    (fitting the standardiser if `st` is None)."""
    z = np.load(path)
    n_moves, n_rep = z["n_moves"], z["n_replies"]
    order = np.argsort(z["band"], kind="stable")
    row_start = np.r_[0, np.cumsum(n_moves)[:-1]]
    rows = np.concatenate([np.arange(row_start[p], row_start[p] + n_moves[p]) for p in order])
    leaf_start = np.r_[0, np.cumsum(n_rep)[:-1]]
    leaves = np.concatenate([np.arange(leaf_start[r], leaf_start[r] + n_rep[r]) for r in rows])
    psi, phi0 = z["psi"][rows], z["phi0"][rows]
    phi1 = z["phi1"][leaves].astype(np.float32)
    if st is None:
        ps = psi.std(0)
        fs = phi0.std(0)
        st = Standardiser(psi.mean(0), np.where(ps > 0, ps, 1.0), phi0.mean(0), np.where(fs > 0, fs, 1.0))
    psi = (psi - st.psi_mean) / st.psi_std
    phi0 = (phi0 - st.phi_mean) / st.phi_std
    phi1 -= st.phi_mean
    phi1 /= st.phi_std
    d = DepthData(psi.astype(np.float32), phi0.astype(np.float32), phi1, n_rep[rows], n_moves[order],
                  z["chosen"][order], z["band"][order], z["pos_id"][order])
    return d, st


@dataclass
class DepthFit:
    kind: str
    r: np.ndarray  # (B, M)
    v: np.ndarray  # (B, S)
    log_tau: np.ndarray  # (B,)
    logit_pi: np.ndarray  # (B,) depth-0 share in "mix"
    objective: float
    n_iter: int

    @property
    def tau(self) -> np.ndarray:
        return np.exp(self.log_tau)

    @property
    def pi0(self) -> np.ndarray:
        return 1 / (1 + np.exp(-self.logit_pi))


class _Graph:
    """Precomputed index arrays and the jitted per-position log-likelihood."""

    def __init__(self, d: DepthData, B: int):
        N, R = len(d.n_moves), len(d.psi)
        self.N, self.R, self.B = N, R, B
        seg = d.seg
        row_band = d.band[seg]
        leaf_row = np.repeat(np.arange(R), d.n_replies)
        leaf_band = row_band[leaf_row]
        assert np.all(np.diff(leaf_band) >= 0) and np.all(np.diff(row_band) >= 0), "sort positions by band"
        self.row_slices = [(int(a), int(b)) for a, b in zip(np.searchsorted(row_band, np.arange(B)),
                                                          np.searchsorted(row_band, np.arange(B), side="right"))]
        self.leaf_slices = [(int(a), int(b)) for a, b in zip(np.searchsorted(leaf_band, np.arange(B)),
                                                           np.searchsorted(leaf_band, np.arange(B), side="right"))]
        self.psi, self.phi0, self.phi1 = jnp.asarray(d.psi), jnp.asarray(d.phi0), jnp.asarray(d.phi1)
        self.seg, self.leaf_row = jnp.asarray(seg), jnp.asarray(leaf_row)
        self.chosen_row = jnp.asarray(d.chosen_row)
        self.row_band, self.pos_band = jnp.asarray(row_band), jnp.asarray(d.band)
        n_rep = np.asarray(d.n_replies)
        self.terminal = jnp.asarray(n_rep == 0)
        self.log_n = jnp.asarray(np.log(np.maximum(n_rep, 1)).astype(np.float32))
        self.leaf_mask = jnp.ones(d.phi1.shape[1], jnp.float32)  # zero entries: features ignored at leaves

    def _per_band(self, M, W, slices):
        return jnp.concatenate([M[a:b] @ W[k] for k, (a, b) in enumerate(slices)])

    def row_logp(self, r, v, log_tau, kind):
        """(R,) log P(move) for kind in d0, d1, or (R, 2) for both."""
        base = self._per_band(self.psi, r, self.row_slices)
        v0 = self._per_band(self.phi0, v, self.row_slices)
        lp0 = segment_log_softmax(base + v0, self.seg, self.N)
        if kind == "d0":
            return lp0
        if kind == "mixscale":  # control: d0 mixed with a rescaled copy of itself (log_tau = log scale)
            k = jnp.exp(log_tau)[self.row_band]
            return jnp.stack([lp0, segment_log_softmax(k * (base + v0), self.seg, self.N)], 1)
        tau = jnp.exp(log_tau)[self.row_band]
        x = self._per_band(self.phi1, v * self.leaf_mask, self.leaf_slices)
        y = -x / tau[self.leaf_row]
        mx = jax.ops.segment_max(y, self.leaf_row, num_segments=self.R)
        mx = jax.lax.stop_gradient(jnp.where(self.terminal, 0.0, mx))
        s = jax.ops.segment_sum(jnp.exp(y - mx[self.leaf_row]), self.leaf_row, num_segments=self.R)
        lse = jnp.log(jnp.where(self.terminal, 1.0, s)) + mx
        soft = -tau * (lse - self.log_n)
        v1 = jnp.where(self.terminal, v0, soft)
        lp1 = segment_log_softmax(base + v1, self.seg, self.N)
        return lp1 if kind == "d1" else jnp.stack([lp0, lp1], 1)  # kind == "mix"

    def pos_logp(self, r, v, log_tau, logit_pi, kind):
        lp = self.row_logp(r, v, log_tau, kind)[self.chosen_row]
        if kind not in ("mix", "mixscale"):
            return lp
        lpi0 = jax.nn.log_sigmoid(logit_pi)[self.pos_band]
        lpi1 = jax.nn.log_sigmoid(-logit_pi)[self.pos_band]
        return jnp.logaddexp(lpi0 + lp[:, 0], lpi1 + lp[:, 1])


def fit_depth(d: DepthData, B: int, kind: str, l2: float = 1e-4, init: DepthFit | None = None,
              maxiter: int = 300, graph: _Graph | None = None, fixed_v: np.ndarray | None = None) -> DepthFit:
    """fixed_v: freeze the evaluator at these weights (two-stage fit, design.md §3.7); only r, τ
    and π are fitted."""
    g = graph or _Graph(d, B)
    fv = None if fixed_v is None else jnp.asarray(fixed_v, jnp.float32)
    M, S = d.psi.shape[1], d.phi0.shape[1]
    shapes = [(B, M), (B, S), (B,), (B,)]
    sizes = [int(np.prod(s)) for s in shapes]
    x0 = [np.zeros(s) for s in shapes] if init is None else [init.r, init.v, init.log_tau, init.logit_pi]

    def unpack(theta):
        out, i = [], 0
        for s, n in zip(shapes, sizes):
            out.append(theta[i:i + n].reshape(s))
            i += n
        return out

    def objective(theta):
        r, v, lt, lp = unpack(theta)
        if fv is not None:
            v = fv
        nll = -jnp.mean(g.pos_logp(r, v, lt, lp, kind))
        return nll + 0.5 * l2 * (jnp.sum(r**2) + jnp.sum(v**2))

    vg = jax.jit(jax.value_and_grad(objective))

    def f(theta):
        val, gr = vg(jnp.asarray(theta, dtype=jnp.float32))
        return float(val), np.asarray(gr, dtype=np.float64)

    theta0 = np.concatenate([np.ravel(x) for x in x0])
    bounds = [(None, None)] * (sizes[0] + sizes[1]) + [(-4.0, 4.0)] * sizes[2] + [(-8.0, 8.0)] * sizes[3]
    res = minimize(f, theta0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})
    r, v, lt, lp = [np.asarray(p, dtype=np.float32) for p in unpack(res.x)]
    if fixed_v is not None:
        v = np.asarray(fixed_v, dtype=np.float32)
    return DepthFit(kind, r, v, lt, lp, float(res.fun), int(res.nit))


def row_probs(fit: DepthFit, d: DepthData, B: int, graph: _Graph | None = None) -> np.ndarray:
    """(R,) probability of every legal move."""
    g = graph or _Graph(d, B)
    args = (jnp.asarray(fit.r), jnp.asarray(fit.v), jnp.asarray(fit.log_tau))
    if fit.kind in ("mix", "mixscale"):
        lp = np.asarray(g.row_logp(*args, fit.kind))
        pi0 = fit.pi0[d.band[d.seg]]
        return pi0 * np.exp(lp[:, 0]) + (1 - pi0) * np.exp(lp[:, 1])
    return np.exp(np.asarray(g.row_logp(*args, fit.kind)))


def evaluate(fit: DepthFit, d: DepthData, B: int, graph: _Graph | None = None) -> dict[str, np.ndarray]:
    """Per-position NLL and whether the model's top move is the played one."""
    g = graph or _Graph(d, B)
    args = (jnp.asarray(fit.r), jnp.asarray(fit.v), jnp.asarray(fit.log_tau))
    nll = -np.asarray(g.pos_logp(*args, jnp.asarray(fit.logit_pi), fit.kind))
    p = row_probs(fit, d, B, g)
    best = np.full(len(d.n_moves), -1.0)
    np.maximum.at(best, d.seg, p)
    top1 = p[d.chosen_row] >= best
    return {"nll": nll, "top1": top1}
