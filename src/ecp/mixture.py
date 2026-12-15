"""Latent-class (mixture) conditional logits: M7, latent styles.

    p_k(a | s)      = softmax_a( w_{k, b, p} · x(s, a) )
    per-decision:     P(a | s)       = Σ_k π_{b,k} p_k(a | s)
    per-group:        P(a_1..a_T)    = Σ_k π_{b,k} Π_t p_k(a_t | s_t)

A group is one player in one game. Two parametrisations:

* styles-only: w_{k,b,p} = W[k, p]                   (rating enters only through π_b)
* hybrid:      w_{k,b,p} = base[b, p] + D[k, p]       (band-specific base + shared style offsets)

Fitted by L-BFGS on the marginal likelihood (JAX gradients), with an L2 penalty.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp
from scipy.optimize import minimize


@dataclass
class MixtureFit:
    kind: str  # "styles" or "hybrid"
    level: str  # "decision" or "group"
    K: int
    logit_pi: np.ndarray  # (B, K)
    D: np.ndarray  # (K, P, F): styles W, or hybrid offsets
    base: np.ndarray | None  # (B, P, F) for hybrid
    objective: float
    n_iter: int

    @property
    def pi(self) -> np.ndarray:
        z = self.logit_pi - self.logit_pi.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def class_weights(self) -> np.ndarray:
        """(K, B, P, F) effective weights of every class."""
        B = self.logit_pi.shape[0]
        W = np.broadcast_to(self.D[:, None], (self.K, B) + self.D.shape[1:]).copy()
        if self.base is not None:
            W += self.base[None]
        return W


def _class_logp(D, base, X, seg, row_band, row_phase, n_pos):
    """(n_rows, K) log-probabilities of every move under every class."""
    K, P, F = D.shape
    U = (X @ D.reshape(K * P, F).T).reshape(-1, K, P)
    U = jnp.take_along_axis(U, row_phase[:, None, None], axis=2)[:, :, 0]  # (n, K)
    if base is not None:
        U = U + jnp.sum(base[row_band, row_phase] * X, axis=1)[:, None]
    mx = jax.ops.segment_max(U, seg, num_segments=n_pos)
    lse = jnp.log(jax.ops.segment_sum(jnp.exp(U - mx[seg]), seg, num_segments=n_pos)) + mx
    return U - lse[seg]


def chosen_class_logp(fit: MixtureFit, X, seg, chosen_row, pos_band, pos_phase) -> np.ndarray:
    """(n_pos, K) log p_k(chosen move) for each position and class."""
    n_pos = len(chosen_row)
    lp = _class_logp(jnp.asarray(fit.D), None if fit.base is None else jnp.asarray(fit.base), jnp.asarray(X),
                     jnp.asarray(seg), jnp.asarray(pos_band[seg]), jnp.asarray(pos_phase[seg]), n_pos)
    return np.asarray(lp[jnp.asarray(chosen_row)], dtype=np.float64)


def fit_mixture(X, seg, chosen_row, pos_band, pos_phase, pos_group, B: int, P: int, K: int,
                kind: str = "hybrid", level: str = "decision", l2: float = 1e-4, seed: int = 0,
                init_W: np.ndarray | None = None, init_scale: float = 0.3, maxiter: int = 400) -> MixtureFit:
    """init_W: (B, P, F) band × phase MLE weights (TPx), used to initialise base / styles.

    pos_group: (n_pos,) contiguous-or-not integer group ids (player-game), used if level="group".
    The objective is the NLL per position plus 0.5 * l2 * ||weights||^2.
    """
    n_pos = len(chosen_row)
    F = X.shape[1]
    rng = np.random.default_rng(seed)
    Xj, segj, chj = jnp.asarray(X), jnp.asarray(seg), jnp.asarray(chosen_row)
    rb, rp = jnp.asarray(pos_band[seg]), jnp.asarray(pos_phase[seg])
    pb = jnp.asarray(pos_band)
    _, g = np.unique(pos_group, return_inverse=True)
    n_g = int(g.max()) + 1
    gj = jnp.asarray(g)
    g_band = np.zeros(n_g, dtype=np.int64)
    g_band[g] = pos_band
    gbj = jnp.asarray(g_band)

    W_init = np.zeros((B, P, F)) if init_W is None else np.asarray(init_W, dtype=np.float64)
    if kind == "hybrid":
        shapes = [(B, K), (K, P, F), (B, P, F)]
        D0 = rng.normal(scale=init_scale, size=(K, P, F))
        x0 = [np.zeros((B, K)), D0, W_init]
    elif kind == "styles":
        shapes = [(B, K), (K, P, F)]
        x0 = [np.zeros((B, K)), W_init.mean(0)[None] + rng.normal(scale=init_scale, size=(K, P, F))]
    else:
        raise ValueError(kind)
    sizes = [int(np.prod(s)) for s in shapes]

    def unpack(theta):
        parts, i = [], 0
        for s, n in zip(shapes, sizes):
            parts.append(theta[i:i + n].reshape(s))
            i += n
        return parts

    def objective(theta):
        parts = unpack(theta)
        logit_pi, D = parts[0], parts[1]
        base = parts[2] if kind == "hybrid" else None
        log_pi = jax.nn.log_softmax(logit_pi, axis=1)
        lp = _class_logp(D, base, Xj, segj, rb, rp, n_pos)[chj]  # (n_pos, K)
        if level == "decision":
            ll = jnp.sum(logsumexp(log_pi[pb] + lp, axis=1))
        else:
            lg = jax.ops.segment_sum(lp, gj, num_segments=n_g)  # (n_g, K)
            ll = jnp.sum(logsumexp(log_pi[gbj] + lg, axis=1))
        pen = jnp.sum(D**2) + (0.0 if base is None else jnp.sum(base**2))
        return -ll / n_pos + 0.5 * l2 * pen

    vg = jax.jit(jax.value_and_grad(objective))

    def f(theta):
        v, gr = vg(jnp.asarray(theta, dtype=jnp.float32))
        return float(v), np.asarray(gr, dtype=np.float64)

    theta0 = np.concatenate([np.ravel(x) for x in x0])
    res = minimize(f, theta0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    parts = [np.asarray(p, dtype=np.float32) for p in unpack(res.x)]
    return MixtureFit(kind, level, K, parts[0], parts[1], parts[2] if kind == "hybrid" else None,
                      float(res.fun), int(res.nit))


def decision_nll(fit: MixtureFit, lp: np.ndarray, pos_band: np.ndarray) -> np.ndarray:
    """Per-position NLL under the per-decision mixture (prior class probabilities)."""
    log_pi = np.log(fit.pi)[pos_band]
    a = log_pi + lp
    m = a.max(1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(a - m).sum(1)))


def loo_group_nll(fit: MixtureFit, lp: np.ndarray, pos_band: np.ndarray, pos_group: np.ndarray) -> np.ndarray:
    """Per-position NLL of each move given the *other* moves of the same group.

    r_k ∝ π_k Π_{t' ≠ t} p_k(a_t'),   P(a_t | rest) = Σ_k r_k p_k(a_t).
    A group of size 1 falls back to the prior π.
    """
    _, g = np.unique(pos_group, return_inverse=True)
    tot = np.zeros((g.max() + 1, lp.shape[1]))
    np.add.at(tot, g, lp)
    rest = tot[g] - lp  # (n_pos, K): Σ over the other moves of the group
    log_r = np.log(fit.pi)[pos_band] + rest
    log_r -= log_r.max(1, keepdims=True)
    log_r -= np.log(np.exp(log_r).sum(1, keepdims=True))
    a = log_r + lp
    m = a.max(1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(a - m).sum(1)))


def _responsibilities(log_pi: np.ndarray, lp: np.ndarray) -> np.ndarray:
    a = log_pi + lp
    r = np.exp(a - a.max(1, keepdims=True))
    return r / r.sum(1, keepdims=True)


def mixed_membership_nll(fit: MixtureFit, lp: np.ndarray, pos_band: np.ndarray, pos_group: np.ndarray,
                         alpha: float) -> np.ndarray:
    """Per-position NLL of each move given the *other* moves of its group, under a
    mixed-membership layer on a per-decision mixture:

        θ_g ~ Dirichlet(α π_b),   z_t | θ_g ~ Categorical(θ_g),   a_t | z_t ~ p_z.

    With the class components fixed, the predictive class weights for move t use the other
    moves' one-move responsibilities r_t' as soft counts (a mean-field / one-step
    approximation to the Dirichlet posterior):

        P(z_t = k | rest) ≈ (α π_k + Σ_{t' ≠ t} r_t'k) / (α + n_g − 1).

    α → ∞ gives the plain per-decision mixture (no persistence); α → 0 lets the player's own
    other moves set the mix entirely.
    """
    pi = fit.pi[pos_band]
    r = _responsibilities(np.log(fit.pi)[pos_band], lp)
    _, g = np.unique(pos_group, return_inverse=True)
    tot = np.zeros((g.max() + 1, lp.shape[1]))
    np.add.at(tot, g, r)
    n = np.bincount(g)[g][:, None]
    w = (alpha * pi + tot[g] - r) / (alpha + n - 1)
    a = np.log(np.clip(w, 1e-300, None)) + lp
    m = a.max(1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(a - m).sum(1)))


def fit_alpha(fit: MixtureFit, lp: np.ndarray, pos_band: np.ndarray, pos_group: np.ndarray,
              grid: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Choose α by mean leave-one-out NLL on the data given (use train). Returns (α, curve)."""
    grid = np.logspace(-1, 4, 26) if grid is None else grid
    curve = np.array([mixed_membership_nll(fit, lp, pos_band, pos_group, a).mean() for a in grid])
    return float(grid[curve.argmin()]), np.stack([grid, curve], 1)
