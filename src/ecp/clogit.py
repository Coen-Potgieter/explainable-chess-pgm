"""Conditional logit over legal moves, with optional per-group weights.

    U(a) = w_{g(s)} · x(s, a),   P(a | s) = softmax over the legal moves of s

`g(s)` indexes a weight vector per position (for example rating band, or band × phase).
Fitted by maximum likelihood with an L2 penalty, using L-BFGS on JAX gradients.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", False)


def segment_log_softmax(logits: jnp.ndarray, seg: jnp.ndarray, n_seg: int) -> jnp.ndarray:
    """Log-softmax of `logits` within each segment."""
    mx = jax.ops.segment_max(logits, seg, num_segments=n_seg)
    z = jnp.exp(logits - mx[seg])
    lse = jnp.log(jax.ops.segment_sum(z, seg, num_segments=n_seg)) + mx
    return logits - lse[seg]


def utilities(W: jnp.ndarray, X: jnp.ndarray, row_group: jnp.ndarray) -> jnp.ndarray:
    """W: (G, F), X: (n, F), row_group: (n,) group of each move row."""
    return jnp.sum(W[row_group] * X, axis=1)


@dataclass
class CLogit:
    W: np.ndarray  # (G, F)
    features: list[str]
    l2: float

    def utilities(self, X: np.ndarray, row_group: np.ndarray) -> np.ndarray:
        return np.asarray(utilities(jnp.asarray(self.W), jnp.asarray(X), jnp.asarray(row_group)))


def fit_clogit(
    X: np.ndarray,
    seg: np.ndarray,
    chosen_row: np.ndarray,
    pos_group: np.ndarray,
    n_groups: int,
    features: list[str],
    l2: float = 1e-3,
    maxiter: int = 500,
    W0: np.ndarray | None = None,
) -> CLogit:
    """Maximum-likelihood fit. `pos_group[p]` is the weight group of position p.

    The objective is the mean NLL per position plus 0.5 * l2 * ||W||^2.
    """
    n_pos = len(chosen_row)
    F = X.shape[1]
    Xj = jnp.asarray(X)
    segj = jnp.asarray(seg)
    chosenj = jnp.asarray(chosen_row)
    row_group = jnp.asarray(pos_group[seg])

    @jax.jit
    def objective(w_flat):
        W = w_flat.reshape(n_groups, F)
        lp = segment_log_softmax(utilities(W, Xj, row_group), segj, n_pos)
        return -jnp.mean(lp[chosenj]) + 0.5 * l2 * jnp.sum(W**2)

    vg = jax.jit(jax.value_and_grad(objective))

    def f(w):
        v, g = vg(jnp.asarray(w, dtype=jnp.float32))
        return float(v), np.asarray(g, dtype=np.float64)

    w0 = np.zeros(n_groups * F) if W0 is None else W0.ravel()
    res = minimize(f, w0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return CLogit(res.x.reshape(n_groups, F).astype(np.float32), list(features), l2)
