"""Hierarchical Bayesian conditional logit: a Gaussian random walk over rating bands.

For phase p and feature f:

    w[0, p, f]  ~ Normal(0, s0)
    w[b, p, f]  ~ Normal(w[b-1, p, f], tau[f])      b = 1..B-1
    tau[f]      ~ HalfNormal(tau_scale)

and the likelihood is the conditional logit over legal moves, with weights w[band, phase].
The random walk is written non-centred (w = w0 + cumsum(tau * eps)), which is much
easier for both SVI and NUTS.

This is a linear-Gaussian state-space prior over skill. tau[f] measures how fast a
feature's weight changes with rating: a small tau means flat across bands.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO, autoguide, init_to_value

from ecp.clogit import segment_log_softmax


def assemble_W(w0: jnp.ndarray, tau: jnp.ndarray, eps: jnp.ndarray) -> jnp.ndarray:
    """w0: (P, F), tau: (F,), eps: (B-1, P, F) -> W: (B, P, F)."""
    steps = jnp.cumsum(tau * eps, axis=0)
    return jnp.concatenate([w0[None], w0[None] + steps], axis=0)


def model(X, seg, chosen_row, row_band, row_phase, n_pos, B, P, s0=3.0, tau_scale=0.5):
    F = X.shape[1]
    w0 = numpyro.sample("w0", dist.Normal(0.0, s0).expand([P, F]).to_event(2))
    tau = numpyro.sample("tau", dist.HalfNormal(tau_scale).expand([F]).to_event(1))
    eps = numpyro.sample("eps", dist.Normal(0.0, 1.0).expand([B - 1, P, F]).to_event(3))
    W = assemble_W(w0, tau, eps)
    numpyro.deterministic("W", W)
    u = jnp.sum(W[row_band, row_phase] * X, axis=1)
    lp = segment_log_softmax(u, seg, n_pos)
    numpyro.factor("loglik", jnp.sum(lp[chosen_row]))


def model_v2(X, seg, chosen_row, row_band, row_phase, n_pos, B, P, s_mu=2.0, phase_scale=0.5, tau_scale=0.5):
    """v2: the first band's phase weights are partially pooled towards a shared
    per-feature mean, so sparse phase cells (e.g. endgames) borrow strength from the others:

        mu[f] ~ Normal(0, s_mu),  sigma_ph[f] ~ HalfNormal(phase_scale)
        w0[p, f] = mu[f] + sigma_ph[f] * z[p, f],   z ~ Normal(0, 1)
        then the same random walk over bands as v1.
    """
    F = X.shape[1]
    mu = numpyro.sample("mu", dist.Normal(0.0, s_mu).expand([F]).to_event(1))
    sigma_ph = numpyro.sample("sigma_ph", dist.HalfNormal(phase_scale).expand([F]).to_event(1))
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([P, F]).to_event(2))
    w0 = numpyro.deterministic("w0", mu + sigma_ph * z)
    tau = numpyro.sample("tau", dist.HalfNormal(tau_scale).expand([F]).to_event(1))
    eps = numpyro.sample("eps", dist.Normal(0.0, 1.0).expand([B - 1, P, F]).to_event(3))
    W = assemble_W(w0, tau, eps)
    numpyro.deterministic("W", W)
    u = jnp.sum(W[row_band, row_phase] * X, axis=1)
    lp = segment_log_softmax(u, seg, n_pos)
    numpyro.factor("loglik", jnp.sum(lp[chosen_row]))


@dataclass
class HierFit:
    W_mean: np.ndarray  # (B, P, F)
    W_draws: np.ndarray  # (S, B, P, F)
    tau_draws: np.ndarray  # (S, F)
    elbo: list[float]
    features: list[str]


def init_from_mle(W_mle: np.ndarray) -> dict:
    """Initial values for (w0, tau, eps) that reproduce a per-band MLE solution W_mle (B, P, F)."""
    diffs = np.diff(W_mle, axis=0)  # (B-1, P, F)
    # Pick tau per feature as the RMS step, so eps starts at a sensible scale.
    rms = np.sqrt((diffs**2).mean(axis=(0, 1)))
    tau = np.maximum(rms, 1e-2).astype(np.float32)
    eps = (diffs / tau).astype(np.float32)
    return {"w0": jnp.asarray(W_mle[0]), "tau": jnp.asarray(tau), "eps": jnp.asarray(eps)}


def init_from_mle_v2(W_mle: np.ndarray) -> dict:
    """Initial values for model_v2 that reproduce a per-band × phase MLE solution."""
    v1 = init_from_mle(W_mle)
    w0 = np.asarray(W_mle[0])  # (P, F)
    mu = w0.mean(axis=0)
    sigma = np.maximum(w0.std(axis=0), 0.05).astype(np.float32)
    z = ((w0 - mu) / sigma).astype(np.float32)
    return {"mu": jnp.asarray(mu), "sigma_ph": jnp.asarray(sigma), "z": jnp.asarray(z),
            "tau": v1["tau"], "eps": v1["eps"]}


def fit_svi(
    X: np.ndarray,
    seg: np.ndarray,
    chosen_row: np.ndarray,
    pos_band: np.ndarray,
    pos_phase: np.ndarray,
    B: int,
    P: int,
    features: list[str],
    steps: int = 1500,
    lr: float = 0.01,
    init: dict | None = None,
    n_draws: int = 400,
    seed: int = 0,
    log_every: int = 100,
    model_fn=model,
) -> HierFit:
    """Mean-field SVI (AutoNormal guide), full batch. The scale of the likelihood is the
    full data, so the posterior reflects the true amount of evidence."""
    n_pos = len(chosen_row)
    args = (
        jnp.asarray(X),
        jnp.asarray(seg),
        jnp.asarray(chosen_row),
        jnp.asarray(pos_band[seg]),
        jnp.asarray(pos_phase[seg]),
        n_pos,
        B,
        P,
    )
    init_fn = init_to_value(values=init) if init is not None else numpyro.infer.init_to_median
    guide = autoguide.AutoNormal(model_fn, init_loc_fn=init_fn, init_scale=0.01)
    svi = SVI(model_fn, guide, numpyro.optim.Adam(lr), Trace_ELBO())
    state = svi.init(jax.random.PRNGKey(seed), *args)
    update = jax.jit(svi.update, static_argnums=(6, 7, 8))
    losses = []
    for i in range(steps):
        state, loss = update(state, *args)
        losses.append(float(loss))
        if log_every and (i % log_every == 0 or i == steps - 1):
            print(f"    svi step {i}: -elbo/n_pos = {float(loss) / n_pos:.4f}", flush=True)
    params = svi.get_params(state)
    pred = numpyro.infer.Predictive(guide, params=params, num_samples=n_draws)
    draws = pred(jax.random.PRNGKey(seed + 1), *args)
    if "w0" in draws:  # v1: w0 is a latent site
        w0 = draws["w0"]
    else:  # v2: w0 is a deterministic function of (mu, sigma_ph, z)
        w0 = draws["mu"][:, None, :] + draws["sigma_ph"][:, None, :] * draws["z"]
    W_draws = np.asarray(jax.vmap(assemble_W)(w0, draws["tau"], draws["eps"]))
    return HierFit(
        W_mean=W_draws.mean(axis=0),
        W_draws=W_draws,
        tau_draws=np.asarray(draws["tau"]),
        elbo=losses,
        features=list(features),
    )
