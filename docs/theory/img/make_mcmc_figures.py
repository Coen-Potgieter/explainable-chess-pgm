"""Figures for docs/theory/ECP-MCMC.md and the funnel figure in ECP-ApproximateInference.md.

Run from the repo root: .venv/bin/python docs/theory/img/make_mcmc_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

OUT = Path(__file__).parent
C = ["#2a6f97", "#c44536", "#5a8f29", "#8c5bb0", "#d08c00"]
plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
})


def save(fig, name, note="MCMC"):
    fig.tight_layout()
    fig.savefig(OUT / f"ECP-{note}-{name}.png", facecolor="white")
    plt.close(fig)


def metropolis(log_f, start, step, n, rng):
    """Random-walk Metropolis on an unnormalised log density."""
    x, lx = start, log_f(start)
    out, accepted = np.empty(n), 0
    for i in range(n):
        prop = x + step * rng.standard_normal()
        lp = log_f(prop)
        if np.log(rng.uniform()) < lp - lx:
            x, lx = prop, lp
            accepted += 1
        out[i] = x
    return out, accepted / n


def rhat(chains):
    """Basic Gelman-Rubin R-hat for an (m, n) array of chains."""
    n = chains.shape[1]
    w = chains.var(axis=1, ddof=1).mean()
    b = n * chains.mean(axis=1).var(ddof=1)
    return np.sqrt(((n - 1) / n * w + b / n) / w)


def coin_posterior():
    # 3 blunders in 10 games, uniform prior: unnormalised posterior theta^3 (1 - theta)^7
    def log_f(t):
        return 3 * np.log(t) + 7 * np.log1p(-t) if 0 < t < 1 else -np.inf

    rng = np.random.default_rng(0)
    n, warm = 5000, 500
    small, acc_small = metropolis(log_f, 0.9, 0.01, n, rng)
    good, acc_good = metropolis(log_f, 0.9, 0.2, n, rng)
    print(f"coin: acceptance step 0.01 = {acc_small:.2f}, step 0.2 = {acc_good:.2f}")
    print(f"coin: mean after warm-up, step 0.2 = {good[warm:].mean():.3f} (exact 1/3)")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3))
    for a, ch, title in [(ax[0], small, "step 0.01: sticky, slow to leave the start"),
                         (ax[1], good, "step 0.2: a 'hairy caterpillar'")]:
        a.plot(ch[:1500], color=C[0], lw=0.7)
        a.set_title(title)
        a.set_xlabel("iteration")
        a.set_ylabel(r"$\theta$")
        a.set_ylim(0, 1)
    ax[2].hist(good[warm:], bins=40, density=True, color=C[0], alpha=0.6, label="samples (step 0.2)")
    t = np.linspace(0, 1, 300)
    ax[2].plot(t, stats.beta(4, 8).pdf(t), color=C[1], lw=2, label="exact Beta(4, 8)")
    ax[2].set_title("samples vs exact posterior")
    ax[2].set_xlabel(r"$\theta$")
    ax[2].legend(frameon=False)
    save(fig, "metropolis")


def two_modes():
    # Equal mixture of N(-3, 0.5^2) and N(3, 0.5^2)
    def log_f(x):
        return np.log(0.5) + np.logaddexp(stats.norm(-3, 0.5).logpdf(x), stats.norm(3, 0.5).logpdf(x))

    rng = np.random.default_rng(1)
    n = 3000
    a, _ = metropolis(log_f, -4.0, 0.5, n, rng)
    b, _ = metropolis(log_f, 4.0, 0.5, n, rng)
    print(f"modes: R-hat = {rhat(np.stack([a, b])):.1f}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    ax[0].plot(a, color=C[0], lw=0.7, label="chain 1")
    ax[0].plot(b, color=C[1], lw=0.7, label="chain 2")
    ax[0].set_title("two chains, each stuck in one mode")
    ax[0].set_xlabel("iteration")
    ax[0].set_ylabel(r"$\theta$")
    ax[0].legend(frameon=False, loc="center right")
    x = np.linspace(-5, 5, 400)
    ax[1].plot(x, np.exp(log_f(x)), color="black", lw=2, label="true posterior")
    # Each chain's histogram gets area 0.5, so together they would match the true posterior
    bins = np.linspace(-5, 5, 61)
    w = np.full(n, 0.5 / (n * (bins[1] - bins[0])))
    ax[1].hist(a, bins=bins, weights=w, color=C[0], alpha=0.5, label="chain 1 (area 0.5)")
    ax[1].hist(b, bins=bins, weights=w, color=C[1], alpha=0.5, label="chain 2 (area 0.5)")
    ax[1].set_title("each chain alone misses half the posterior")
    ax[1].set_xlabel(r"$\theta$")
    ax[1].legend(frameon=False, fontsize=8)
    save(fig, "modes")


def funnel():
    # Random-walk prior for one step: tau ~ HalfNormal(0.5), step = tau * eps, eps ~ N(0, 1)
    rng = np.random.default_rng(2)
    n = 4000
    tau = np.abs(rng.normal(0, 0.5, n))
    eps = rng.standard_normal(n)
    step = tau * eps

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].scatter(step, tau, s=3, color=C[0], alpha=0.4)
    ax[0].set_title("centred: sampler moves in (step, $\\tau$)")
    ax[0].set_xlabel("step $w_b - w_{b-1}$")
    ax[0].set_ylabel(r"$\tau$ (log scale)")
    ax[1].scatter(eps, tau, s=3, color=C[2], alpha=0.4)
    ax[1].set_title("non-centred: sampler moves in ($\\varepsilon$, $\\tau$)")
    ax[1].set_xlabel(r"$\varepsilon$")
    ax[1].set_ylabel(r"$\tau$ (log scale)")
    for a in ax:
        a.set_yscale("log")
        a.set_ylim(1e-3, 2)
    save(fig, "funnel", note="ApproximateInference")


if __name__ == "__main__":
    coin_posterior()
    two_modes()
    funnel()
