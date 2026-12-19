"""Figures for docs/theory/ECP-Distributions.md.

Run from the repo root: .venv/bin/python docs/theory/img/make_distribution_figures.py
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


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"ECP-Distributions-{name}.png", facecolor="white")
    plt.close(fig)


def discrete():
    fig, ax = plt.subplots(1, 4, figsize=(13, 3))

    ax[0].bar([0, 1], [0.7, 0.3], color=C[0], width=0.5)
    ax[0].set_xticks([0, 1], ["clean (0)", "blunder (1)"])
    ax[0].set_title(r"Bernoulli($\theta = 0.3$)")
    ax[0].set_ylabel("probability")

    k = np.arange(0, 13)
    ax[1].bar(k, stats.binom.pmf(k, 30, 0.1), color=C[0])
    ax[1].set_title(r"Binomial($m = 30, \theta = 0.1$)")
    ax[1].set_xlabel("blunders in 30 moves")

    ax[2].bar([0, 1, 2], [0.099, 0.242, 0.659], color=C[0], width=0.5)
    ax[2].set_xticks([0, 1, 2], ["Qxf7+", "Nf3", "dxe5"])
    ax[2].set_title("Categorical (a softmax output)")

    k = np.arange(0, 13)
    ax[3].bar(k, stats.poisson.pmf(k, 3), color=C[0])
    ax[3].set_title(r"Poisson($\lambda = 3$)")
    ax[3].set_xlabel("checks in a game")

    for a in (ax[1], ax[3]):
        a.set_xticks(range(0, 13, 2))
    for a in ax:
        a.set_ylim(0, 1 if a in (ax[0], ax[2]) else 0.3)
    save(fig, "discrete")


def normal_laplace():
    x = np.linspace(-4, 4, 801)
    b = 1 / np.sqrt(2)  # Laplace scale with variance 1
    n, l = stats.norm.pdf(x), stats.laplace.pdf(x, scale=b)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))

    ax[0].plot(x, n, color=C[0], label=r"Normal($0, 1$)")
    ax[0].plot(x, l, color=C[1], label=r"Laplace($0, b = 0.71$)")
    ax[0].plot(x, stats.norm.pdf(x, scale=0.5), color=C[0], ls="--", label=r"Normal($0, 0.5^2$)")
    ax[0].set_title("Density (Normal and Laplace have variance 1)")
    ax[0].set_xlabel("weight $w$")
    ax[0].legend(frameon=False, fontsize=8)

    ax[1].plot(x, np.log(n), color=C[0], label=r"Normal: $-w^2/2$ + const (L2)")
    ax[1].plot(x, np.log(l), color=C[1], label=r"Laplace: $-|w|/b$ + const (L1)")
    ax[1].set_title("Log density = the penalty, flipped")
    ax[1].set_xlabel("weight $w$")
    ax[1].set_ylim(-8, 0.5)
    ax[1].legend(frameon=False, fontsize=8)
    save(fig, "normal-laplace")


def halfnormal_gumbel():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))

    x = np.linspace(0, 2, 401)
    for s, c in [(0.5, C[0]), (1.0, C[1])]:
        ax[0].plot(x, stats.halfnorm.pdf(x, scale=s), color=c, label=f"HalfNormal({s})")
    ax[0].axvline(0.5 * np.sqrt(2 / np.pi), color=C[0], ls=":", lw=1)
    ax[0].set_title(r"HalfNormal: prior on a step size $\tau_f$")
    ax[0].set_xlabel(r"$\tau$")
    ax[0].legend(frameon=False, fontsize=8)

    x = np.linspace(-3, 6, 901)
    ax[1].plot(x, stats.gumbel_r.pdf(x), color=C[0], label="Gumbel(0, 1)")
    ax[1].plot(x, stats.norm.pdf(x), color="grey", ls="--", label="Normal(0, 1) for comparison")
    ax[1].axvline(np.euler_gamma, color=C[0], ls=":", lw=1)
    ax[1].set_title("Gumbel: skewed right (mean 0.58 dotted)")
    ax[1].set_xlabel(r"noise $\epsilon$")
    ax[1].legend(frameon=False, fontsize=8)
    save(fig, "halfnormal-gumbel")


def beta_shapes():
    x = np.linspace(0.001, 0.999, 999)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))

    for (a, b), c in zip([(1, 1), (2, 2), (0.5, 0.5), (2, 5), (5, 2)], C):
        ax[0].plot(x, stats.beta.pdf(x, a, b), color=c, label=f"Beta({a}, {b})")
    ax[0].set_ylim(0, 3.5)
    ax[0].set_title("Shapes")
    ax[0].set_xlabel(r"$\theta$")
    ax[0].legend(frameon=False, fontsize=8)

    for (a, b), c in [((2, 18), C[0]), ((20, 180), C[1])]:
        ax[1].plot(x, stats.beta.pdf(x, a, b), color=c, label=f"Beta({a}, {b})")
    ax[1].axvline(0.1, color="grey", ls=":", lw=1)
    ax[1].set_xlim(0, 0.4)
    ax[1].set_title("Same mean 0.10, different concentration")
    ax[1].set_xlabel(r"$\theta$ (blunder rate)")
    ax[1].legend(frameon=False, fontsize=8)
    save(fig, "beta-shapes")


def beta_pseudocounts():
    x = np.linspace(0.0005, 0.9995, 1999)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))

    lik = x**1 * (1 - x) ** 17
    lik = lik / np.trapezoid(lik, x)
    ax[0].plot(x, lik, color=C[0], lw=4, alpha=0.4, label=r"likelihood $\theta^1(1-\theta)^{17}$, rescaled")
    ax[0].plot(x, stats.beta.pdf(x, 2, 18), color=C[1], ls="--", label="Beta(2, 18) density")
    ax[0].set_xlim(0, 0.5)
    ax[0].set_title("Beta(2, 18) = what 1 blunder in 18 moves looks like")
    ax[0].set_xlabel(r"$\theta$")
    ax[0].legend(frameon=False, fontsize=8)

    for (a, b), c, lab in [((2, 18), C[0], "prior Beta(2, 18)"),
                           ((5, 25), C[1], "+3 in 10: Beta(5, 25)"),
                           ((6, 44), C[2], "+1 in 20: Beta(6, 44)")]:
        ax[1].plot(x, stats.beta.pdf(x, a, b), color=c, label=lab)
    ax[1].set_xlim(0, 0.5)
    ax[1].set_title("Updating = adding counts")
    ax[1].set_xlabel(r"$\theta$")
    ax[1].legend(frameon=False, fontsize=8)
    save(fig, "beta-pseudocounts")


def dirichlet():
    rng = np.random.default_rng(0)
    corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    params = [(1, 1, 1), (6, 3, 1), (0.3, 0.3, 0.3), (20, 20, 20)]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
    for a, alpha in zip(ax, params):
        pts = rng.dirichlet(alpha, 1500) @ corners
        a.plot(*np.vstack([corners, corners[:1]]).T, color="black", lw=0.8)
        a.scatter(pts[:, 0], pts[:, 1], s=2, alpha=0.4, color=C[0])
        for (cx, cy), lab, dx, dy in zip(corners, [r"$\theta_1=1$", r"$\theta_2=1$", r"$\theta_3=1$"],
                                         [-0.05, 0.05, 0], [-0.08, -0.08, 0.05]):
            a.text(cx + dx, cy + dy, lab, ha="center", fontsize=8)
        a.set_title(f"Dirichlet{alpha}", pad=18)
        a.set_aspect("equal")
        a.axis("off")
    save(fig, "dirichlet")


def gamma():
    x = np.linspace(0.001, 8, 800)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for (a, b), c in zip([(1, 1), (2, 1), (6, 2), (30, 10)], C):
        ax.plot(x, stats.gamma.pdf(x, a, scale=1 / b), color=c, label=f"Gamma(a={a}, b={b}), mean {a / b:g}")
    ax.set_title(r"Gamma: prior on a rate $\lambda$")
    ax.set_xlabel(r"$\lambda$")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "gamma")


if __name__ == "__main__":
    for f in (discrete, normal_laplace, halfnormal_gumbel, beta_shapes, beta_pseudocounts, dirichlet, gamma):
        f()
