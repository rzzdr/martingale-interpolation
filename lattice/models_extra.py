"""Extra exact-chain models for round 3 (mechanism tests and a non-financial application).

smooth_cev : CEV chain with a reward that is SMOOTH (C-infinity) in the parameter K at every date:
             X_t(K, s) = D_t * eps * log(1 + exp((K - s)/eps)), eps = 0.05 (softplus put).
             No payoff kink; the only parameter-singularity is the free boundary (Snell envelope kink).
sprt_cost  : finite-horizon Bayesian sequential test of H0: mu=-m vs H1: mu=+m (N(mu,1) observations),
             state = posterior log-odds l, law = Bayes predictive (mixture) law. Reward (to maximize)
             X_t(lam, l) = -min(pi, 1-pi) - c0*lam*t   (0-1 terminal loss, sampling cost c0*lam per obs).
             Reward AFFINE in lam: no reward kink at all; free boundary |l| = b_t(lam) moves with lam.
sprt_ratio : same test, sampling cost fixed, terminal loss ratio as the parameter:
             X_t(lam, l) = -min(lam*pi, 1-pi) - c0*t. Reward convex (max of affine) in lam with a kink at
             pi = 1/(1+lam) that moves with lam: the analogue of the payoff kink.
"""
import numpy as np

from chain import Chain, model_cev


class GenChain(Chain):
    """Chain with a date-dependent reward payoff_t(m, K, S) and stop rule X >= C (no ITM condition)."""

    def __init__(self, S, P, i0, payoff_t, E):
        super().__init__(S, P, np.ones(E + 1), i0, payoff=None)
        self.payoff_t = payoff_t

    def X(self, m, K):
        return self.payoff_t(m, K, self.S)

    def stopset(self, m, K, Cm):
        return self.X(m, K) >= Cm


class SmoothCEV(Chain):
    def __init__(self, base, eps=0.05):
        super().__init__(base.S, base.P, base.disc, base.i0, payoff=None)
        self.eps = eps

    def X(self, m, K):
        x = (K - self.S) / self.eps
        return self.disc[m] * self.eps * np.logaddexp(0.0, x)

    def stopset(self, m, K, Cm):
        return self.X(m, K) >= Cm


def sprt_chain(G=2401, E=15, mu=0.3, L=10.0):
    """Posterior log-odds chain under the Bayes predictive law. Increment dl = 2*mu*Y,
    Y ~ pi N(mu,1) + (1-pi) N(-mu,1)  =>  dl ~ pi N(2mu^2, 4mu^2) + (1-pi) N(-2mu^2, 4mu^2)."""
    l = np.linspace(-L, L, G)
    pi = 1.0 / (1.0 + np.exp(-l))
    dl = l[1] - l[0]
    d = l[None, :] - l[:, None]
    s = 2 * mu
    m1 = 2 * mu**2
    k1 = np.exp(-0.5 * ((d - m1) / s) ** 2)
    k0 = np.exp(-0.5 * ((d + m1) / s) ** 2)
    k1 /= k1.sum(1, keepdims=True)
    k0 /= k0.sum(1, keepdims=True)
    P = pi[:, None] * k1 + (1 - pi)[:, None] * k0
    P /= P.sum(1, keepdims=True)
    i0 = G // 2
    return l, pi, P, i0


def build(name, G):
    if name == "smooth_cev":
        return SmoothCEV(model_cev(G=G)), (0.9, 1.1)
    if name in ("sprt_cost", "sprt_ratio"):
        E = 15
        l, pi, P, i0 = sprt_chain(G=G, E=E)
        c0 = 0.01
        if name == "sprt_cost":
            pay = lambda m, lam, S: -np.minimum(pi, 1 - pi) - c0 * lam * m
            rng = (0.6, 1.4)
        else:
            pay = lambda m, lam, S: -np.minimum(lam * pi, 1 - pi) - c0 * m
            rng = (0.6, 1.4)
        return GenChain(l, P, i0, pay, E), rng
    raise ValueError(name)
