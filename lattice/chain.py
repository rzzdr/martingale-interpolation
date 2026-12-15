"""Generic exact finite-state Bermudan oracle for parameter families X_t(K, s).

A model is a finite Markov chain (grid S, row-stochastic kernel P between consecutive exercise dates,
discount factors). The chain IS the law: conditional expectations are exact matrix-vector products, so every
Doob/Haugh-Kogan martingale built here is an exact martingale and every rule is an adapted stopping time.

Decision objects interpolated across the parameter K:
  * continuation functions C_t(k_j, .)     -> primal rule   stop iff X_t(K) >= C_hat_t(K) and X_t(K) > 0
  * anchor martingales M(k_j)              -> dual  M^w = sum_j w_j M(k_j)          (anchor-only information)
  * boundary-aware HK dual                 -> Doob martingale of Zhat = max(X(K), C_hat(K))  (needs P at K)
"""
from __future__ import annotations

import numpy as np


class Chain:
    def __init__(self, S, P, disc, i0, payoff):
        self.S = np.asarray(S, float)
        self.P = np.asarray(P, float)
        self.G = len(self.S)
        self.disc = np.asarray(disc, float)
        self.E = len(self.disc) - 1
        self.i0 = int(i0)
        self.payoff = payoff  # payoff(K, S) -> undiscounted reward array
        self.F = (np.cumsum(self.P, axis=1) + np.arange(self.G)[:, None]).ravel()

    # ---------------------------------------------------------------- exact DP
    def X(self, m, K):
        return self.disc[m] * self.payoff(K, self.S)

    def snell(self, K):
        E = self.E
        Z = [None] * (E + 1); C = [None] * E
        Z[E] = self.X(E, K)
        for m in range(E - 1, -1, -1):
            C[m] = self.P @ Z[m + 1]
            Z[m] = np.maximum(self.X(m, K), C[m])
        return Z, C

    def rule_value(self, K, stopmask_fn):
        """Exact value and K-slope of the rule stopping where stopmask_fn(m) is True (always at E)."""
        E = self.E
        W = self.X(E, K)
        g = self._dX(E, K)
        for m in range(E - 1, -1, -1):
            st = stopmask_fn(m)
            W = np.where(st, self.X(m, K), self.P @ W)
            g = np.where(st, self._dX(m, K), self.P @ g)
        return W[self.i0], g[self.i0]

    def _dX(self, m, K, eps=1e-7):
        return (self.X(m, K + eps) - self.X(m, K - eps)) / (2 * eps)

    def stopset(self, m, K, Cm):
        """Plug-in stopping set at date m for continuation values Cm (put convention: stop only ITM)."""
        Xm = self.X(m, K)
        return (Xm >= Cm) & (Xm > 0)

    def plugin_mask(self, K, Chat):
        return lambda m: self.stopset(m, K, Chat[m])

    def stop_region_contiguous(self, K):
        """True iff, at every date, the optimal stopping set is one contiguous block of grid states."""
        Z, C = self.snell(K)
        for m in range(self.E):
            idx = np.where((self.X(m, K) >= C[m]) & (self.X(m, K) > 0))[0]
            if len(idx) and idx[-1] - idx[0] + 1 != len(idx):
                return False
        return True

    # ---------------------------------------------------------------- paths & martingales
    def paths(self, n, rng):
        E = self.E
        path = np.empty((n, E + 1), dtype=np.int64)
        path[:, 0] = self.i0
        for m in range(1, E + 1):
            i = path[:, m - 1]
            j = np.searchsorted(self.F, i + rng.uniform(size=n), side="left") - i * self.G
            path[:, m] = np.clip(j, 0, self.G - 1)
        return path

    def doob_paths(self, Zproc, path):
        """Doob martingale of an arbitrary node process Zproc[m] (arrays over states), exact: increments
        Zproc[m](S_m) - (P Zproc[m])(S_{m-1})."""
        n, E = len(path), self.E
        M = np.zeros((n, E + 1))
        for m in range(1, E + 1):
            cond = self.P @ Zproc[m]
            M[:, m] = M[:, m - 1] + Zproc[m][path[:, m]] - cond[path[:, m - 1]]
        return M

    def dual_stats(self, K, M, path, VK):
        Xp = self.disc[None, :] * self.payoff(K, self.S[path])
        d = (Xp - M).max(axis=1) - VK
        return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def lagrange_w(nodes, K):
    w = np.ones(len(nodes))
    for j, kj in enumerate(nodes):
        for l, kl in enumerate(nodes):
            if l != j:
                w[j] *= (K - kl) / (kj - kl)
    return w


# ------------------------------------------------------------------------------- models
put = lambda K, S: np.maximum(K - S, 0.0)


def gaussian_kernel(S, mean, sd, dS):
    P = np.exp(-0.5 * ((S[None, :] - mean[:, None]) / sd[:, None]) ** 2) * dS[None, :]
    return P / P.sum(axis=1, keepdims=True)


def model_gbm(G=2401, E=12, r=0.05, sig=0.3, T=1.0):
    dt = T / E
    x = np.linspace(-6 * sig, 6 * sig, G)
    S = np.exp(x)
    mu, sd = (r - 0.5 * sig**2) * dt, sig * np.sqrt(dt)
    P = np.exp(-0.5 * ((x[None, :] - x[:, None] - mu) / sd) ** 2)
    P /= P.sum(1, keepdims=True)
    return Chain(S, P, np.exp(-r * dt * np.arange(E + 1)), G // 2, put)


def model_cev(G=2401, E=12, r=0.05, sig0=0.3, beta=0.5, T=1.0, lo=0.15, hi=3.0):
    """Local-volatility CEV chain: S' ~ N(S e^{r dt}, (sig0 S^beta)^2 dt) on a log-spaced grid.
    Not strike-homogeneous for beta != 1."""
    dt = T / E
    S = np.exp(np.linspace(np.log(lo), np.log(hi), G))
    dS = np.gradient(S)
    P = gaussian_kernel(S, S * np.exp(r * dt), sig0 * S**beta * np.sqrt(dt), dS)
    i0 = int(np.argmin(np.abs(S - 1.0)))
    S = S / S[i0]  # make S0 exactly 1
    return Chain(S, P, np.exp(-r * dt * np.arange(E + 1)), i0, put)


def model_ou_jump(G=2401, E=12, r=0.05, T=1.0, mu=1.0, kappa=2.0, sig=0.25, lam=1.0, mJ=-0.15, sJ=0.08):
    """Mean-reverting OU spot with Gaussian jumps (commodity/asset-selling style). Arithmetic, mean-reverting:
    neither strike-homogeneous nor translation-invariant."""
    dt = T / E
    S = np.linspace(mu - 1.6, mu + 1.4, G)
    dS = np.gradient(S)
    m = mu + (S - mu) * np.exp(-kappa * dt)
    v = sig**2 * (1 - np.exp(-2 * kappa * dt)) / (2 * kappa)
    pj = 1 - np.exp(-lam * dt)
    P = (1 - pj) * gaussian_kernel(S, m, np.full(G, np.sqrt(v)), dS) + pj * gaussian_kernel(
        S, m + mJ, np.full(G, np.sqrt(v + sJ**2)), dS)
    i0 = int(np.argmin(np.abs(S - 1.0)))
    return Chain(S, P, np.exp(-r * dt * np.arange(E + 1)), i0, put)


def model_uniform_increments(G=2401, E=12, r=0.05, T=1.0, w=0.12):
    """Bounded-support kernel (uniform increments in S of half-width w). Used as an adversarial case:
    zero-continuation regions exist and the full-support / band-domination assumption fails."""
    dt = T / E
    S = np.linspace(0.2, 2.2, G)
    P = (np.abs(S[None, :] - S[:, None] * np.exp(r * dt)) <= w).astype(float)
    P /= P.sum(1, keepdims=True)
    i0 = int(np.argmin(np.abs(S - 1.0)))
    return Chain(S, P, np.exp(-r * dt * np.arange(E + 1)), i0, put)
