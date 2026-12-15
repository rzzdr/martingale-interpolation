"""Exact finite-state oracle for auditing the APOS blueprint.

Model: Cox-Ross-Rubinstein binomial tree under a fixed risk-neutral law Q.
All quantities are DISCOUNTED (D_t = exp(-r t dt)). Everything here is exact
(finite sums over nodes or over all 2^n paths); no Monte Carlo.

Notation follows the blueprint:
  X_t(K)  = D_t (K - S_t)^+                (Bermudan put family, parameter = strike K)
  V(K)    = sup_tau E[X_tau(K)]             (Snell envelope at t=0)
  L(tau,K)= E[X_tau(K)]                     (fixed, frozen stopping rule)
  U(M,K)  = E[max_t (X_t(K) - M_t)]         (Rogers / Haugh-Kogan dual)
  G       = max_t(X_t - M_t) - X_tau + M_tau  (paired pathwise gap, >= 0)
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass
class Tree:
    S0: float = 1.0
    r: float = 0.05
    sigma: float = 0.3
    Tmat: float = 1.0
    n: int = 12

    def __post_init__(self):
        self.dt = self.Tmat / self.n
        self.u = np.exp(self.sigma * np.sqrt(self.dt))
        self.d = 1.0 / self.u
        self.q = (np.exp(self.r * self.dt) - self.d) / (self.u - self.d)
        assert 0.0 < self.q < 1.0
        self.disc = np.exp(-self.r * self.dt * np.arange(self.n + 1))
        self.Dmax = float(self.disc.max())  # = 1 at t = 0

    # ---- node quantities -------------------------------------------------
    def S(self, t: int) -> np.ndarray:
        j = np.arange(t + 1)
        return self.S0 * self.u ** (2 * j - t)

    def X(self, t: int, K: float) -> np.ndarray:
        return self.disc[t] * np.maximum(K - self.S(t), 0.0)

    def snell(self, K: float):
        """Return (Z, stop): discounted Snell envelope and optimal stop sets.

        stop[t][j] is True iff X_t >= continuation and X_t > 0 (always True at n).
        tau*(K) = first t with stop[t][j_t]."""
        n, q = self.n, self.q
        Z = [None] * (n + 1)
        stop = [None] * (n + 1)
        Z[n] = self.X(n, K)
        stop[n] = np.ones(n + 1, dtype=bool)
        for t in range(n - 1, -1, -1):
            C = q * Z[t + 1][1:] + (1 - q) * Z[t + 1][:-1]
            Xt = self.X(t, K)
            stop[t] = (Xt >= C) & (Xt > 0)
            Z[t] = np.where(stop[t], Xt, C)
        return Z, stop

    def V(self, K: float) -> float:
        return float(self.snell(K)[0][0][0])

    def eval_policy(self, stop, K: float) -> float:
        """Exact E[X_tau(K)] for a frozen stop-set policy (an adapted stopping time)."""
        n, q = self.n, self.q
        W = self.X(n, K)
        for t in range(n - 1, -1, -1):
            C = q * W[1:] + (1 - q) * W[:-1]
            W = np.where(stop[t], self.X(t, K), C)
        return float(W[0])

    def policy_subgradient(self, stop, K: float) -> float:
        """d/dK E[X_tau(K)] using the right-continuous choice D_tau 1[S_tau < K]... we use
        1[S_tau <= K] is also valid; any value between left/right derivative is a subgradient."""
        n, q = self.n, self.q
        W = self.disc[n] * (self.S(n) < K).astype(float)
        for t in range(n - 1, -1, -1):
            C = q * W[1:] + (1 - q) * W[:-1]
            W = np.where(stop[t], self.disc[t] * (self.S(t) < K), C)
        return float(W[0])


class PathSpace:
    """All 2^n paths of a Tree, with exact probabilities."""

    def __init__(self, tree: Tree):
        self.tree = tree
        n = tree.n
        ups = np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.int64)
        self.ups = ups
        self.J = np.concatenate([np.zeros((len(ups), 1), dtype=np.int64), np.cumsum(ups, axis=1)], axis=1)
        nu = ups.sum(axis=1)
        self.prob = tree.q ** nu * (1 - tree.q) ** (n - nu)
        t = np.arange(n + 1)
        self.Spath = tree.S0 * tree.u ** (2 * self.J - t[None, :])
        assert abs(self.prob.sum() - 1) < 1e-12

    def E(self, x: np.ndarray) -> float:
        return float(np.dot(self.prob, x))

    def Xpath(self, K: float) -> np.ndarray:
        return self.tree.disc[None, :] * np.maximum(K - self.Spath, 0.0)

    def tau(self, stop) -> np.ndarray:
        """First stopping index along each path for node stop sets."""
        n = self.tree.n
        P = len(self.prob)
        tau = np.full(P, n, dtype=np.int64)
        done = np.zeros(P, dtype=bool)
        for t in range(n + 1):
            s = stop[t][self.J[:, t]] & ~done
            tau[s] = t
            done |= s
        return tau

    def doob(self, Z) -> np.ndarray:
        """Doob martingale of Z along each path; M_0 = 0. Exact zero conditional increments."""
        q = self.tree.q
        n = self.tree.n
        P = len(self.prob)
        M = np.zeros((P, n + 1))
        for s in range(1, n + 1):
            jp = self.J[:, s - 1]
            cond = q * Z[s][jp + 1] + (1 - q) * Z[s][jp]
            M[:, s] = M[:, s - 1] + Z[s][self.J[:, s]] - cond
        return M

    def predictable_martingale(self, coef_fn) -> np.ndarray:
        """M_t = sum_s c_{s-1}(path up to s-1) * (1[up_s] - q). coef_fn(s, J_prev) -> array."""
        q = self.tree.q
        n = self.tree.n
        M = np.zeros((len(self.prob), n + 1))
        for s in range(1, n + 1):
            c = coef_fn(s, self.J[:, : s])
            M[:, s] = M[:, s - 1] + c * (self.ups[:, s - 1] - q)
        return M

    # ---- dual / gap pathwise quantities ------------------------------------
    def dual_path(self, M: np.ndarray, K: float) -> np.ndarray:
        return (self.Xpath(K) - M).max(axis=1)

    def gap_path(self, tau: np.ndarray, M: np.ndarray, K: float) -> np.ndarray:
        X = self.Xpath(K)
        idx = np.arange(len(tau))
        return (X - M).max(axis=1) - X[idx, tau] + M[idx, tau]

    def primal_path(self, tau: np.ndarray, K: float) -> np.ndarray:
        X = self.Xpath(K)
        return X[np.arange(len(tau)), tau]

    def martingale_check(self, M: np.ndarray) -> float:
        """Max |E[M_s - M_{s-1} | F_{s-1}]| over all nodes-with-history (exact)."""
        n = self.tree.n
        worst = 0.0
        for s in range(1, n + 1):
            # group paths by prefix (first s-1 moves)
            key = self.ups[:, : s - 1] @ (1 << np.arange(s - 1)) if s > 1 else np.zeros(len(self.prob), dtype=np.int64)
            inc = M[:, s] - M[:, s - 1]
            num = np.bincount(key, weights=self.prob * inc)
            den = np.bincount(key, weights=self.prob)
            m = np.abs(num[den > 0] / den[den > 0]).max()
            worst = max(worst, m)
        return worst
