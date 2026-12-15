"""Experiment E1: does interpolating DECISIONS across strikes beat the geometric sandwich in RATE?

Model: finite-state Markov chain on a fine log-price grid with a smooth (Gaussian, row-normalised) transition
kernel between E Bermudan exercise dates. This chain IS the model (fixed law Q); all conditional expectations
are exact matrix-vector products, so every Doob martingale below is an exact martingale and every rule below is
an adapted stopping time. Lower-side values are exact; upper-side (dual) values use Monte Carlo over chain paths
(exact martingale increments), reported with standard errors.

For a cell [a,b] of width h and target K inside it we compare, at the worst target in the cell:
  lower side   V(K) - LB(K):  tangent line | frozen anchor policy | interpolated continuation (p=1, p=3)
  upper side   UB(K) - V(K):  chord        | interpolated Doob martingales (p=1, p=3; p=3 has negative weights)
Run:  uv run --no-project --with numpy python oracle/exp_interp.py
"""
from __future__ import annotations

import numpy as np

SEED = 7
S0, r, sig, T, E = 1.0, 0.05, 0.3, 1.0, 12
G = 1201
dt = T / E
mu = (r - 0.5 * sig**2) * dt
sd = sig * np.sqrt(dt)
half = 6 * sig * np.sqrt(T)
x = np.linspace(-half, half, G)  # log(S/S0); index G//2 is S0
S = S0 * np.exp(x)
i0 = G // 2
P = np.exp(-0.5 * ((x[None, :] - x[:, None] - mu) / sd) ** 2)
P /= P.sum(axis=1, keepdims=True)
disc = np.exp(-r * dt * np.arange(E + 1))


def Xm(m, K):
    return disc[m] * np.maximum(K - S, 0.0)


def snell(K):
    Z = [None] * (E + 1); C = [None] * (E + 1)
    Z[E] = Xm(E, K)
    for m in range(E - 1, -1, -1):
        C[m] = P @ Z[m + 1]
        Z[m] = np.maximum(Xm(m, K), C[m])
    return Z, C


def eval_rule(K, contC):
    """Exact value of rule: stop at m iff X_m(K) >= contC[m] and X_m(K) > 0; always stop at E."""
    W = Xm(E, K)
    for m in range(E - 1, -1, -1):
        Xk = Xm(m, K)
        W = np.where((Xk >= contC[m]) & (Xk > 0), Xk, P @ W)
    return W[i0]


def frozen_value_and_slope(Kanchor_C, Kanchor, K):
    """Frozen anchor stop set (decided with the anchor strike) evaluated at K; also slope at K."""
    W = Xm(E, K); g = disc[E] * (S < K)
    for m in range(E - 1, -1, -1):
        Xa = Xm(m, Kanchor)
        stop = (Xa >= Kanchor_C[m]) & (Xa > 0)
        W = np.where(stop, Xm(m, K), P @ W)
        g = np.where(stop, disc[m] * (S < K), P @ g)
    return W[i0], g[i0]


def lagrange_w(nodes, K):
    w = np.ones(len(nodes))
    for j, kj in enumerate(nodes):
        for l, kl in enumerate(nodes):
            if l != j:
                w[j] *= (K - kl) / (kj - kl)
    return w


rng = np.random.default_rng(SEED)
NP = 60000
cdf = np.cumsum(P, axis=1)
path = np.empty((NP, E + 1), dtype=np.int64); path[:, 0] = i0
for m in range(1, E + 1):
    u = rng.uniform(size=NP)
    path[:, m] = np.minimum((cdf[path[:, m - 1]] < u[:, None]).sum(axis=1), G - 1)

cache = {}


def anchor(k):
    k = round(k, 10)
    if k not in cache:
        Z, C = snell(k)
        M = np.zeros((NP, E + 1))
        for m in range(1, E + 1):
            M[:, m] = M[:, m - 1] + Z[m][path[:, m]] - C[m - 1][path[:, m - 1]]
        cache[k] = dict(Z=Z, C=C, V=Z[0][i0], M=M)
    return cache[k]


def Xpath(K):
    return disc[None, :] * np.maximum(K - S[path], 0.0)


print(f"chain: G={G}, E={E} exercise dates, NP={NP} MC paths for duals, seed={SEED}")
print(f"{'h':>7s} | {'tangent':>9s} {'frozen':>9s} {'interp1':>9s} {'interp3':>9s} | "
      f"{'chord':>9s} {'dualint1':>9s} {'(se)':>8s} {'dualint3':>9s} {'(se)':>8s}")
rows = []
for h in [0.1, 0.05, 0.025, 0.0125]:
    cells = [(a, a + h) for a in np.arange(0.9, 1.1 - 1e-9, h)]
    worst = dict(tan=0, frz=0, i1=0, i3=0, chord=0, d1=0, d3=0, d1se=0, d3se=0)
    for a, b in cells:
        A, B = anchor(a), anchor(b)
        Am, Bp = anchor(a - h), anchor(b + h)
        ga = frozen_value_and_slope(A["C"], a, a)[1]
        gb = frozen_value_and_slope(B["C"], b, b)[1]
        for K in np.linspace(a, b, 7)[1:-1]:
            ZK, CK = snell(K)
            VK = ZK[0][i0]
            al = (b - K) / h
            tan = max(A["V"] + ga * (K - a), B["V"] + gb * (K - b))
            frz = max(frozen_value_and_slope(A["C"], a, K)[0], frozen_value_and_slope(B["C"], b, K)[0])
            C1 = [al * A["C"][m] + (1 - al) * B["C"][m] for m in range(E)]
            w3 = lagrange_w([a - h, a, b, b + h], K)
            anc3 = [Am, A, B, Bp]
            C3 = [sum(w3[j] * anc3[j]["C"][m] for j in range(4)) for m in range(E)]
            i1, i3 = eval_rule(K, C1), eval_rule(K, C3)
            chord = al * A["V"] + (1 - al) * B["V"]
            Xp = Xpath(K)
            d1 = (Xp - (al * A["M"] + (1 - al) * B["M"])).max(1) - VK
            d3 = (Xp - sum(w3[j] * anc3[j]["M"] for j in range(4))).max(1) - VK
            for key, val in [("tan", VK - tan), ("frz", VK - frz), ("i1", VK - i1), ("i3", VK - i3),
                             ("chord", chord - VK)]:
                worst[key] = max(worst[key], val)
                assert val >= -1e-12, (key, val)
            if d1.mean() > worst["d1"]:
                worst["d1"], worst["d1se"] = d1.mean(), d1.std() / np.sqrt(NP)
            if d3.mean() > worst["d3"]:
                worst["d3"], worst["d3se"] = d3.mean(), d3.std() / np.sqrt(NP)
    rows.append((h, worst))
    print(f"{h:7.4f} | {worst['tan']:9.2e} {worst['frz']:9.2e} {worst['i1']:9.2e} {worst['i3']:9.2e} | "
          f"{worst['chord']:9.2e} {worst['d1']:9.2e} {worst['d1se']:8.1e} {worst['d3']:9.2e} {worst['d3se']:8.1e}")

print("\nempirical log2 slope between successive h (rate exponent in h):")
keys = ["tan", "frz", "i1", "i3", "chord", "d1", "d3"]
for (h1, w1), (h2, w2) in zip(rows[:-1], rows[1:]):
    sl = {k: np.log2(w1[k] / w2[k]) if w1[k] > 0 and w2[k] > 0 else float("nan") for k in keys}
    print(f"  {h1:.4f}->{h2:.4f}: " + "  ".join(f"{k}={sl[k]:.2f}" for k in keys))
