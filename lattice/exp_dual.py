"""Experiment E2: rate of the interpolated-Doob-martingale dual gap vs the chord gap (finer chain, more paths).

Same model class as exp_interp.py (finite chain = the law). For each anchor spacing h we report the MEAN over
(cell, target) of
  chord gap        alpha V(a) + (1-alpha) V(b) - V(K)                  (exact)
  dual-interp gap  E[max_t (X_t(K) - alpha M*_t(a) - (1-alpha) M*_t(b))] - V(K)   (MC, exact martingale)
Means over targets avoid the upward selection bias of a max over noisy estimates.
Run:  uv run --no-project --with numpy python oracle/exp_dual.py
"""
from __future__ import annotations

import numpy as np

SEED = 11
S0, r, sig, T, E = 1.0, 0.05, 0.3, 1.0, 12
G = 2401
dt = T / E
mu, sd = (r - 0.5 * sig**2) * dt, sig * np.sqrt(dt)
x = np.linspace(-6 * sig, 6 * sig, G)
S = S0 * np.exp(x)
i0 = G // 2
P = np.exp(-0.5 * ((x[None, :] - x[:, None] - mu) / sd) ** 2)
P /= P.sum(axis=1, keepdims=True)
Fflat = (np.cumsum(P, axis=1) + np.arange(G)[:, None]).ravel()
disc = np.exp(-r * dt * np.arange(E + 1))


def snell(K):
    Z = [None] * (E + 1); C = [None] * (E + 1)
    Z[E] = disc[E] * np.maximum(K - S, 0)
    for m in range(E - 1, -1, -1):
        C[m] = P @ Z[m + 1]
        Z[m] = np.maximum(disc[m] * np.maximum(K - S, 0), C[m])
    return Z, C


HS = [0.1, 0.05, 0.025, 0.0125, 0.00625]
LO, HI = 0.9, 1.1
TGT = [0.25, 0.5, 0.75]  # positions inside each cell
sn = {}


def get(k):
    k = round(k, 12)
    if k not in sn:
        sn[k] = snell(k)
    return sn[k]


plan = []
for h in HS:
    for a in np.arange(LO, HI - 1e-9, h):
        for f in TGT:
            plan.append((h, round(a, 12), round(a + h, 12), round(a + f * h, 12), 1 - f))
for _, a, b, K, _ in plan:
    get(a); get(b); get(K)
print(f"G={G}, E={E}, snell solves={len(sn)}, targets={len(plan)}")

rng = np.random.default_rng(SEED)
NCH, CH = 10, 100000
s1 = np.zeros(len(plan)); s2 = np.zeros(len(plan))
for c in range(NCH):
    path = np.empty((CH, E + 1), dtype=np.int64); path[:, 0] = i0
    for m in range(1, E + 1):
        i = path[:, m - 1]
        j = np.searchsorted(Fflat, i + rng.uniform(size=CH), side="left") - i * G
        path[:, m] = np.clip(j, 0, G - 1)
    Mc = {}

    def M(k):
        if k not in Mc:
            Z, C = get(k)
            inc = np.stack([Z[m][path[:, m]] - C[m - 1][path[:, m - 1]] for m in range(1, E + 1)], axis=1)
            Mc[k] = np.concatenate([np.zeros((CH, 1)), np.cumsum(inc, axis=1)], axis=1)
        return Mc[k]

    Sp = S[path]
    for n, (h, a, b, K, al) in enumerate(plan):
        d = (disc[None, :] * np.maximum(K - Sp, 0) - al * M(a) - (1 - al) * M(b)).max(1) - get(K)[0][0][i0]
        s1[n] += d.sum(); s2[n] += (d**2).sum()
    del Mc
NP = NCH * CH
mean = s1 / NP
se = np.sqrt(np.maximum(s2 / NP - mean**2, 0) / NP)
print(f"MC paths NP={NP}, seed={SEED}")
print(f"{'h':>8s} {'chord':>10s} {'dual_int':>10s} {'se(mean)':>9s} {'ratio':>7s}")
prev = None
out = []
for h in HS:
    sel = [n for n, p in enumerate(plan) if p[0] == h]
    ch = np.mean([plan[n][4] * get(plan[n][1])[0][0][i0] + (1 - plan[n][4]) * get(plan[n][2])[0][0][i0]
                  - get(plan[n][3])[0][0][i0] for n in sel])
    dm = mean[sel].mean(); ds = np.sqrt((se[sel] ** 2).sum()) / len(sel)
    out.append((h, ch, dm, ds))
    print(f"{h:8.5f} {ch:10.3e} {dm:10.3e} {ds:9.1e} {dm/ch:7.3f}")
print("log2 slopes (chord, dual_int):")
for (h1, c1, d1, _), (h2, c2, d2, _) in zip(out[:-1], out[1:]):
    print(f"  {h1:.5f}->{h2:.5f}: chord={np.log2(c1/c2):.2f}  dual_int={np.log2(d1/d2):.2f}")
