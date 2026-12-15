"""Experiment E3: primal (lower-bound) rates, mean over targets, finer chain. All values exact for the chain.
tangent | frozen anchor policy | interpolated continuation (p=1).
Run:  uv run --no-project --with numpy python oracle/exp_primal.py [G]
"""
import sys
import numpy as np

S0, r, sig, T, E = 1.0, 0.05, 0.3, 1.0, 12
G = int(sys.argv[1]) if len(sys.argv) > 1 else 2401
dt = T / E; mu, sd = (r - 0.5 * sig**2) * dt, sig * np.sqrt(dt)
x = np.linspace(-6 * sig, 6 * sig, G); S = S0 * np.exp(x); i0 = G // 2
P = np.exp(-0.5 * ((x[None, :] - x[:, None] - mu) / sd) ** 2); P /= P.sum(1, keepdims=True)
disc = np.exp(-r * dt * np.arange(E + 1))
X = lambda m, K: disc[m] * np.maximum(K - S, 0)
def snell(K):
    Z = X(E, K); C = [None] * E
    for m in range(E - 1, -1, -1):
        C[m] = P @ Z; Z = np.maximum(X(m, K), C[m])
    return Z[i0], C
def run(K, rule):  # rule(m, Xk) -> stop mask ; returns value and slope at K
    W = X(E, K); g = disc[E] * (S < K)
    for m in range(E - 1, -1, -1):
        st = rule(m); W = np.where(st, X(m, K), P @ W); g = np.where(st, disc[m] * (S < K), P @ g)
    return W[i0], g[i0]
cache = {}
def anc(k):
    k = round(k, 12)
    if k not in cache: cache[k] = snell(k)
    return cache[k]
print(f"G={G}")
print(f"{'h':>8s} {'tangent':>10s} {'frozen':>10s} {'interp1':>10s}")
prev = None
for h in [0.1, 0.05, 0.025, 0.0125, 0.00625]:
    acc = np.zeros(3); n = 0
    for a in np.arange(0.9, 1.1 - 1e-9, h):
        b = a + h; Va, Ca = anc(a); Vb, Cb = anc(b)
        fa = lambda m, Ca=Ca, a=a: (X(m, a) >= Ca[m]) & (X(m, a) > 0)
        fb = lambda m, Cb=Cb, b=b: (X(m, b) >= Cb[m]) & (X(m, b) > 0)
        ga = run(a, fa)[1]; gb = run(b, fb)[1]
        for f in [0.25, 0.5, 0.75]:
            K = a + f * h; th = 1 - f; VK, _ = snell(K)
            tan = max(Va + ga * (K - a), Vb + gb * (K - b))
            frz = max(run(K, fa)[0], run(K, fb)[0])
            i1 = run(K, lambda m: (X(m, K) >= th * Ca[m] + (1 - th) * Cb[m]) & (X(m, K) > 0))[0]
            acc += [VK - tan, VK - frz, VK - i1]; n += 1
    acc /= n
    s = "" if prev is None else "   slopes " + " ".join(f"{np.log2(p/q):.2f}" if q > 0 else "inf" for p, q in zip(prev, acc))
    print(f"{h:8.5f} {acc[0]:10.3e} {acc[1]:10.3e} {acc[2]:10.3e}{s}")
    prev = acc
