"""E11: cost of the target-specific correction (Thm G4(b)): sampled localized residual with m kernel draws.

usage: uv run --no-project --with numpy python oracle/exp_resid.py MODEL [G] [NP]

Exact anchors (finite chain). For each cell midpoint target K = (a+b)/2:
  dlin   : theta M(a) + (1-theta) M(b)                                   (I2 fixed)
  dres_m : dlin + sum_u [ r_u(S_u) - (1/m) sum_i r_u(Y_u^i) ],  Y^i ~ P(S_{u-1}, .) iid,
           r_u = max(X_u(K), C_hat_u) - (theta Z_u(a) + (1-theta) Z_u(b))   (I3 with m draws; valid martingale)
  dhk    : exact HK (m = infinity)
Prediction (Thm G4b, alpha=1): gap(dres_m) ~ gap(dhk) + c h^3/m (up to log), i.e. m=1 ~ fixed-weight order and
m ~ 1/h recovers h^4. Also reports E[r^2] (localization: O(h^3)).
"""
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import chain as C  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "cev"
G = int(sys.argv[2]) if len(sys.argv) > 2 else 2401
NP = int(sys.argv[3]) if len(sys.argv) > 3 else 60000
HS = [0.1, 0.05, 0.025, 0.0125]
MS = [1, 4, 16, 64]
ch = {"gbm": C.model_gbm, "cev": C.model_cev, "ou": C.model_ou_jump}[MODEL](G=G)
E = ch.E
rng = np.random.default_rng(5)
path = ch.paths(NP, rng)
t0 = time.time()
MMAX = max(MS)
# inner draws for every path and step: Y[:, u, i] ~ P(S_{u-1}, .)
Y = np.empty((NP, E + 1, MMAX), dtype=np.int32)
for u in range(1, E + 1):
    i = np.repeat(path[:, u - 1], MMAX)
    j = np.searchsorted(ch.F, i + rng.uniform(size=i.size), side="left") - i * ch.G
    Y[:, u, :] = np.clip(j, 0, ch.G - 1).reshape(NP, MMAX)
print(f"model={MODEL} G={G} NP={NP} draws ready {time.time()-t0:.0f}s", flush=True)


def gap(Xp, inc, tau):
    Mp = np.cumsum(inc, axis=1)
    Yv = Xp - Mp
    g = Yv.max(1) - Yv[np.arange(NP), tau]
    return g.mean(), g.std(ddof=1) / np.sqrt(NP)


rows = []
for h in HS:
    res = {k: [] for k in ["dlin", "dhk", "Er2"] + [f"m{m}" for m in MS]}
    for a in np.arange(0.9, 1.1 - 1e-9, h):
        a, b = round(a, 12), round(a + h, 12)
        K, th = (a + b) / 2, 0.5
        Za, Ca = ch.snell(a)
        Zb, Cb = ch.snell(b)
        ZK, CK = ch.snell(K)
        Xs = [ch.X(m, K) for m in range(E + 1)]
        Xp = np.stack([Xs[m][path[:, m]] for m in range(E + 1)], 1)
        st = np.ones((NP, E + 1), bool)
        for m in range(E):
            st[:, m] = ch.stopset(m, K, CK[m])[path[:, m]]
        tau = st.argmax(1)
        Chat = [th * Ca[m] + (1 - th) * Cb[m] for m in range(E)]
        Zhat = [np.maximum(Xs[m], Chat[m]) for m in range(E)] + [Xs[E]]
        dl = np.zeros((NP, E + 1))
        dh = np.zeros((NP, E + 1))
        r = [None] + [Zhat[u] - (th * Za[u] + (1 - th) * Zb[u]) for u in range(1, E + 1)]
        er2 = 0.0
        for u in range(1, E + 1):
            ia, ib = ch.P @ Za[u], ch.P @ Zb[u]
            dl[:, u] = th * (Za[u][path[:, u]] - ia[path[:, u - 1]]) + (1 - th) * (Zb[u][path[:, u]] - ib[path[:, u - 1]])
            dh[:, u] = Zhat[u][path[:, u]] - (ch.P @ Zhat[u])[path[:, u - 1]]
            er2 += np.mean(r[u][path[:, u]] ** 2)
        res["dlin"].append(gap(Xp, dl, tau)[0])
        res["dhk"].append(gap(Xp, dh, tau)[0])
        res["Er2"].append(er2 / E)
        for m in MS:
            inc = dl.copy()
            for u in range(1, E + 1):
                inc[:, u] += r[u][path[:, u]] - r[u][Y[:, u, :m]].mean(1)
            res[f"m{m}"].append(gap(Xp, inc, tau)[0])
    rows.append((h, {k: np.mean(v) for k, v in res.items()}))
    print(f"h={h} done {time.time()-t0:.0f}s", flush=True)

keys = ["dlin"] + [f"m{m}" for m in MS] + ["dhk", "Er2"]
print("\nMEAN over cell midpoints (paired pathwise gap, exact anchors):")
print(f"{'h':>8s} " + " ".join(f"{k:>10s}" for k in keys))
for h, d in rows:
    print(f"{h:8.4f} " + " ".join(f"{d[k]:10.3e}" for k in keys))
print("log2 slopes:")
for (h1, d1), (h2, d2) in zip(rows[:-1], rows[1:]):
    print(f"  {h1:.4f}->{h2:.4f} " + " ".join(f"{np.log2(d1[k]/d2[k]):10.2f}" if d1[k] > 0 and d2[k] > 0 else f"{'n/a':>10s}" for k in keys))
print("excess over exact HK, (gap_m - gap_hk) * m / h^3  (Thm G4b predicts roughly constant in m and h):")
for h, d in rows:
    print(f"  h={h:.4f} " + " ".join(f"m={m}: {(d[f'm{m}'] - d['dhk']) * m / h**3:8.3f}" for m in MS))
print(f"total {time.time()-t0:.0f}s")
