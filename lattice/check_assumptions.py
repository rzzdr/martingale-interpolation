"""Numerical audit of the hypotheses of Theorem 3 (dual h^3) on the exact chains.

usage: uv run --no-project --with numpy python oracle/check_assumptions.py MODEL [G]

For K = 1 and the cell [a,b] = [K - h/2, K + h/2] (h = 0.05) it reports
  (D2)  stopping set at every date is a lower interval {s <= b_t(K')}; b_t nondecreasing in K'; Lipschitz
        constant L_b (finite differences on a K' grid); gap g0 = min_t (K' - b_t(K'))
  (D4)  transversality constant c0 = min |X - C| / |s - b_t| over ITM states with |s - b_t| >= 2 grid cells
  (A_g) OTM anti-concentration: gamma_t from P(C_t(S_t) < u, S_t >= K) ~ u^gamma_t  (u in [1e-8, 1e-3])
  (D5)  band domination: nu such that P(S_u in B_u | S_t = s) <= kappa h C_t(s)^nu over OTM s
        (reported: log-log slope of P(band|s) against C_t(s) in the deep OTM region, and kappa at nu = that slope)
  (D3w) weighted curvature: slope of Gamma_u(y) = max_K' d^2_K C_u(K',y) against C_u(K,y) in the OTM region
A slope >= 1 - eps means the corresponding hypothesis holds with exponent 1 - eps in the probed region.
Reported numbers are diagnostics on a finite grid (tails below 1e-12 are not resolvable), not proofs.
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from chain import model_cev, model_gbm, model_ou_jump  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "cev"
G = int(sys.argv[2]) if len(sys.argv) > 2 else 1201
ch = {"gbm": model_gbm, "cev": model_cev, "ou": model_ou_jump}[MODEL](G=G)
E, S = ch.E, ch.S
K, h = 1.0, 0.05
a, b = K - h / 2, K + h / 2


def boundary(Kp):
    Z, C = ch.snell(Kp)
    bt, ok = [], True
    for m in range(1, E):
        X = ch.X(m, Kp)
        st = (X >= C[m]) & (X > 0)
        idx = np.where(st)[0]
        if len(idx) == 0:
            bt.append(np.nan); continue
        ok &= bool(idx[0] == 0 and idx[-1] - idx[0] + 1 == len(idx))  # lower interval from the grid bottom
        bt.append(S[idx[-1]])
    return np.array(bt), ok, Z, C


Kg = np.linspace(a - 0.05, b + 0.05, 41)
B = []
allok = True
for Kp in Kg:
    bt, ok, _, _ = boundary(Kp); B.append(bt); allok &= ok
B = np.array(B)  # (nK, E-1)
dB = np.diff(B, axis=0) / np.diff(Kg)[:, None]
print(f"model={MODEL} G={G}  K={K} h={h}")
print(f"(D2) stopping sets are lower intervals at all dates/strikes probed: {allok}")
print(f"     b_t nondecreasing in K': {bool(np.all(dB >= -1e-9))};  L_b (max finite-difference slope over dates) "
      f"= {np.nanmax(dB):.3f}  (grid-resolution limited)")
print(f"     g0 = min (K' - b_t(K')) = {np.nanmin(Kg[:, None] - B):.3f}")

bK, _, Z, C = boundary(K)
dS = np.median(np.diff(S))
c0 = np.inf
for m in range(1, E):
    X = ch.X(m, K); itm = X > 0
    far = itm & (np.abs(S - bK[m - 1]) >= 2 * np.diff(S).max())
    if far.any():
        c0 = min(c0, np.min(np.abs(X - C[m])[far] / np.abs(S - bK[m - 1])[far]))
print(f"(D4) transversality c0 = {c0:.3f}")

# distribution of S_t
dist = [np.zeros(ch.G)]; dist[0][ch.i0] = 1.0
for m in range(1, E + 1):
    dist.append(dist[-1] @ ch.P)
print("(A_g) OTM anti-concentration exponents gamma_t (fit of log P(C_t<u, OTM) vs log u, u in [1e-8,1e-3]):")
gam = []
for m in range(1, E):
    otm = S >= K
    c, p = C[m][otm], dist[m][otm]
    us = np.logspace(-8, -3, 11)
    F = np.array([p[c < u].sum() for u in us])
    good = F > 1e-14
    g = np.polyfit(np.log(us[good]), np.log(F[good]), 1)[0] if good.sum() >= 3 else np.nan
    gam.append(g)
print("     " + " ".join(f"t={m}:{g:.2f}" for m, g in zip(range(1, E), gam)) + f"   min={np.nanmin(gam):.2f}")

# band domination and weighted curvature
ba, _, _, Ca = boundary(a)
bb, _, _, Cb = boundary(b)
nus, kap = [], []
for t in range(1, E - 1):
    otm = (S >= K) & (C[t] > 1e-12)
    Pn = np.eye(ch.G)
    pb = np.zeros(ch.G)
    for u in range(t + 1, E + 1):
        Pn = Pn @ ch.P
        band = ((S > a) & (S < b)) if u == E else ((S > ba[u - 1]) & (S <= bb[u - 1]))
        pb = np.maximum(pb, Pn @ band.astype(float))
    x, y = np.log(C[t][otm]), np.log(np.maximum(pb[otm], 1e-300))
    deep = x < np.quantile(x, 0.5)
    nu = np.polyfit(x[deep], y[deep], 1)[0] if deep.sum() > 5 else np.nan
    nus.append(nu)
    kap.append(np.max(pb[otm] / (h * C[t][otm] ** min(nu, 1.0))))
print("(D5) band-domination exponent nu_t (slope of log P(band|s) vs log C_t(s), deep OTM half):")
print("     " + " ".join(f"t={t}:{n:.2f}" for t, n in zip(range(1, E - 1), nus)) +
      f"   min={np.nanmin(nus):.2f};  kappa_t max={np.nanmax(kap):.2e}")

eps = 2e-3
Ks = [a, K, b]
Cs = [ch.snell(k)[1] for k in [a - eps, a, a + eps, K - eps, K, K + eps, b - eps, b, b + eps]]
w = []
for u in range(1, E):
    Gam = np.max([np.abs(Cs[3 * i][u] - 2 * Cs[3 * i + 1][u] + Cs[3 * i + 2][u]) / eps**2 for i in range(3)], axis=0)
    otm = (S >= K) & (C[u] > 1e-12) & (Gam > 1e-14)
    x, y = np.log(C[u][otm]), np.log(Gam[otm])
    deep = x < np.quantile(x, 0.5)
    w.append(np.polyfit(x[deep], y[deep], 1)[0] if deep.sum() > 5 else np.nan)
print("(D3w) weighted-curvature exponent (slope of log Gamma_u vs log C_u, deep OTM half):")
print("     " + " ".join(f"u={u}:{v:.2f}" for u, v in zip(range(1, E), w)) + f"   min={np.nanmin(w):.2f}")
print(f"     global curvature bound Gamma_bar (max over dates/states) = "
      f"{max(np.max(np.abs(Cs[3*i][u]-2*Cs[3*i+1][u]+Cs[3*i+2][u]))/eps**2 for i in range(3) for u in range(E)):.2f}")
