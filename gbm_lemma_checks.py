"""Round 5: numerical spot-checks of the inequalities in review/gbm_otm_proof.md on the T = 2 GBM put
(exact_gap.GBM). These are sanity checks of the lemmas, not part of the proof.
Usage: uv run --no-project --with numpy --with scipy python gbm_lemma_checks.py [out.txt]"""
import sys
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from exact_gap import GBM, stencil

out = open(sys.argv[1], "w") if len(sys.argv) > 1 else sys.stdout
P = lambda *a: print(*a, file=out, flush=True)
for (sig, r, q) in [(0.3, 0.05, 0.0), (0.2, 0.05, 0.03), (0.5, 0.02, 0.0)]:
    m = GBM(sig=sig, r=r, q=q)
    s, mu, rho, D = m.s1, m.m1, np.exp(-m.r * m.dt), m.D
    T, Klo, K = 2, 1.0, 1.0
    P(f"\n== sigma={sig} r={r} q={q}  (s={s:.3f}, m={mu:.4f}, rho={rho:.4f})")
    beta1 = m.cstar
    pstar = min(quad(lambda z: max(1 - np.exp(tau * mu + np.sqrt(tau) * s * z), 0) * norm.pdf(z), -12, 12, limit=200)[0] for tau in (1, 2))
    gamma0 = D[T] * pstar
    P(f"beta_1={beta1:.6f}  >= 1-rho={1-rho:.6f}: {beta1 >= 1-rho}   1-beta_1={1-beta1:.4f} >= gamma0={gamma0:.4f}: {1-beta1 >= gamma0}")
    # Lemma 3: d^2/dlam^2 C_1(lam, x) <= Xi / lam
    Xi = 4 * norm.pdf(1) / s**2 + np.sqrt(2 / np.pi) / s
    lam = np.linspace(0.5, 2.0, 301)
    worst = 0.0
    for x in np.exp(np.linspace(np.log(0.05), np.log(20), 400)):
        e = 1e-4
        C = lambda l: D[2] * m._put(l, np.array([x]))[0]
        d2 = np.array([(C(l + e) - 2 * C(l) + C(l - e)) / e**2 for l in lam])
        worst = max(worst, np.max(d2 * lam / Xi))
    P(f"Lemma 3: max_lam,x lam*d2C/Xi = {worst:.4f}  (<= 1 required)")
    # Lemma 4(a): dF_1/dy >= c_1 = D_2 pbar on (beta_1 K, K)
    pbar = np.exp((m.r - m.q) * m.dt) * norm.cdf((mu + s**2 + np.log(1 - rho)) / s)
    ys = np.linspace(beta1 * K + 1e-6, K - 1e-6, 2000)
    e = 1e-6
    dF = (m.F1(K, ys + e) - m.F1(K, ys - e)) / (2 * e)
    P(f"Lemma 4(a): min dF/dy on ITM continuation = {dF.min():.4f} >= c_1 = {D[2]*pbar:.3e}: {dF.min() >= D[2]*pbar}")
    # Lemma 4(b): eta = -F_1 >= (D1-D2)(beta K - y) on stopping region
    ys = np.linspace(1e-4, beta1 * K, 2000)
    ok = np.all(-m.F1(K, ys) >= (D[1] - D[2]) * (beta1 * K - ys) - 1e-14)
    P(f"Lemma 4(b): chord bound on stopping region: {ok}")
    # Lemma 1 / (S-): W- defect g_2(y) <= 0 everywhere and P g_2 <= 0
    for h in (0.1, 0.01):
        for th in (0.1, 0.5, 0.9):
            a = K - (1 - th) * h
            n, w = stencil("neg", a, h, th)
            ys = np.exp(np.linspace(np.log(0.3), np.log(3), 4001))
            g2 = sum(wk * D[2] * np.maximum(k - ys, 0) for k, wk in zip(n, w)) - D[2] * np.maximum(K - ys, 0)
            Pg = sum(wk * D[2] * m._put(k, ys) for k, wk in zip(n, w)) - D[2] * m._put(K, ys)
            g1 = sum(wk * m.Z1(k, ys) for k, wk in zip(n, w)) - m.Z1(K, ys)
            assert g2.max() <= 1e-15 and Pg.max() <= 1e-15 and g1.max() <= 1e-12, (g2.max(), Pg.max(), g1.max())
    P("Lemma 1: W- defects g_2, P_1 g_2, g_1 <= 0 on a 4001-point grid (h=0.1, 0.01; theta=0.1, 0.5, 0.9): OK")
    # Lemma 7 at t = 1 (tau = 1): P(S_2 in B | y) <= A2 h (1+d+)^2 C_1(K, y) for y >= K, d <= h^-1/2
    A2 = 8 * np.exp(7.5 / s**2) / ((1 - np.exp(-1)) * D[T] * Klo**2)
    for h in (0.01, 0.001):
        ys = np.exp(np.linspace(0, np.log(K) + h**-0.5 - mu, 3000)) * K
        d = np.log(ys) + mu - np.log(K)
        ys, d = ys[d <= h**-0.5], d[d <= h**-0.5]
        pB = norm.cdf((np.log(K + 2 * h) - np.log(ys) - mu) / s) - norm.cdf((np.log(K - 2 * h) - np.log(ys) - mu) / s)
        C1 = D[2] * m._put(K, ys)
        # the sharp ratio, compared to the proved constant (the theorem only needs finiteness)
        ratio = pB / (h * (1 + np.maximum(d, 0))**2 * C1)
        good = np.isfinite(ratio)
        P(f"Lemma 7 (t=1, h={h}): max over y of P(S_2 in B)/(h(1+d+)^2 C_1) = {ratio[good].max():.3e}  vs A2 = {A2:.3e}; "
          f"y up to {ys[good].max():.3g} (d up to {d[good].max():.2f})")
    # Lemma 6 at t = 0, w = 1: P(S_1 in beta_1 B | y) <= A1 h C_0(K, y), C_0 = E Z_1(K, y xi)
    R1 = (2 / (1 - rho)) * np.exp(abs(mu) * T * np.log(2 / (1 - rho)) / s**2)
    A1 = 32 * R1 / (D[T] * gamma0**2 * Klo**2)
    h = 0.005
    worst = 0.0
    for y in np.exp(np.linspace(0, np.log(8), 120)) * K:
        c = np.log(y) + mu
        C0 = quad(lambda u: m.Z1(K, np.array([np.exp(u)]))[0] * norm.pdf((u - c) / s) / s, c - 12 * s, c + 12 * s,
                  points=[np.log(beta1 * K), np.log(K)], limit=400, epsabs=1e-300, epsrel=1e-12)[0]
        pB = norm.cdf((np.log(beta1 * (K + 2 * h)) - c) / s) - norm.cdf((np.log(beta1 * (K - 2 * h)) - c) / s)
        if C0 > 1e-280:
            worst = max(worst, pB / (h * C0))
    P(f"Lemma 6 (t=0, w=1, h={h}): max_y P(S_1 in beta_1 B)/(h C_0) = {worst:.3e}  vs A1 = {A1:.3e}  (<= A1 required)")
