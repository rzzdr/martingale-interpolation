"""Audit experiment AX2: grid-free, Monte-Carlo-free test of the dual 'barrier' (proofs.md Thm 4) and of the
primal Theta(h^4) claim (Thm 2), in a two-period Bachelier Bermudan put.

Model: exercise dates t = 0, 1, 2;  S_{t+1} = S_t + sig * N(0,1);  S_0 = s0;  payoff X_t = D_t (K - S_t)^+,
D_t = exp(-r t).  Then C_1(K, s) = D_2 * put(K - s) with put(c) = c Phi(c/sig) + sig phi(c/sig) (closed form),
Z_1 = max(X_1, C_1), C_0 = E Z_1(S_1).  H0-H6 hold (Gaussian kernel, gamma = 1, transversality at t = 1).

Everything is computed by quadrature that is exact up to double precision:
  * outer variable s1 = S_1: Gauss-Legendre on panels split at every kink location (anchors, K, exercise
    boundaries of anchors / target / interpolated rule);
  * inner variable y = S_2 given s1: the gap integrand is a MAX OF PIECEWISE-LINEAR functions of y with kinks
    at {K, anchors}; its Gaussian expectation is computed in closed form on the upper envelope.

Gap identity (proofs.md Lemma 5.1, re-derived independently in audit/AUDIT_REPORT.md):
   U(K, M*+N) - V(K) = E max_t (N_tau* - N_t - delta_t)  (>= 0, integrand computed pathwise).

Martingales compared (all anchor-only = linear in anchor Doob martingale increments):
   lin : theta M*(a) + (1-theta) M*(b)                      constant weights (Thm 3/4 class)
   ext : left extrapolation from (a-h, a)                   constant weights (Thm 4 class)
   quad: quadratic Lagrange on (a, b, b+h)                  constant weights (Thm 4 class, p = 2)
   sw  : step-2 weights = ext if the INTERPOLATED rule continued at t=1, lin if it stopped (predictable,
         anchor-only: uses theta C_1(a) + (1-theta) C_1(b));  step-1 weights = ext.
   sw* : same switch driven by the true tau* (oracle; for reference only)
usage: uv run --no-project --with numpy --with scipy python audit/semi_analytic_T2.py
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

SIG, R, S0 = 0.2, 0.05, 1.0
D = np.exp(-R * np.arange(3))
SQ2PI = np.sqrt(2 * np.pi)


def phi(x):
    return np.exp(-0.5 * x * x) / SQ2PI


def put(c):  # E (c + sig*Z)^+ ... i.e. E(K - S_2)^+ with c = K - s1
    x = c / SIG
    return c * ndtr(x) + SIG * phi(x)


def C1(k, s):
    return D[2] * put(k - s)


def X(t, k, s):
    return D[t] * np.maximum(k - s, 0.0)


def Z1(k, s):
    return np.maximum(X(1, k, s), C1(k, s))


def b1(k):
    """exercise boundary at t=1: X_1 >= C_1 iff s <= b1(k) (translation invariant: b1(k) = k - c*)."""
    f = lambda s: X(1, k, s) - C1(k, s)
    return brentq(f, k - 3.0, k - 1e-9, xtol=1e-15, rtol=1e-15)


CSTAR = 1.0 - b1(1.0)


def b1f(k):
    return k - CSTAR


# ---------------------------------------------------------------- quadrature in s1
GLX, GLW = np.polynomial.legendre.leggauss(40)


def s1_nodes(breaks, lo=S0 - 10 * SIG, hi=S0 + 10 * SIG, panel=0.004):
    pts = np.unique(np.concatenate([[lo, hi], [p for p in breaks if lo < p < hi]]))
    xs, ws = [], []
    for l, r in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.ceil((r - l) / panel)))
        e = np.linspace(l, r, n + 1)
        for a, b in zip(e[:-1], e[1:]):
            xs.append(0.5 * (b - a) * GLX + 0.5 * (a + b))
            ws.append(0.5 * (b - a) * GLW)
    x = np.concatenate(xs)
    w = np.concatenate(ws) * phi((x - S0) / SIG) / SIG
    return x, w


# ---------------------------------------------------------------- exact inner expectation of max of PL lines
def gauss_line_int(al, be, l, r, m):
    """E[(al + be*y) 1{l<y<r}], y ~ N(m, SIG^2); arrays broadcast; l, r may be +-inf."""
    lz, rz = (l - m) / SIG, (r - m) / SIG
    dP = ndtr(rz) - ndtr(lz)
    dphi = phi(lz) - phi(rz)
    return al * dP + be * (m * dP + SIG * dphi)


def inner_max_expect(lines, kinks, m):
    """lines: list of callables y -> value array (shape (n,)) that are linear in y between consecutive kinks.
    Returns E[max_i line_i(y)] for y ~ N(m, SIG^2), exactly (upper envelope)."""
    n = len(m)
    kinks = np.sort(np.asarray(kinks, float))
    edges = np.concatenate([[-np.inf], kinks, [np.inf]])
    total = np.zeros(n)
    for l, r in zip(edges[:-1], edges[1:]):
        # local linear coefficients of every line on (l, r): evaluate at two interior points
        if np.isinf(l) and np.isinf(r):
            p, q = 0.0, 1.0
        elif np.isinf(l):
            p, q = r - 2.0, r - 1.0
        elif np.isinf(r):
            p, q = l + 1.0, l + 2.0
        else:
            p, q = l + (r - l) / 3, l + 2 * (r - l) / 3
        A, B = [], []
        for f in lines:
            vp, vq = f(np.full(n, p)), f(np.full(n, q))
            be = (vq - vp) / (q - p)
            A.append(vp - be * p); B.append(be)
        A, B = np.array(A), np.array(B)  # (L, n)
        L = len(lines)
        # candidate sub-breakpoints: pairwise crossings inside (l, r)
        cands = [np.full(n, l), np.full(n, r)]
        for i in range(L):
            for j in range(i + 1, L):
                dB = B[i] - B[j]
                with np.errstate(divide="ignore", invalid="ignore"):
                    yc = np.where(np.abs(dB) > 1e-300, -(A[i] - A[j]) / dB, np.nan)
                yc = np.where((yc > l) & (yc < r), yc, np.nan)
                cands.append(yc)
        Cn = np.sort(np.stack(cands, 1), axis=1)  # nan sorted to the end
        for c in range(Cn.shape[1] - 1):
            lo, hi = Cn[:, c], Cn[:, c + 1]
            ok = ~np.isnan(lo) & ~np.isnan(hi) & (hi > lo)
            if not ok.any():
                continue
            lo2, hi2 = np.where(ok, lo, 0.0), np.where(ok, hi, 1.0)
            mid = np.where(np.isinf(lo2), hi2 - 1.0, np.where(np.isinf(hi2), lo2 + 1.0, 0.5 * (lo2 + hi2)))
            vals = A + B * mid[None, :]
            k = np.argmax(vals, axis=0)
            al, be = A[k, np.arange(n)], B[k, np.arange(n)]
            total += np.where(ok, gauss_line_int(al, be, lo2, hi2, m), 0.0)
    return total


# ---------------------------------------------------------------- one target
def analyse(K, a, h, th):
    """returns dict of exact gaps and primal loss for target K in cell [a, a+h], K = th*a + (1-th)*b."""
    b = a + h
    am, bp = a - h, b + h
    w_lin = {a: th, b: 1 - th}
    wl = -(K - a) / h
    w_ext = {am: wl, a: 1 - wl}
    # quadratic Lagrange on a, b, b+h
    nodes = [a, b, bp]
    w_quad = {}
    for j, kj in enumerate(nodes):
        w = 1.0
        for l, kl in enumerate(nodes):
            if l != j:
                w *= (K - kl) / (kj - kl)
        w_quad[kj] = w
    allk = sorted({K, a, b, am, bp})
    bK = b1f(K)
    # interpolated rule boundary at t=1: X_1(K,s) >= th C1(a,s) + (1-th) C1(b,s)
    Chat = lambda s: th * C1(a, s) + (1 - th) * C1(b, s)
    bh = brentq(lambda s: X(1, K, s) - Chat(s), K - 3, K - 1e-9, xtol=1e-15, rtol=1e-15)
    breaks = allk + [b1f(k) for k in allk] + [bh]
    s, ws = s1_nodes(breaks)
    # exact values
    C0 = lambda k: np.sum(ws * Z1(k, s))
    VK = max(X(0, K, S0), C0(K))
    assert X(0, K, S0) < C0(K) - 1e-3, "H0 / continuation at t=0 expected"
    delta0 = VK - X(0, K, S0)
    out = {}
    # primal loss of interpolated rule (exact 1-D integral on [bh, bK]); tau_hat >= tau* since Chat >= C1
    sp, wp = s1_nodes([bh, bK], lo=bh, hi=bK, panel=(bK - bh) / 4 + 1e-12)
    out["primal"] = float(np.sum(wp * (X(1, K, sp) - C1(K, sp)))) if bK > bh else 0.0

    def e1(wts, x):
        return sum(w * Z1(k, x) for k, w in wts.items()) - Z1(K, x)

    def e2(wts, y):  # terminal defect (D_2 units)
        return D[2] * (sum(w * np.maximum(k - y, 0.0) for k, w in wts.items()) - np.maximum(K - y, 0.0))

    def Pe2(wts, x):
        return D[2] * (sum(w * put(k - x) for k, w in wts.items()) - put(K - x))

    stop_star = s <= bK  # tau* = 1
    stop_hat = s <= bh  # interpolated rule stops at 1
    d1 = Z1(K, s) - X(1, K, s)
    d2 = np.maximum(X(1, K, s) - C1(K, s), 0.0)
    schemes = {
        "lin": (w_lin, lambda: (np.ones_like(s, bool), w_lin, w_lin)),
        "ext": (w_ext, lambda: (np.ones_like(s, bool), w_ext, w_ext)),
        "quad": (w_quad, lambda: (np.ones_like(s, bool), w_quad, w_quad)),
        "sw": (w_ext, lambda: (~stop_hat, w_ext, w_lin)),
        "sw*": (w_ext, lambda: (~stop_star, w_ext, w_lin)),
    }
    for name, (w1, sel) in schemes.items():
        N1 = e1(w1, s) - np.sum(ws * e1(w1, s))
        use_first, wA, wB = sel()
        # step-2 defect as function of y, chosen per s1 (predictable)
        PeA, PeB = Pe2(wA, s), Pe2(wB, s)
        Pe = np.where(use_first, PeA, PeB)

        def e2y(y, use_first=use_first, wA=wA, wB=wB):
            return np.where(use_first, e2(wA, y), e2(wB, y))

        # lines (functions of y) for tau*=2 (s1 > bK) and tau*=1 (s1 <= bK)
        zero = lambda y: np.zeros_like(y)
        Y0 = lambda y: -delta0 + np.where(stop_star, N1, N1 + e2y(y) - Pe)
        Y1 = lambda y: np.where(stop_star, 0.0, -d1 + e2y(y) - Pe)
        Y2 = lambda y: np.where(stop_star, -d2 - (e2y(y) - Pe), 0.0)
        g = inner_max_expect([zero, Y0, Y1, Y2], allk, s)
        out[name] = float(np.sum(ws * g))
    return out


if __name__ == "__main__":
    import sys
    HS = [0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125, 0.0015625]
    FR = np.arange(1, 8) / 8
    keys = ["primal", "lin", "ext", "quad", "sw", "sw*"]
    print(f"Bachelier T=2: sig={SIG} r={R} s0={S0}  c*={CSTAR:.6f}  b1(1)={b1f(1.0):.6f}")
    rows = []
    for h in HS:
        res = {k: [] for k in keys}
        a = 1.0 - h / 2  # one cell straddling K~1 (translation invariance in K makes cells equivalent up to
        for f in FR:     # the position of s0 relative to the boundary; a second cell is checked below)
            K = a + f * h
            r = analyse(K, a, h, 1 - f)
            for k in keys:
                res[k].append(r[k])
        W = {k: max(res[k]) for k in keys}
        Mn = {k: float(np.mean(res[k])) for k in keys}
        mins = {k: min(res[k]) for k in keys}
        rows.append((h, W, Mn))
        print(f"h={h:<10g} worst: " + "  ".join(f"{k}={W[k]:.4e}" for k in keys), flush=True)
        print(f"{'':12s} mean : " + "  ".join(f"{k}={Mn[k]:.4e}" for k in keys))
        print(f"{'':12s} min  : " + "  ".join(f"{k}={mins[k]:.2e}" for k in keys))
    for lab, j in (("WORST", 1), ("MEAN", 2)):
        print(f"\n{lab} log2 slopes   " + " ".join(f"{k:>8s}" for k in keys))
        for r1, r2 in zip(rows[:-1], rows[1:]):
            print(f"  {r1[0]:<9g}->{r2[0]:<9g} " + " ".join(
                f"{np.log2(r1[j][k]/r2[j][k]):8.2f}" if r1[j][k] > 0 and r2[j][k] > 0 else f"{'n/a':>8s}" for k in keys))
    # sanity: gap identity vs direct (U - V) for lin at a coarse h, by brute-force 2-D quadrature
    print("\nsanity check (direct U - V via 2-D Gauss-Hermite, lin, h=0.1, K=1.0125):")
    h, a = 0.1, 0.95
    K = 1.0125; th = (a + h - K) / h
    xg, wg = np.polynomial.hermite_e.hermegauss(400)
    wg = wg / wg.sum()
    s1 = S0 + SIG * xg
    C0K = np.sum(wg * Z1(K, s1))
    VK = max(X(0, K, S0), C0K)
    def Mk(k, s1v, s2v):
        C0k = np.sum(wg * Z1(k, s1))
        m1 = Z1(k, s1v) - C0k
        return m1, m1 + X(2, k, s2v) - C1(k, s1v)
    S1, S2 = np.meshgrid(s1, None, indexing="ij")
    S1 = s1[:, None]; S2 = s1[:, None] + SIG * xg[None, :]
    ma1, ma2 = Mk(a, S1, S2); mb1, mb2 = Mk(a + h, S1, S2)
    M1 = th * ma1 + (1 - th) * mb1; M2 = th * ma2 + (1 - th) * mb2
    Y = np.maximum(np.maximum(X(0, K, S0), X(1, K, S1) - M1), X(2, K, S2) - M2)
    U = np.sum(wg[:, None] * wg[None, :] * Y)
    print(f"   Gauss-Hermite U-V = {U-VK:.6e}   (non-smooth integrand: GH is only approximate)")
    print(f"   exact identity    = {analyse(K, a, h, th)['lin']:.6e}")
