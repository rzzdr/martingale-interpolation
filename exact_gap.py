"""Exact (quadrature-precision) duality gaps for interpolated anchor martingales.

Round-4 verification code, written independently of oracle/ and audit/. It uses no lattice and no Monte
Carlo. Every model here has exactly one random date at which the anchor-martingale defect is
nonzero (date 2). By the gap identity (manuscript Lemma 3.2), for any martingale N with N_0 = 0, the gap is

    U(M* + N) - V = E max_t (N_{tau*} - N_t - delta_t)^+ .

If the target continues at date 0 with slack delta_0 > sup|N| (checked numerically and reported as
`t0ok`), this reduces to

    gap = E[ 1{F_1 > 0} (DN_2 - F_1)^+  +  1{F_1 <= 0} (-DN_2 + F_1)^+ ],
    F_1 = C_1(K, S_1) - X_1(K, S_1),
    DN_2 = J (e_w(kappa_2(S_2)) - E[e_w(kappa_2(S_2)) | S_1]).

Here e_w(kappa) = sum_j w_j h(kappa, k_j) - h(kappa, K) is the (generalised) Peano kernel, h is the
model's hinge, and kappa_2 is the kink location of Z_2(., y) in the parameter.

Models:
  bach  : two-period Bachelier Bermudan put; S_{t+1} = S_t + sig*Z; X_t = D_t (K - S)^+; dates 0, 1, 2.
          Z_2 = X_2: the kink at date 2 is the payoff kink, kappa_2 = S_2, hinge h(k, lam) = (lam - k)^+.
  sprt  : Bayesian sequential test, dates 0..3. Y ~ N(+mu,1) under H1 and N(-mu,1) under H0; state = posterior
          log-odds; reward X_t = -min(a pi, b(1 - pi)) - c0*lam*t (affine in lam). Z_3 = X_3 and C_2 are affine
          in lam, so N_3 = 0. The kink at date 2 is the free-boundary kink: kappa_2(pi) = G(pi)/c0, with
          G = R0 - R1 and hinge (kappa - lam)^+.
  bach_alpha : bach, with the date-1 law of S_1 replaced by a density proportional to |s - b_1(K0)|^(alpha-1) * phi,
          giving margin exponent alpha at the target K0 (test of the alpha-dependence of the rates).
  gbm   : two-period Bermudan put under GBM (round 5); integration in log S; kappa_2 = S_2.
  bach_lattice: bach, with lattice (atomic) innovations at both dates. (KD) fails below the atom scale.

Weight rules ("methods"), cell [a, b] with h = b - a and K = theta a + (1 - theta) b:
  lin    W+   fixed linear interpolation (affine-exact, nonnegative Peano kernel)
  neg    W-   fixed, W+ - theta(1-theta)(D2_a + D2_b) on {a-h, a, b, b+h} (affine-exact, kernel <= 0)
  cubic       fixed cubic Lagrange on {a-h, a, b, b+h} (sign-changing kernel)
  near        nearest anchor (frozen; not affine-exact)
  sgn         predictable: W+ if the interpolated rule tau_hat has stopped at date 1, else W-
  sgo         same switch driven by the true tau* (oracle reference, not implementable)

Usage: uv run --no-project --with numpy --with scipy python exact_gap.py <model> [out.txt]
"""
import sys
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import ndtr, expit, logit

GLX, GLW = leggauss(24)
SQ2PI = np.sqrt(2 * np.pi)


def npdf(x):
    return np.exp(-0.5 * x * x) / SQ2PI


# ----------------------------------------------------------------------------------------------
# stencils
def stencil(method, a, h, theta):
    b = a + h
    t = theta
    q = t * (1 - t)
    if method in ("lin",):
        return np.array([a, b]), np.array([t, 1 - t])
    if method in ("neg",):
        return np.array([a - h, a, b, b + h]), np.array([-q, t + q, (1 - t) + q, -q])
    if method == "cubic":
        K = t * a + (1 - t) * b
        nodes = np.array([a - h, a, b, b + h])
        w = np.ones(4)
        for i in range(4):
            for j in range(4):
                if i != j:
                    w[i] *= (K - nodes[j]) / (nodes[i] - nodes[j])
        return nodes, w
    if method == "near":
        return (np.array([a]), np.array([1.0])) if t >= 0.5 else (np.array([b]), np.array([1.0]))
    raise ValueError(method)


def kernel_pieces(nodes, w, K, hinge):
    """e(kappa) = sum_j w_j hinge(kappa, k_j) - hinge(kappa, K) is piecewise linear. Return the sorted knots
    and (slope, intercept) on each of the len(knots)+1 pieces."""
    lam = np.concatenate([nodes, [K]])
    cf = np.concatenate([w, [-1.0]])
    knots = np.unique(lam)
    # evaluate at representative points of each piece
    reps = np.concatenate([[knots[0] - 1.0], 0.5 * (knots[1:] + knots[:-1]), [knots[-1] + 1.0]])
    ev = lambda k: sum(c * hinge(k, l) for c, l in zip(cf, lam))
    # exact slopes: hinge (lam - k)^+ has d/dk = -1{k < lam}; hinge (k - lam)^+ has d/dk = 1{k > lam}
    probe = hinge(np.array([0.0]), np.array([1.0]))[0]  # >0 iff hinge is (lam - k)^+
    if probe > 0:
        slope = sum(c * (-(reps < l).astype(float)) for c, l in zip(cf, lam))
    else:
        slope = sum(c * (reps > l).astype(float) for c, l in zip(cf, lam))
    icpt = ev(reps) - slope * reps
    return knots, slope, icpt


def e_eval(kappa, knots, slope, icpt):
    idx = np.searchsorted(knots, kappa, side="right")
    return slope[idx] * kappa + icpt[idx]


# ----------------------------------------------------------------------------------------------
# generic panel quadrature over a 1-D variable with per-row breakpoints
def panel_quad(breaks, f, nsub=1):
    """breaks: (R, B) sorted per row. Integrate f(x) (vectorised, returns (R, B-1, n) for x of the same shape)
    over each row's [breaks[0], breaks[-1]] by Gauss-Legendre on every panel, with nsub subpanels each."""
    lo, hi = breaks[:, :-1], breaks[:, 1:]
    if nsub > 1:
        s = np.linspace(0, 1, nsub + 1)
        lo2 = lo[..., None] + (hi - lo)[..., None] * s[:-1]
        hi2 = lo[..., None] + (hi - lo)[..., None] * s[1:]
        lo, hi = lo2.reshape(lo.shape[0], -1), hi2.reshape(hi.shape[0], -1)
    half = 0.5 * (hi - lo)
    x = (lo + half)[..., None] + half[..., None] * GLX
    val = f(x)
    return np.sum(val * GLW * half[..., None], axis=(1, 2))


# ----------------------------------------------------------------------------------------------
class Bachelier:
    name = "bach"

    def __init__(self, sig=0.2, r=0.05, s0=1.0, alpha=None, K0=None, lattice=None):
        self.sig, self.r, self.s0 = sig, r, s0
        self.D = np.exp(-r * np.arange(3))
        self.J = self.D[2]
        self.alpha, self.K0 = alpha, K0
        self.lattice = lattice  # number of lattice points per unit sd (atoms) or None
        # boundary offset c*: X_1 = C_1 at s = K - c*
        self.cstar = brentq(lambda c: self.D[1] * c - self.D[2] * self._put(c), 1e-9, 3.0, xtol=1e-16, rtol=1e-15)

    def _put(self, c):
        x = c / self.sig
        return c * ndtr(x) + self.sig * npdf(x)

    @staticmethod
    def hinge(k, lam):
        return np.maximum(lam - k, 0.0)

    def F1(self, lam, s):
        return self.D[2] * self._put(lam - s) - self.D[1] * np.maximum(lam - s, 0.0)

    def X0(self, K):
        return max(K - self.s0, 0.0)

    def Z1(self, lam, s):
        return np.maximum(self.D[1] * np.maximum(lam - s, 0.0), self.D[2] * self._put(lam - s))

    def kinks1(self, lams):
        return np.asarray(lams, dtype=float)  # X_1(lam, s) kinks at s = lam

    def boundary1(self, lam):
        return np.array([lam - self.cstar])

    # inner law of kappa_2 = S_2 given S_1 = s : N(s, sig^2)
    def inner_breaks_from_kappa(self, kap_levels, s):
        return kap_levels  # identity map

    def inner_range(self, s):
        return s - 12 * self.sig, s + 12 * self.sig

    def inner_density_kappa(self, x, s):
        return npdf((x - s[:, None, None]) / self.sig) / self.sig

    def kappa_of(self, x):
        return x

    # outer law of S_1
    def outer_nodes(self, extra_breaks):
        s0, sig = self.s0, self.sig
        if self.alpha is not None:
            return self._outer_alpha(extra_breaks)
        br = np.unique(np.concatenate([np.linspace(s0 - 12 * sig, s0 + 12 * sig, 241), extra_breaks]))
        br = br[(br >= s0 - 12 * sig) & (br <= s0 + 12 * sig)]
        lo, hi = br[:-1], br[1:]
        half = 0.5 * (hi - lo)
        x = ((lo + half)[:, None] + half[:, None] * GLX).ravel()
        wq = (half[:, None] * GLW).ravel()
        return x, wq * npdf((x - s0) / sig) / sig

    def _outer_alpha(self, extra_breaks):
        """density prop. to |s - sb|^(alpha-1) phi((s - s0)/sig): substitution s = sb +- u^(1/alpha) near sb."""
        a, s0, sig = self.alpha, self.s0, self.sig
        sb = self.K0 - self.cstar
        L = 12 * sig
        nodes, wts = [], []
        for side in (-1.0, 1.0):
            # u in [0, L^alpha]; s = sb + side * u^(1/alpha); ds |s-sb|^(a-1) = du / a
            ub = np.unique(np.concatenate([np.linspace(0, L**a, 801), (np.abs(extra_breaks - sb) ** a)[np.sign(extra_breaks - sb) == side]]))
            ub = ub[(ub >= 0) & (ub <= L**a)]
            # geometric refinement near u = 0
            ub = np.unique(np.concatenate([ub, (L**a) * 2.0 ** (-np.arange(1, 60))]))
            lo, hi = ub[:-1], ub[1:]
            half = 0.5 * (hi - lo)
            u = ((lo + half)[:, None] + half[:, None] * GLX).ravel()
            wu = (half[:, None] * GLW).ravel() / a
            s = sb + side * u ** (1.0 / a)
            nodes.append(s)
            wts.append(wu * npdf((s - s0) / sig) / sig)
        x, wq = np.concatenate(nodes), np.concatenate(wts)
        Z = np.sum(wq)
        return x, wq / Z


# ----------------------------------------------------------------------------------------------
class GBM:
    """Two-period Bermudan put under geometric Brownian motion (round 5 illustration of the GBM put theorem).
    S_{t+1} = S_t xi, log xi ~ N(m1, s1^2), m1 = (r - q - sig^2/2) dt, s1 = sig sqrt(dt); D_t = exp(-r dt t);
    X_t = D_t (K - S_t)^+. Z_2 = X_2, so kappa_2 = S_2 with hinge (lam - k)^+ and J = D_2.
    Integration variable (inner and outer) is log S."""
    name = "gbm"

    def __init__(self, sig=0.3, r=0.05, q=0.0, dt=1.0, s0=1.0):
        self.sig, self.r, self.q, self.dt, self.s0 = sig, r, q, dt, s0
        self.m1 = (r - q - 0.5 * sig * sig) * dt
        self.s1 = sig * np.sqrt(dt)
        self.D = np.exp(-r * dt * np.arange(3))
        self.J = self.D[2]
        # F1(lam, s) = lam F1(1, s/lam): boundary b_1(lam) = c* lam, c* in (0, 1) (needs r > 0)
        self.cstar = brentq(lambda c: self.F1(1.0, np.array([c]))[0], 1e-12, 1.0 - 1e-15, xtol=1e-16, rtol=1e-15)

    def _put(self, lam, s):
        """E[(lam - s xi)^+]."""
        s = np.asarray(s, dtype=float)
        with np.errstate(divide="ignore"):
            d2 = (np.log(s / lam) + self.m1) / self.s1
        d1 = d2 + self.s1
        return lam * ndtr(-d2) - s * np.exp(self.m1 + 0.5 * self.s1 ** 2) * ndtr(-d1)

    @staticmethod
    def hinge(k, lam):
        return np.maximum(lam - k, 0.0)

    def F1(self, lam, s):
        return self.D[2] * self._put(lam, s) - self.D[1] * np.maximum(lam - s, 0.0)

    def X0(self, K):
        return max(K - self.s0, 0.0)

    def Z1(self, lam, s):
        return np.maximum(self.D[1] * np.maximum(lam - s, 0.0), self.D[2] * self._put(lam, s))

    def kinks1(self, lams):
        return np.asarray(lams, dtype=float)

    def boundary1(self, lam):
        return np.array([self.cstar * lam])

    # inner variable x = log S_2 given S_1 = s: N(log s + m1, s1^2); kappa_2 = exp(x)
    def inner_breaks_from_kappa(self, kap_levels, s):
        return np.log(np.maximum(kap_levels, 1e-300))

    def inner_range(self, s):
        c = np.log(s) + self.m1
        return c - 12 * self.s1, c + 12 * self.s1

    def inner_density_kappa(self, x, s):
        c = np.log(s)[:, None, None] + self.m1
        return npdf((x - c) / self.s1) / self.s1

    def kappa_of(self, x):
        return np.exp(x)

    # outer law of S_1: log S_1 ~ N(log s0 + m1, s1^2); returns nodes in S and weights
    def outer_nodes(self, extra_breaks):
        c = np.log(self.s0) + self.m1
        lo_, hi_ = c - 12 * self.s1, c + 12 * self.s1
        eb = np.asarray(extra_breaks, dtype=float)
        eb = np.log(eb[eb > 0])
        br = np.unique(np.concatenate([np.linspace(lo_, hi_, 241), eb]))
        br = br[(br >= lo_) & (br <= hi_)]
        lo, hi = br[:-1], br[1:]
        half = 0.5 * (hi - lo)
        u = ((lo + half)[:, None] + half[:, None] * GLX).ravel()
        wq = (half[:, None] * GLW).ravel()
        return np.exp(u), wq * npdf((u - c) / self.s1) / self.s1


class SPRT:
    name = "sprt"

    def __init__(self, mu=0.3, a=1.0, b=1.0, c0=0.05, pi0=0.5):
        self.mu, self.a, self.b, self.c0 = mu, a, b, c0
        self.l0 = logit(pi0)
        self.pid = b / (a + b)
        self.ld = logit(self.pid)
        self.J = c0
        self.Gmax = self.G(np.array([self.pid]))[0]

    def R0(self, p):
        return np.minimum(self.a * p, self.b * (1 - p))

    def R1(self, p):
        p = np.clip(p, 1e-300, 1 - 1e-16)
        ys = np.log(self.b * (1 - p) / (self.a * p)) / (2 * self.mu)
        return self.a * p * ndtr(ys - self.mu) + self.b * (1 - p) * ndtr(-ys - self.mu)

    def G(self, p):
        return self.R0(p) - self.R1(p)

    @staticmethod
    def hinge(k, lam):
        return np.maximum(k - lam, 0.0)

    def kappa_of(self, l):
        return self.G(expit(l)) / self.c0

    def Ginv_l(self, level):
        """log-odds roots of G(pi) = level on the two monotone branches. Returns (R, 2) array; clipped to range."""
        level = np.atleast_1d(level)
        out = np.empty(level.shape + (2,))
        for k, (lo0, hi0) in enumerate(((-60.0, self.ld), (self.ld, 60.0))):
            lo = np.full(level.shape, lo0)
            hi = np.full(level.shape, hi0)
            inc = k == 0
            for _ in range(56):
                mid = 0.5 * (lo + hi)
                g = self.G(expit(mid))
                go_right = (g < level) if inc else (g > level)
                lo = np.where(go_right, mid, lo)
                hi = np.where(go_right, hi, mid)
            r = 0.5 * (lo + hi)
            r = np.where(level >= self.Gmax, self.ld, r)
            out[..., k] = r
        return out

    def inner_breaks_from_kappa(self, kap_levels, s):
        """kap_levels: (R, m) -> l-breaks (R, 2m + 1)"""
        R, m = kap_levels.shape
        lb = self.Ginv_l((kap_levels * self.c0).ravel()).reshape(R, 2 * m)
        return np.concatenate([lb, np.full((R, 1), self.ld)], axis=1)

    def inner_range(self, s):
        sp = 2 * self.mu
        return s - sp * (self.mu + 11), s + sp * (self.mu + 11)

    def _trans_density(self, l2, l1):
        p = expit(l1)
        y = (l2 - l1) / (2 * self.mu)
        return (p * npdf(y - self.mu) + (1 - p) * npdf(y + self.mu)) / (2 * self.mu)

    def inner_density_kappa(self, x, s):
        return self._trans_density(x, s[:, None, None])

    def F1(self, lam, s):
        """C_1 - X_1 at (lam, l1) for arrays lam (scalar) and s = l1 (vector)."""
        s = np.atleast_1d(s)
        p = expit(s)
        Eh = inner_expect(self, s, lambda kap, sl: np.maximum(kap - lam, 0.0), np.array([lam]))
        return self.R0(p) - self.R1(p) - self.c0 * lam + self.c0 * Eh

    def X0(self, lam):
        return -self.R0(expit(self.l0))

    def Z1(self, lam, s):
        return -self.R0(expit(s)) - self.c0 * lam + np.maximum(self.F1(lam, s), 0.0)

    def kinks1(self, lams):
        return np.array([self.ld])

    def boundary1(self, lam):
        grid = np.linspace(self.l0 - 8, self.l0 + 8, 1601)
        f = self.F1(lam, grid)
        idx = np.nonzero(np.sign(f[1:]) != np.sign(f[:-1]))[0]
        return np.array([brentq(lambda x: self.F1(lam, np.array([x]))[0], grid[i], grid[i + 1], xtol=1e-15) for i in idx])

    def outer_nodes(self, extra_breaks):
        sp = 2 * self.mu
        lo_, hi_ = self.l0 - sp * (self.mu + 11), self.l0 + sp * (self.mu + 11)
        br = np.unique(np.concatenate([np.linspace(lo_, hi_, 241), extra_breaks, [self.ld]]))
        br = br[(br >= lo_) & (br <= hi_)]
        lo, hi = br[:-1], br[1:]
        half = 0.5 * (hi - lo)
        x = ((lo + half)[:, None] + half[:, None] * GLX).ravel()
        wq = (half[:, None] * GLW).ravel()
        return x, wq * self._trans_density(x, self.l0)


def inner_expect(model, s, func_of_kappa, kappa_breaks, nsub=4):
    """E[ func(kappa_2(S_2)) | S_1 = s ] for each s. kappa_breaks: (m,) or (R, m) kappa-levels where func kinks."""
    s = np.atleast_1d(s)
    R = s.size
    kb = np.broadcast_to(np.atleast_2d(kappa_breaks), (R, np.atleast_2d(kappa_breaks).shape[-1]))
    lo, hi = model.inner_range(s)
    xb = model.inner_breaks_from_kappa(kb, s)
    xb = np.clip(xb, lo[:, None], hi[:, None])
    br = np.sort(np.concatenate([lo[:, None], xb, hi[:, None]], axis=1), axis=1)

    out = np.empty(R)
    CH = 300  # row chunks keep memory below ~200 MB per process
    for i0 in range(0, R, CH):
        sl = slice(i0, min(R, i0 + CH))

        def f(x, sl=sl):
            return func_of_kappa(model.kappa_of(x), sl) * model.inner_density_kappa(x, s[sl])

        out[sl] = panel_quad(br[sl], f, nsub=nsub)
    return out


# ----------------------------------------------------------------------------------------------
def gap(model, K, a, h, method, eta=0.0, eta_sign=-1.0, nsub=4):
    """Exact gap U - V for the target K in the cell [a, a+h] with the given weight rule.
    eta: additive error in the anchor continuation values used only by the switching rule (sgn)."""
    theta = (a + h - K) / h
    hinge = model.hinge
    switch = method in ("sgn", "sgo")
    if switch:
        stencils = {"+": stencil("lin", a, h, theta), "-": stencil("neg", a, h, theta)}
    else:
        stencils = {"f": stencil(method, a, h, theta)}
    pieces = {k: kernel_pieces(n, w, K, hinge) for k, (n, w) in stencils.items()}

    # outer breakpoints: target boundary, interpolated-rule boundary, plus geometric refinement
    bK = model.boundary1(K)
    ba, bb = model.boundary1(a), model.boundary1(b := a + h)
    refine = []
    for bnd in np.concatenate([bK, ba, bb]):
        offs = h * 2.0 ** np.arange(-8, 5)
        refine += list(bnd + offs) + list(bnd - offs)
    xs, ws = model.outer_nodes(np.array(refine + list(bK) + list(ba) + list(bb) + list(model.kinks1([K, a, b]))))
    F1K = model.F1(K, xs)
    cont = F1K > 0
    if switch:
        if method == "sgo":
            stopped1 = ~cont
        else:
            Fhat = theta * model.F1(a, xs) + (1 - theta) * model.F1(b, xs) + eta_sign * eta
            stopped1 = Fhat <= 0
    total = np.zeros_like(xs)
    for key, (knots, sl, ic) in pieces.items():
        if switch:
            rows = stopped1 if key == "+" else ~stopped1
        else:
            rows = np.ones_like(xs, dtype=bool)
        if not rows.any():
            continue
        s = xs[rows]
        m = inner_expect(model, s, lambda kap, rs: e_eval(kap, knots, sl, ic), knots, nsub=nsub)
        ell = np.abs(F1K[rows])
        sg = np.where(cont[rows], 1.0, -1.0)
        J = model.J
        # roots in kappa of sg*J*(e(kappa) - m) = ell on every linear piece
        nP = len(sl)
        rts = []
        edges = np.concatenate([[-np.inf], knots, [np.inf]])
        for p in range(nP):
            with np.errstate(divide="ignore", invalid="ignore"):
                kr = (sg * ell / J + m - ic[p]) / sl[p] if sl[p] != 0 else np.full_like(s, np.nan)
            ok = (kr > edges[p]) & (kr < edges[p + 1])
            rts.append(np.where(ok, kr, knots[0]))
        kb = np.concatenate([np.broadcast_to(knots, (s.size, knots.size)), np.stack(rts, axis=1)], axis=1)

        def integrand(kap, rs, m=m, ell=ell, sg=sg):
            ev = e_eval(kap, knots, sl, ic)
            return np.maximum(sg[rs, None, None] * J * (ev - m[rs, None, None]) - ell[rs, None, None], 0.0)

        total[rows] = inner_expect(model, s, integrand, kb, nsub=nsub)
    g = np.sum(ws * total)
    # t = 0 check: sup|N_{tau*}| <= sup|N_1| + sup|DN_2| < delta_0 makes the t = 0 term of the gap identity vanish.
    n1, w1 = stencils["-"] if switch else stencils["f"]  # date-1 weights (sgn: tau_hat >= 1, so W-)
    g1 = sum(wj * model.Z1(kj, xs) for kj, wj in zip(n1, w1)) - model.Z1(K, xs)
    N1 = g1 - np.sum(ws * g1)
    supe = 0.0
    for key, (knots, sl, ic) in pieces.items():
        pts = np.concatenate([knots, [knots[0] - 1.0, knots[-1] + 1.0]])
        supe = max(supe, np.max(np.abs(e_eval(pts, knots, sl, ic))))
    supN = np.max(np.abs(N1)) + 2 * model.J * supe
    return g, supN


def delta0(model, K):
    """delta_0 = C_0 - X_0 at the target (needs E Z_1 = E[X_1 + F_1^+])."""
    bK = model.boundary1(K)
    xs, ws = model.outer_nodes(bK)
    F = model.F1(K, xs)
    if isinstance(model, (Bachelier, GBM)):
        X1 = model.D[1] * np.maximum(K - xs, 0.0)
    else:
        X1 = -model.R0(expit(xs)) - model.c0 * K
    C0 = np.sum(ws * (X1 + np.maximum(F, 0.0)))
    return C0 - model.X0(K)


_MODEL = None


def _task(args):
    K0, h, meth, th = args
    a = K0 - (1 - th) * h  # K0 = th*a + (1-th)*b
    return gap(_MODEL, K0, a, h, meth)


def run(model, K0, hs, thetas, methods, out, procs=int(__import__("os").environ.get("PROCS", "8"))):
    global _MODEL
    _MODEL = model
    print(f"# model={model.name} K0={K0} thetas={list(thetas)}", file=out, flush=True)
    d0 = delta0(model, K0)
    print(f"# delta_0(K0) = {d0:.6e}   (t=0 term vanishes when sup|N| < delta_0)", file=out, flush=True)
    import multiprocessing as mp
    tasks = [(K0, h, meth, th) for h in hs for meth in methods for th in thetas]
    with mp.get_context("fork").Pool(procs) as pool:
        outs = pool.map(_task, tasks, chunksize=1)
    table = dict(zip(tasks, outs))
    res = {}
    for h in hs:
        for meth in methods:
            vals = [table[(K0, h, meth, th)][0] for th in thetas]
            supN = max(table[(K0, h, meth, th)][1] for th in thetas)
            res[(h, meth)] = np.array(vals)
            ok = supN < d0
            print(f"h={h:<10.6g} {meth:6s} worst={max(vals):.6e} mean={np.mean(vals):.6e} "
                  f"min={min(vals):.6e}  t0ok={ok}", file=out, flush=True)
    print("\n# log2 slopes of worst-case and mean gap (consecutive h halvings)", file=out)
    for meth in methods:
        ws = [res[(h, meth)].max() for h in hs]
        ms = [res[(h, meth)].mean() for h in hs]
        sw = [np.log2(ws[i] / ws[i + 1]) / np.log2(hs[i] / hs[i + 1]) for i in range(len(hs) - 1)]
        sm = [np.log2(ms[i] / ms[i + 1]) / np.log2(hs[i] / hs[i + 1]) for i in range(len(hs) - 1)]
        print(f"{meth:6s} worst: " + " ".join(f"{x:5.2f}" for x in sw), file=out)
        print(f"{meth:6s} mean : " + " ".join(f"{x:5.2f}" for x in sm), file=out, flush=True)
    return res


if __name__ == "__main__":
    which = sys.argv[1]
    out = open(sys.argv[2], "w") if len(sys.argv) > 2 else sys.stdout
    hs = 0.2 * 2.0 ** -np.arange(0, 8)
    thetas = np.array([0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9])
    meths = ["near", "lin", "neg", "cubic", "sgn", "sgo"]
    if which == "bach":
        run(Bachelier(), 1.0, hs, thetas, meths, out)
    elif which == "gbm":
        # GBM put, sig = 0.3, r = 0.05, q = 0, dt = 1, s0 = K0 = 1 (OTM at date 1 with prob. ~1/2)
        run(GBM(), 1.0, hs, thetas, meths, out)
    elif which == "gbm_q":
        # dividend-paying variant q = 0.03, sig = 0.2
        run(GBM(sig=0.2, r=0.05, q=0.03), 1.0, hs, thetas, ["lin", "neg", "sgn", "sgo"], out)
    elif which == "sprt":
        run(SPRT(), 1.0, hs, thetas, meths, out)
    elif which.startswith("bach_alpha"):
        al = float(which.split("=")[1])
        m = Bachelier(alpha=al, K0=1.0)
        run(m, 1.0, hs, np.array([0.25, 0.5, 0.75]), ["lin", "neg", "sgn"], out)
    else:
        raise SystemExit("unknown model")
