"""Experiment E9: multidimensional Monte Carlo, certified brackets over a strike range, d in {2,3,5,10}.

usage: uv run --no-project --with numpy python oracle/exp_md.py MODEL D [seed] [mode]
  MODEL: gbm  (multi-asset Black-Scholes max-call; STRIKE-HOMOGENEOUS, see below)
         eou  (exponential Ornstein-Uhlenbeck max-call; mean-reverting log prices; NOT homogeneous)
  mode : full (default) | quick

Strike homogeneity (gbm). With S_t = s0 * exp(...) multiplicative and independent of s0,
    (max_i S_i - K)^+ = K (max_i S_i/K - 1)^+   and   S/K is the same GBM started at s0/K,
so Z_t(K; s) = K Z_t(1; s/K) and V(K; s0) = K V(1; s0/K). Hence ONE solve of the K=1 problem on paths whose
initial state is dispersed over s0/K, K in the range, prices every strike (method HOM). Under eou the
mean-reversion level breaks the scaling (and translation) symmetry, so no such reduction exists.

All brackets are valid by construction (stopping rules + martingales in the filtration enlarged by inner
draws); MC error is handled by family-wise Bonferroni CIs [L - z se_L, U + z se_U]. There is no exact
reference in d >= 2; we report widths, point gaps U - L, and cross-method consistency (the intersection of
all methods' brackets must be non-empty at every strike).

Methods
  IND     per-strike LSM + per-strike Haugh-Kogan (HK) dual (inner simulation)
  COND    one strike-conditioned LSM (basis x {1,K-1,(K-1)^2}, K random per training path) + per-strike HK
  HOM     (gbm only) one K=1 LSM on dispersed initial states + per-strike HK via the scaling identity
  VAL     anchors; value-only: tangent / chord certificates
  DI-lin  anchors; interpolated rule; U from fixed linear interpolation of anchor HK martingales
  DI-sgn  anchors; same rule; U from PREDICTABLE sign-adapted weights (W+ after the interpolated rule has
          stopped, W- before; theory_general.md Thm G3)
  DI-HK   anchors; HK dual of max(X(K), C_hat) using the shared inner draws (I3)
  DI-HK8  anchors; DI-lin plus the localized residual correction estimated with only m=8 inner draws (Thm G4b)
"""
import sys
import time
from statistics import NormalDist

import numpy as np

MODEL = sys.argv[1] if len(sys.argv) > 1 else "eou"
D = int(sys.argv[2]) if len(sys.argv) > 2 else 2
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 11
MODE = sys.argv[4] if len(sys.argv) > 4 else "full"
rng = np.random.default_rng(SEED)

E = 9
if MODEL == "gbm":
    Tm, r, dv, sig = 3.0, 0.05, 0.10, 0.2
elif MODEL == "eou":
    Tm, r, kap, sig, mulog = 1.0, 0.05, 1.0, 0.3, 0.0
dt = Tm / E
disc = np.exp(-r * dt * np.arange(E + 1))
NTR = 40000 if MODE == "full" else 10000
NDU, NIN = (2000, 160) if MODE == "full" else (500, 64)
MRES = 8
Q = 21
LO, HI = 0.9, 1.1
KS = np.linspace(LO, HI, Q)
Z_BONF = NormalDist().inv_cdf(1 - 0.05 / (2 * Q))
s0 = np.ones(D)


def step(s, n_rep=None):
    """One exact transition. s: (..., D). Returns array with the same leading shape (or with an extra
    axis of size n_rep inserted before D)."""
    if n_rep is not None:
        s = np.repeat(s[..., None, :], n_rep, axis=-2)
    z = rng.standard_normal(s.shape)
    if MODEL == "gbm":
        return s * np.exp((r - dv - 0.5 * sig**2) * dt + sig * np.sqrt(dt) * z)
    x = np.log(s)
    a = np.exp(-kap * dt)
    sd = sig * np.sqrt((1 - a * a) / (2 * kap))
    return np.exp(mulog + (x - mulog) * a + sd * z)


def cond_mean(s):
    """E[S' | S = s] componentwise (control variate)."""
    if MODEL == "gbm":
        return s * np.exp((r - dv) * dt)
    a = np.exp(-kap * dt)
    var = sig**2 * (1 - a * a) / (2 * kap)
    return np.exp(mulog + (np.log(s) - mulog) * a + 0.5 * var)


def paths(n, start=None):
    P = np.empty((n, E + 1, D))
    P[:, 0] = s0 if start is None else start
    for m in range(1, E + 1):
        P[:, m] = step(P[:, m - 1])
    return P


def pay(K, s):
    return np.maximum(s.max(axis=-1) - K, 0.0)


KN = np.linspace(0.7, 1.7, 11)


def feats(s):
    """K-independent state features (sorted prices, quadratic terms, hinge features of the max)."""
    ss = -np.sort(-s, axis=-1)
    s1 = ss[..., 0]
    s2 = ss[..., 1] if D > 1 else np.zeros_like(s1)
    cols = [np.ones_like(s1), s1, s2, s1 * s1, s2 * s2, s1 * s2, s.sum(-1), (s * s).sum(-1)]
    cols += [np.maximum(s1 - k, 0.0) for k in KN]
    return np.stack(cols, axis=-1)


def basis(K, s):
    f = feats(s)
    p = pay(K, s)[..., None]
    return np.concatenate([f, p, p * p, p * f[..., 2:3]], axis=-1)


def basis_cond(K, s):
    """Strike-conditioned basis in MONEYNESS coordinates: K * basis(1, s/K) x {1, K-1, (K-1)^2}. Under gbm this
    contains the exact homogeneous form C_K(s) = K C_1(s/K); under eou it is the natural parametrization."""
    Kb = np.broadcast_to(np.asarray(K, float), s.shape[:-1])[..., None]
    b = Kb * basis(1.0, s / Kb)
    k = Kb - 1.0
    return np.concatenate([b, b * k, b * k * k], axis=-1)


class NNCond:
    """Strike-conditioned neural continuation model (torch, CPU): input (log sorted prices, K), backward
    LSM-style regression of realised cash flows, one MLP per date warm-started from the next date."""

    def __init__(self, width=64, epochs=40, bs=2048, lr=2e-3):
        import torch
        self.torch = torch
        torch.manual_seed(SEED)
        self.width, self.epochs, self.bs, self.lr = width, epochs, bs, lr
        self.nets = [None] * E

    def _inp(self, K, s):
        ss = -np.sort(-np.asarray(s, float), axis=-1)
        Kb = np.broadcast_to(np.asarray(K, float), ss.shape[:-1])[..., None]
        return np.concatenate([np.log(ss / Kb), Kb - 1.0], axis=-1).astype(np.float32)

    def fit(self, Kp, P):
        torch = self.torch
        X = disc[None, :] * pay(Kp[:, None], P)
        CF = X[:, E].copy()
        net = None
        for m in range(E - 1, 0, -1):
            inp = torch.from_numpy(self._inp(Kp, P[:, m]))
            tgt = torch.from_numpy((CF / Kp).astype(np.float32))[:, None]
            if net is None:
                net = torch.nn.Sequential(torch.nn.Linear(D + 1, self.width), torch.nn.SiLU(),
                                          torch.nn.Linear(self.width, self.width), torch.nn.SiLU(),
                                          torch.nn.Linear(self.width, 1))
            opt = torch.optim.Adam(net.parameters(), lr=self.lr)
            n = len(inp)
            for ep in range(self.epochs):
                perm = torch.randperm(n)
                for i in range(0, n, self.bs):
                    idx = perm[i:i + self.bs]
                    loss = ((net(inp[idx]) - tgt[idx]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            CNT["solves"] += 1
            self.nets[m] = [p.detach().clone() for p in net.parameters()]
            with torch.no_grad():
                C = Kp * np.maximum(net(inp).numpy()[:, 0], 0.0)
            st = (X[:, m] > 0) & (X[:, m] >= C)
            CF = np.where(st, X[:, m], CF)
        self.net = net
        return self

    def C(self, K, m, s):
        torch = self.torch
        for p, q in zip(self.net.parameters(), self.nets[m]):
            p.data.copy_(q)
        flat = s.reshape(-1, D)
        out = np.empty(len(flat))
        with torch.no_grad():
            for i in range(0, len(flat), 400000):
                out[i:i + 400000] = self.net(torch.from_numpy(self._inp(K, flat[i:i + 400000]))).numpy()[:, 0]
        return K * np.maximum(out, 0.0).reshape(s.shape[:-1])


class NNModel:
    def __init__(self, K, nn, c0):
        self.K, self.nn, self.c0 = K, nn, c0

    def C(self, m, s):
        if m == 0:
            return np.full(s.shape[:-1], self.c0)
        CNT["evals"] += int(np.prod(s.shape[:-1]))
        return self.nn.C(self.K, m, s)


CNT = dict(solves=0, evals=0)


class Model:
    def __init__(self, K, betas, c0, bf, scale=1.0):
        self.K, self.betas, self.c0, self.bf, self.scale = K, betas, c0, bf, scale

    def C(self, m, s):
        """continuation value (time-0 units). scale != 1 implements HOM: C_K(s) = K C_1(s/K)."""
        if m == 0:
            return np.full(s.shape[:-1], self.c0)
        CNT["evals"] += int(np.prod(s.shape[:-1]))
        flat = s.reshape(-1, D)
        out = np.empty(len(flat))
        for i in range(0, len(flat), 200000):
            blk = flat[i:i + 200000] / self.scale
            out[i:i + 200000] = self.scale * (self.bf(self.K if self.scale == 1.0 else 1.0, blk) @ self.betas[m])
        return np.maximum(out, 0.0).reshape(s.shape[:-1])  # continuation of a nonnegative reward is >= 0


def lsm(Kp, P, bf):
    X = disc[None, :] * pay(np.asarray(Kp)[..., None] if np.ndim(Kp) else Kp, P)
    CF = X[:, E].copy()
    betas = [None] * E
    for m in range(E - 1, 0, -1):
        B = bf(Kp, P[:, m])
        itm = X[:, m] > 0
        beta = np.linalg.lstsq(B, CF, rcond=None)[0]   # all-path regression (C is needed OTM by the HK duals)
        CNT["solves"] += 1
        betas[m] = beta
        st = itm & (X[:, m] >= np.maximum(B @ beta, 0.0))
        CF = np.where(st, X[:, m], CF)
    return betas, CF


# ------------------------------------------------------------------ shared simulation (common random numbers)
t0 = time.time()
Ptr = paths(NTR)
Pdu = paths(NDU)
Pin = np.empty((NDU, E + 1, NIN, D), dtype=np.float32)
for m in range(1, E + 1):
    Pin[:, m] = step(Pdu[:, m - 1], NIN)
M1 = np.stack([cond_mean(Pdu[:, m - 1]) for m in range(1, E + 1)], 1)  # (NDU, E, D)
t_sim = time.time() - t0


def fit_ind(K):
    betas, CF = lsm(K, Ptr, basis)
    return Model(K, betas, CF.mean(), basis)


def cache(model):
    cdu = [model.C(m, Pdu[:, m]) for m in range(E)]
    cin = [None] + [model.C(m, Pin[:, m].astype(float)).astype(np.float32) for m in range(1, E)]
    return dict(du=cdu, inn=cin, K=model.K)


def zhat(K, cdu, cin):
    out, inn = [], [None]
    for m in range(E + 1):
        x = disc[m] * pay(K, Pdu[:, m])
        out.append(np.maximum(x, cdu[m]) if m < E else x)
        if m >= 1:
            xi = disc[m] * pay(K, Pin[:, m])
            inn.append(np.maximum(xi, cin[m]) if m < E else xi)
    return out, inn


H2 = NIN // 2


def inner_mean(zi, m, sl=slice(None)):
    """cross-fitted control-variate estimate of E[Zhat_m | S_{m-1}] (exactly unbiased)."""
    c = (Pin[:, m, sl, :] - M1[:, m - 1, None, :]).sum(-1)
    z = zi[:, sl]
    n = z.shape[1]
    h = n // 2
    est = 0.0
    for A, B in ((slice(0, h), slice(h, n)), (slice(h, n), slice(0, h))):
        za, ca = z[:, A], c[:, A]
        beta = ((za - za.mean(1, keepdims=True)) * (ca - ca.mean(1, keepdims=True))).sum(1) / \
            np.maximum(((ca - ca.mean(1, keepdims=True)) ** 2).sum(1), 1e-300)
        est = est + 0.5 * (z[:, B].mean(1) - beta * c[:, B].mean(1))
    return est


def hk_mart(zo, zi):
    M = np.zeros((NDU, E + 1))
    for m in range(1, E + 1):
        M[:, m] = M[:, m - 1] + zo[m] - inner_mean(zi[m], m)
    return M


def lower_cv(K, cdu, M):
    alive = np.ones(NDU, bool)
    val = np.zeros(NDU)
    dK = np.zeros(NDU)
    tau = np.full(NDU, E)
    for m in range(E + 1):
        x = disc[m] * pay(K, Pdu[:, m])
        st = (alive & (x > 0) & (x >= cdu[m])) if m < E else alive.copy()
        val[st] = x[st] - M[st, m]
        dK[st] = -disc[m] * (x[st] > 0)  # d/dK of (max S - K)^+ is -1 when ITM
        tau[st] = m
        alive &= ~st
    return val, dK, tau


def upper_paths(K, M):
    return (disc[None, :] * pay(K, Pdu) - M).max(axis=1)


def ms(v):
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


RESULTS = {}


def summarize(name, Ls, Us, cost, wall):
    Ls, Us = np.array(Ls), np.array(Us)
    lo = Ls[:, 0] - Z_BONF * Ls[:, 1]
    hi = Us[:, 0] + Z_BONF * Us[:, 1]
    RESULTS[name] = (lo, hi)
    w = hi - lo
    print(f"{name:22s} worst_width {w.max():.3e} mean_width {w.mean():.3e} worst(U-L) {np.max(Us[:,0]-Ls[:,0]):.2e} "
          f"max se_U {Us[:,1].max():.1e} se_L {Ls[:,1].max():.1e}  solves {cost['solves']:4d} "
          f"evals {cost['evals']/1e6:7.1f}M wall {wall:6.1f}s", flush=True)


def per_strike(name, model_of_K, pre=None):
    CNT.update(solves=0, evals=0)
    t = time.time()
    Ls, Us = [], []
    for K in KS:
        c = cache(model_of_K(K))
        zo, zi = zhat(K, c["du"], c["inn"])
        M = hk_mart(zo, zi)
        Ls.append(ms(lower_cv(K, c["du"], M)[0]))
        Us.append(ms(upper_paths(K, M)))
    wall = time.time() - t
    if pre is not None:
        CNT["solves"] += pre[0]
        CNT["evals"] += pre[1]
        wall += pre[2]
    summarize(name, Ls, Us, dict(CNT), wall)


NCOND = 4 * NTR  # conditioned baselines fit ONCE, so they get 4x the per-strike training paths
Pcond = None


def fit_cond():
    global Pcond
    Pcond = paths(NCOND)
    Kp = rng.uniform(LO - 0.02, HI + 0.02, size=NCOND)
    betas, CF = lsm(Kp, Pcond, basis_cond)
    A = np.stack([np.ones_like(Kp), Kp - 1, (Kp - 1) ** 2], 1)
    g = np.linalg.lstsq(A, CF, rcond=None)[0]
    return betas, g


def fit_hom():
    """K=1 problem on paths started at s0/K, K ~ U[LO-0.02, HI+0.02] (scaling identity)."""
    Kp = rng.uniform(LO - 0.02, HI + 0.02, size=NCOND)
    P = paths(NCOND, start=(s0[None, :] / Kp[:, None]))
    betas, CF = lsm(1.0, P, basis)
    # time-0 value at s0/K: regress K*CF on {1,K,K^2} (cheap)
    A = np.stack([np.ones_like(Kp), Kp - 1, (Kp - 1) ** 2], 1)
    g = np.linalg.lstsq(A, Kp * CF, rcond=None)[0]
    return betas, g


def run_anchor_methods(h):
    CNT.update(solves=0, evals=0)
    t = time.time()
    anchors = np.round(np.arange(LO - h, HI + h + 1e-9, h), 12)  # one extra anchor each side (for W-)
    A = []
    for k in anchors:
        c = cache(fit_ind(k))
        zo, zi = zhat(k, c["du"], c["inn"])
        M = hk_mart(zo, zi)
        val, dK, _ = lower_cv(k, c["du"], M)
        A.append(dict(k=k, c=c, M=M, val=val, dK=dK, Up=upper_paths(k, M), zo=zo, zi=zi))
    t_anchor = time.time() - t
    base = dict(CNT)
    names = ["VAL", "DI-lin", "DI-sgn", "DI-HK", f"DI-HK{MRES}"]
    res = {nm: ([], []) for nm in names}
    walls = {nm: 0.0 for nm in names}
    for K in KS:
        j = int(np.clip(np.searchsorted(anchors, K, side="right") - 1, 1, len(anchors) - 3))
        am, a, b, bp = A[j - 1], A[j], A[j + 1], A[j + 2]
        th = (b["k"] - K) / (b["k"] - a["k"])
        ts = time.time()
        tl = [ms(x["val"] + x["dK"] * (K - x["k"])) for x in (a, b)]
        res["VAL"][0].append(max(tl, key=lambda z: z[0] - Z_BONF * z[1]))
        res["VAL"][1].append(ms(th * a["Up"] + (1 - th) * b["Up"]))
        walls["VAL"] += time.time() - ts
        ts = time.time()
        Mth = th * a["M"] + (1 - th) * b["M"]
        cdu = [th * a["c"]["du"][m] + (1 - th) * b["c"]["du"][m] for m in range(E)]
        val, _, tauh = lower_cv(K, cdu, Mth)
        Lint = ms(val)
        res["DI-lin"][0].append(Lint)
        res["DI-lin"][1].append(ms(upper_paths(K, Mth)))
        tL = time.time() - ts
        walls["DI-lin"] += tL
        ts = time.time()
        # predictable sign-adapted weights: W- = W+ - th(1-th)(D2_a + D2_b), D2_k = d_{k+h} - 2 d_k + d_{k-h}
        c2 = th * (1 - th)
        dlin = np.diff(Mth, axis=1)
        dneg = dlin - c2 * (np.diff(am["M"], axis=1) - np.diff(a["M"], axis=1) - np.diff(b["M"], axis=1)
                            + np.diff(bp["M"], axis=1))
        u = np.arange(1, E + 1)[None, :]
        inc = np.where(tauh[:, None] <= u - 1, dlin, dneg)
        Msg = np.concatenate([np.zeros((NDU, 1)), np.cumsum(inc, axis=1)], axis=1)
        res["DI-sgn"][0].append(Lint)
        res["DI-sgn"][1].append(ms(upper_paths(K, Msg)))
        walls["DI-sgn"] += tL + time.time() - ts
        ts = time.time()
        cin = [None] + [th * a["c"]["inn"][m] + (1 - th) * b["c"]["inn"][m] for m in range(1, E)]
        zo, zi = zhat(K, cdu, cin)
        res["DI-HK"][0].append(Lint)
        res["DI-HK"][1].append(ms(upper_paths(K, hk_mart(zo, zi))))
        walls["DI-HK"] += tL + time.time() - ts
        ts = time.time()
        # localized residual r = Zhat_K - (th Zhat_a + (1-th) Zhat_b), corrected with MRES inner draws only
        Mr = Mth.copy()
        corr = np.zeros(NDU)
        for m in range(1, E + 1):
            ro = zo[m] - (th * a["zo"][m] + (1 - th) * b["zo"][m])
            ri = zi[m][:, :MRES] - (th * a["zi"][m][:, :MRES] + (1 - th) * b["zi"][m][:, :MRES])
            corr = corr + ro - ri.mean(1)
            Mr[:, m] += corr
        res[f"DI-HK{MRES}"][0].append(Lint)
        res[f"DI-HK{MRES}"][1].append(ms(upper_paths(K, Mr)))
        walls[f"DI-HK{MRES}"] += tL + time.time() - ts
    for nm in names:
        summarize(f"{nm} h={h} n={len(anchors)}", *res[nm], base, t_anchor + walls[nm])


print(f"\nmodel={MODEL} d={D} seed={SEED} E={E} NTR={NTR} NDU={NDU}x{NIN} Q={Q} z={Z_BONF:.2f} "
      f"simulation {time.time()-t0:.1f}s (shared)", flush=True)
per_strike("IND per-strike", fit_ind)
CNT.update(solves=0, evals=0)
_t = time.time()
_bc, _gc = fit_cond()
pre = (CNT["solves"], CNT["evals"], time.time() - _t)
per_strike("COND-poly (4x paths)", lambda K: Model(K, _bc, float(_gc @ [1, K - 1, (K - 1) ** 2]), basis_cond), pre)
if MODEL == "gbm":
    CNT.update(solves=0, evals=0)
    _t = time.time()
    _bh, _gh = fit_hom()
    pre = (CNT["solves"], CNT["evals"], time.time() - _t)
    per_strike("HOM scaling (4x paths)", lambda K: Model(K, _bh, float(_gh @ [1, K - 1, (K - 1) ** 2]), basis, scale=K), pre)
if "--nn" in sys.argv:
    CNT.update(solves=0, evals=0)
    _t = time.time()
    _Kp = rng.uniform(LO - 0.02, HI + 0.02, size=NCOND)
    _nn = NNCond().fit(_Kp, Pcond)
    pre = (CNT["solves"], CNT["evals"], time.time() - _t)
    print(f"  (COND-NN training {pre[2]:.0f}s)", flush=True)
    per_strike("COND-NN (4x paths)", lambda K: NNModel(K, _nn, float(_gc @ [1, K - 1, (K - 1) ** 2])), pre)
for h in ([0.1, 0.05] if MODE == "full" else [0.1]):
    run_anchor_methods(h)
lo = np.max(np.stack([v[0] for v in RESULTS.values()]), 0)
hi = np.min(np.stack([v[1] for v in RESULTS.values()]), 0)
print(f"cross-method consistency: intersection of all brackets non-empty at every strike: {bool(np.all(lo <= hi))}"
      f"  (max over K of [max lower - min upper] = {np.max(lo - hi):.2e})")
print(f"total {time.time()-t0:.0f}s")
