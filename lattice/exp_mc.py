"""Experiment E7: Monte Carlo end-to-end comparison with certified brackets over a strike range.

usage: uv run --no-project --with numpy python oracle/exp_mc.py MODEL [G] [seed]

The exact chain is used ONLY as (i) a path simulator and (ii) the source of the exact reference V(K) for
checking coverage. Every method sees only simulated paths; continuation functions are LSM regressions in S
(no grid lookups).  Q target strikes in [0.9, 1.1]; family-wise 95% (Bonferroni) certified brackets
[L - z se_L, U + z se_U].

Methods (all brackets VALID by construction; MC error handled by the CIs):
  IND     per-strike LSM (E regressions per strike) + per-strike HK dual with one-step inner sampling
  COND    ONE strike-conditioned LSM (basis phi(S,X) x {1,K,K^2}, K drawn per training path) + per-strike HK
  VAL     anchors only, value information: tangent of anchor lower bounds / chord of anchor upper bounds
  DI-lin  anchors, decision interpolation: interpolated rule; U from theta M_a + (1-theta) M_b (NO per-K
          inner simulation, no per-K model evaluation)
  DI-HK   anchors, interpolated rule; U from HK dual of max(X(K), theta C_a + (1-theta) C_b) (per-K inner
          averages but every model evaluation is a cached anchor evaluation)
Cost accounting: least-squares solves, model (regression) evaluations at sample points, wall-clock.
Common random numbers: all methods share the training / evaluation / dual outer+inner samples.
"""
import sys
import time
from statistics import NormalDist

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from chain import model_cev, model_ou_jump  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "cev"
G = int(sys.argv[2]) if len(sys.argv) > 2 else 801
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 7
ch = {"cev": model_cev, "ou": model_ou_jump}[MODEL](G=G)
E, disc = ch.E, ch.disc
NTR, NEV, NDU, NIN = 20000, 100000, 2000, 256
Q = 41
KS = np.linspace(0.9, 1.1, Q)
Z_BONF = NormalDist().inv_cdf(1 - 0.05 / (2 * Q))
rng = np.random.default_rng(SEED)

t0 = time.time()
S = ch.S
Ptr = S[ch.paths(NTR, rng)]
Pev = S[ch.paths(NEV, rng)]
idu = ch.paths(NDU, rng)
Pdu = S[idu]
# inner samples: for step m (1..E), NIN draws of S_m given outer S_{m-1}
Pin = np.empty((NDU, E + 1, NIN), dtype=np.float32)
for m in range(1, E + 1):
    i = np.repeat(idu[:, m - 1], NIN)
    j = np.searchsorted(ch.F, i + rng.uniform(size=i.size), side="left") - i * ch.G
    Pin[:, m, :] = S[np.clip(j, 0, ch.G - 1)].reshape(NDU, NIN)
M1 = (ch.P @ S)[idu]  # E[S_m | S_{m-1}] at outer states (column m-1 used for step m)
t_sim = time.time() - t0
VREF = np.array([ch.snell(K)[0][0][ch.i0] for K in KS])
S0 = S[ch.i0]
CNT = dict(solves=0, evals=0)


def pay(K, s):
    return np.maximum(K - s, 0.0)


KNOTS = np.linspace(0.4, 1.8, 15) if MODEL == "cev" else np.linspace(0.2, 1.8, 15)


def basis(K, s):
    """Local (hinge) regression basis in S plus the payoff: 18 functions."""
    s = np.asarray(s, float)
    cols = [np.ones_like(s), s, pay(K, s)] + [np.maximum(s - k, 0.0) for k in KNOTS]
    return np.stack(cols, axis=-1)


def basis_cond(K, s):
    b = basis(K, s)
    k = np.broadcast_to(np.asarray(K, float) - 1.0, s.shape)[..., None]
    return np.concatenate([b, b * k, b * k * k], axis=-1)


class Model:
    """Continuation estimate C_m(s) for m=0..E-1 (time-0 discounted units)."""

    def __init__(self, K, betas, c0, bf):
        self.K, self.betas, self.c0, self.bf = K, betas, c0, bf

    def C(self, m, s):
        if m == 0:
            return np.full(np.shape(s), self.c0)
        CNT["evals"] += int(np.size(s))
        flat = np.asarray(s, float).ravel()
        out = np.empty(flat.size)
        for i in range(0, flat.size, 200000):  # chunked to bound memory (54-feature conditioned basis)
            out[i:i + 200000] = self.bf(self.K, flat[i:i + 200000]) @ self.betas[m]
        return out.reshape(np.shape(s))


def lsm(K, P, Kpath=None, bf=basis):
    """Longstaff-Schwartz on all paths. Kpath: per-path strikes for the conditioned regression."""
    Kp = K if Kpath is None else Kpath
    X = disc[None, :] * pay(np.asarray(Kp)[..., None] if Kpath is not None else Kp, P)
    CF = X[:, E].copy()
    betas = [None] * E
    for m in range(E - 1, 0, -1):
        B = bf(Kp, P[:, m])
        beta = np.linalg.lstsq(B, CF, rcond=None)[0]
        CNT["solves"] += 1
        betas[m] = beta
        C = B @ beta
        st = (X[:, m] >= C) & (X[:, m] > 0)
        CF = np.where(st, X[:, m], CF)
    return betas, CF


def fit_ind(K, ntr=NTR):
    betas, CF = lsm(K, Ptr[:ntr])  # global Ptr (rebound for the reallocation run)
    return Model(K, betas, CF.mean(), basis)


COND_FIT = None


def fit_cond():
    Kp = rng.uniform(0.88, 1.12, size=NTR)
    betas = [None] * E
    X = disc[None, :] * pay(Kp[:, None], Ptr)
    CF = X[:, E].copy()
    for m in range(E - 1, 0, -1):
        B = basis_cond(Kp, Ptr[:, m])
        beta = np.linalg.lstsq(B, CF, rcond=None)[0]
        CNT["solves"] += 1
        betas[m] = beta
        st = (X[:, m] >= B @ beta) & (X[:, m] > 0)
        CF = np.where(st, X[:, m], CF)
    return betas, Kp, CF


def cond_model(K, fit):
    betas, Kp, CF = fit
    # c0 at K: regress time-0 cashflow on {1,K,K^2} (cheap, no extra path information)
    A = np.stack([np.ones_like(Kp), Kp - 1, (Kp - 1) ** 2], 1)
    g = np.linalg.lstsq(A, CF, rcond=None)[0]
    return Model(K, betas, float(g @ [1, K - 1, (K - 1) ** 2]), basis_cond)


# ------------------------------------------------------------------ evaluation primitives
def cache(model):
    """Continuation values of a model at every evaluation / dual sample point (one-time cost per model)."""
    cev = [model.C(m, Pev[:, m]) for m in range(E)]
    cdo = [model.C(m, Pdu[:, m]) for m in range(E)]
    cin = [None] + [model.C(m, Pin[:, m, :].astype(float)).astype(np.float32) for m in range(1, E)]
    return dict(ev=cev, du=cdo, inn=cin, K=model.K)


def lower(K, cev):
    """Lower bound of the plug-in rule with continuation arrays cev[m] on the evaluation paths;
    returns mean, se, and pathwise payoff vectors (for tangents)."""
    alive = np.ones(NEV, bool)
    val = np.zeros(NEV)
    itm_at_stop = np.zeros(NEV)
    for m in range(E + 1):
        x = disc[m] * pay(K, Pev[:, m])
        st = alive & (x > 0) & ((x >= cev[m]) if m < E else True)
        val[st] = x[st]
        itm_at_stop[st] = disc[m]  # d/dK of disc*(K-S)^+ where ITM
        alive &= ~st
    return val, itm_at_stop


def zhat_proc(K, cdu, cin):
    """HK process Zhat_m = max(X_m, C_m) at outer points and at inner points."""
    out, inn = [], [None]
    for m in range(E + 1):
        x = disc[m] * pay(K, Pdu[:, m])
        out.append(np.maximum(x, cdu[m]) if m < E else x)
        if m >= 1:
            xi = disc[m] * pay(K, Pin[:, m, :])
            inn.append(np.maximum(xi, cin[m]) if m < E else xi)
    return out, inn


H = NIN // 2


def inner_mean(zi, m):
    """Unbiased estimate of E[Zhat_m | S_{m-1}] from the inner draws, with a cross-fitted control variate
    S' - E[S'|S_{m-1}] (coefficient from one half applied to the other half: exactly unbiased)."""
    si = Pin[:, m, :]
    c = si - M1[:, m - 1][:, None]
    est = 0.0
    for A, B in ((slice(0, H), slice(H, NIN)), (slice(H, NIN), slice(0, H))):
        za, ca = zi[:, A], c[:, A]
        beta = ((za - za.mean(1, keepdims=True)) * (ca - ca.mean(1, keepdims=True))).sum(1) / \
            np.maximum(((ca - ca.mean(1, keepdims=True)) ** 2).sum(1), 1e-300)
        est = est + 0.5 * (zi[:, B].mean(1) - beta * c[:, B].mean(1))
    return est


def hk_mart(zo, zi):
    M = np.zeros((NDU, E + 1))
    for m in range(1, E + 1):
        M[:, m] = M[:, m - 1] + zo[m] - inner_mean(zi[m], m)
    return M


def lower_cv(K, cdu, M):
    """Lower bound with martingale control variate on the dual outer paths: mean of X_tau - M_tau.
    Unbiased for E X_tau because M is a martingale (enlarged filtration) and tau is a bounded stopping time."""
    alive = np.ones(NDU, bool)
    val = np.zeros(NDU)
    for m in range(E + 1):
        x = disc[m] * pay(K, Pdu[:, m])
        st = alive & (x > 0) & ((x >= cdu[m]) if m < E else True)
        val[st] = x[st] - M[st, m]
        alive &= ~st
    return val


def upper_paths(K, M):
    Xp = disc[None, :] * pay(K, Pdu)
    return (Xp - M).max(axis=1)


def ms(v):
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


def summarize(name, Ls, Us, cost, wall):
    Ls, Us = np.array(Ls), np.array(Us)  # (Q, 2): mean, se
    lo = Ls[:, 0] - Z_BONF * Ls[:, 1]
    hi = Us[:, 0] + Z_BONF * Us[:, 1]
    width = hi - lo
    cover = np.all((lo <= VREF) & (VREF <= hi))
    print(f"{name:18s} worst_width {width.max():.3e}  mean_width {width.mean():.3e}  "
          f"worst(U-V) {np.max(Us[:,0]-VREF):.2e} worst(V-L) {np.max(VREF-Ls[:,0]):.2e}  "
          f"max se_U {Us[:,1].max():.1e} se_L {Ls[:,1].max():.1e}  cover={cover}  "
          f"solves {cost['solves']:5d}  evals {cost['evals']/1e6:8.1f}M  wall {wall:6.1f}s", flush=True)


def lower_cv(K, cdu, M):
    """Lower bound with martingale control variate on the dual outer paths: per-path X_tau - M_tau (unbiased
    for E X_tau: M is a martingale in the filtration enlarged by the inner draws, tau a bounded stopping time).
    Also returns d = d/dK of the stopped payoff (for tangents)."""
    alive = np.ones(NDU, bool)
    val = np.zeros(NDU); d = np.zeros(NDU)
    for m in range(E + 1):
        x = disc[m] * pay(K, Pdu[:, m])
        # every path is stopped at E (also with zero payoff): the control variate needs M_tau on all paths
        st = (alive & (x > 0) & (x >= cdu[m])) if m < E else alive.copy()
        val[st] = x[st] - M[st, m]; d[st] = disc[m] * (x[st] > 0)
        alive &= ~st
    return val, d


def per_strike(name, model_of_K, pre=None):
    """pre: (solves, evals, seconds) already spent on a shared fit (COND), added to this method's cost."""
    CNT.update(solves=0, evals=0); t = time.time()
    Ls, Us, Lplain = [], [], []
    for K in KS:
        c = cache(model_of_K(K))
        zo, zi = zhat_proc(K, c["du"], c["inn"])
        M = hk_mart(zo, zi)
        Ls.append(ms(lower_cv(K, c["du"], M)[0])); Us.append(ms(upper_paths(K, M)))
        Lplain.append(ms(lower(K, c["ev"])[0]))
    if pre is not None:
        CNT["solves"] += pre[0]; CNT["evals"] += pre[1]; t -= pre[2]
    summarize(name, Ls, Us, dict(CNT), time.time() - t)
    Lp = np.array(Lplain)
    print(f"{'':18s} (plain lower bound on {NEV} fresh paths: max se {Lp[:,1].max():.1e}, "
          f"worst(V-L) {np.max(VREF-Lp[:,0]):.2e}; CV estimator used above)")


def run_anchor_methods(h, ntr=NTR):
    CNT.update(solves=0, evals=0); t = time.time()
    anchors = np.round(np.arange(0.9, 1.1 + 1e-9, h), 12)
    A = []
    for k in anchors:
        c = cache(fit_ind(k, ntr))
        zo, zi = zhat_proc(k, c["du"], c["inn"])
        M = hk_mart(zo, zi)
        val, d = lower_cv(k, c["du"], M)
        A.append(dict(k=k, c=c, M=M, val=val, d=d, Up=upper_paths(k, M)))
    t_anchor = time.time() - t
    base = dict(CNT)
    res = {"VAL": ([], []), "DI-lin": ([], []), "DI-HK": ([], [])}
    walls = {kk: 0.0 for kk in res}
    for K in KS:
        j = min(np.searchsorted(anchors, K, side="right") - 1, len(anchors) - 2)
        a, b = A[j], A[j + 1]
        th = (b["k"] - K) / (b["k"] - a["k"])
        ts = time.time()
        # VAL: tangent of each anchor rule's value at K (pathwise valid: (K-s)^+ convex in K), better of the
        # two; chord of the anchor upper-bound path variables (pathwise valid by convexity)
        tl = [ms(x["val"] + x["d"] * (K - x["k"])) for x in (a, b)]
        res["VAL"][0].append(max(tl, key=lambda z: z[0] - Z_BONF * z[1]))
        res["VAL"][1].append(ms(th * a["Up"] + (1 - th) * b["Up"]))
        walls["VAL"] += time.time() - ts; ts = time.time()
        Mth = th * a["M"] + (1 - th) * b["M"]
        cdu = [th * a["c"]["du"][m] + (1 - th) * b["c"]["du"][m] for m in range(E)]
        Lint = ms(lower_cv(K, cdu, Mth)[0])
        res["DI-lin"][0].append(Lint)
        res["DI-lin"][1].append(ms(upper_paths(K, Mth)))
        tL = time.time() - ts; walls["DI-lin"] += tL; ts = time.time()
        cin = [None] + [th * a["c"]["inn"][m] + (1 - th) * b["c"]["inn"][m] for m in range(1, E)]
        zo, zi = zhat_proc(K, cdu, cin)
        res["DI-HK"][0].append(Lint)
        res["DI-HK"][1].append(ms(upper_paths(K, hk_mart(zo, zi))))
        walls["DI-HK"] += tL + time.time() - ts
    for name, (Ls, Us) in res.items():
        summarize(f"{name} h={h} n={len(anchors)}" + ("" if ntr == NTR else f" tr{ntr//1000}k"), Ls, Us, base,
                  t_anchor + walls[name])


print(flush=True)
print(f"model={MODEL} G={G} seed={SEED} NTR={NTR} NEV={NEV} NDU={NDU}x{NIN} Q={Q} z_bonf={Z_BONF:.2f} "
      f"S0={S0:.4f} V(0.9..1.1)=[{VREF[0]:.5f},{VREF[Q//2]:.5f},{VREF[-1]:.5f}]  simulation {t_sim:.1f}s "
      "(shared by all methods, not included below)", flush=True)
if len(sys.argv) > 4 and sys.argv[4] == "di80":  # matched-training control: anchors with 4x training paths
    Ptr = S[ch.paths(4 * NTR, rng)]
    for h in [0.05, 0.025]:
        run_anchor_methods(h, 4 * NTR)
    sys.exit(0)
if len(sys.argv) > 4 and sys.argv[4] == "ind80":  # fairness control: per-strike LSM with 4x training paths
    Ptr = S[ch.paths(4 * NTR, rng)]
    per_strike("IND per-strike tr80k", lambda K: fit_ind(K, 4 * NTR))
    sys.exit(0)
per_strike("IND per-strike", fit_ind)
CNT.update(solves=0, evals=0); _t = time.time()
_cf = fit_cond()
_pre = (CNT["solves"], CNT["evals"], time.time() - _t)
per_strike("COND strike-cond.", lambda K: cond_model(K, _cf), _pre)
for h in [0.2, 0.1, 0.05, 0.025]:
    run_anchor_methods(h)
Ptr = S[ch.paths(4 * NTR, rng)]  # resource reallocation: fewer anchors, each trained on 4x paths
for h in [0.2, 0.1]:
    run_anchor_methods(h, 4 * NTR)
