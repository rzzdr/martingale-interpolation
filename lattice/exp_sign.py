"""Experiment E8: sign-adapted (decision-aware) martingale interpolation vs fixed-weight interpolation.

usage: uv run --no-project --with numpy python oracle/exp_sign.py MODEL [G] [NP]
  MODEL in {gbm, cev, ou, unif, smooth_cev, sprt_cost, sprt_ratio}

All anchor objects are EXACT (finite chain). Dual gaps are estimated with the PAIRED pathwise gap
    Gpath = max_t (X_t(K) - M_t) - (X_{tau*}(K) - M_{tau*}) >= 0,  E Gpath = U(K, M) - V(K)
(tau* = exact optimal rule at K, optional sampling), which has far lower variance than max_t(X-M) - V.

Upper-bound martingales (all exact martingales, built from ANCHOR Doob martingales only unless noted):
  dlin : fixed linear weights theta, 1-theta on (a, b)                           [class I2, fixed weights]
  dneg : fixed "negative-Peano" weights  W- = W_lin - th(1-th)(D2_a + D2_b)        [class I2, fixed weights]
  dsgn : predictable weights: increment u uses W+ = W_lin if the interpolated rule has stopped by u-1,
         else W-                                                                  [class I2, predictable]
  dsgo : as dsgn but switching on the TRUE tau* (oracle diagnostic, not implementable)
  dhk  : Doob martingale of max(X(K), C_hat) (needs one-step conditional expectations at K)   [class I3]
D2_k = delta_{k+h} - 2 delta_k + delta_{k-h} (second difference across anchors).
Primal 'int' = exact loss of the interpolated-continuation rule.
"""
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import chain as C  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "cev"
G = int(sys.argv[2]) if len(sys.argv) > 2 else 2401
NP = int(sys.argv[3]) if len(sys.argv) > 3 else 200000
HS = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0.1, 0.05, 0.025, 0.0125]
SEED = 2027

if MODEL in ("gbm", "cev", "ou", "unif"):
    ch = {"gbm": C.model_gbm, "cev": C.model_cev, "ou": C.model_ou_jump, "unif": C.model_uniform_increments}[MODEL](G=G)
    LO, HI = 0.9, 1.1
else:
    import models_extra as MX  # noqa: E402
    ch, (LO, HI) = MX.build(MODEL, G)
E = ch.E
t0 = time.time()
cache = {}


def anc(k):
    k = round(k, 12)
    if k not in cache:
        Z, Cc = ch.snell(k)
        cache[k] = dict(Z=Z, C=Cc)
    return cache[k]


rng = np.random.default_rng(SEED)
path = ch.paths(NP, rng)
dMc = {}


def dM(k):
    """Exact Doob increments of anchor k along the paths, shape (NP, E+1) with column 0 = 0."""
    k = round(k, 12)
    if k not in dMc:
        Z = anc(k)["Z"]
        out = np.zeros((NP, E + 1))
        for m in range(1, E + 1):
            cond = ch.P @ Z[m]
            out[:, m] = Z[m][path[:, m]] - cond[path[:, m - 1]]
        dMc[k] = out
    return dMc[k]


def paired_gap(Xp, Mp, tau):
    idx = np.arange(len(Xp))
    Y = Xp - Mp
    g = Y.max(axis=1) - Y[idx, tau]
    return g.mean(), g.std(ddof=1) / np.sqrt(len(g))


def first_stop(stopmat):
    """stopmat (NP, E+1) boolean with last column True; returns first True index."""
    return stopmat.argmax(axis=1)


print(f"model={MODEL} G={G} E={E} NP={NP} seed={SEED} range=[{LO},{HI}]  V(mid)={anc((LO+HI)/2)['Z'][0][ch.i0]:.6f}",
      flush=True)
keys = ["int", "dlin", "dneg", "dsgn", "dsgo", "dhk"]
rows = []
for h in HS:
    dMc.clear()
    cells = [(round(a, 12), round(a + h, 12)) for a in np.arange(LO, HI - 1e-9, h)]
    W = {k: (-np.inf, 0.0) for k in keys}
    S_ = {k: [] for k in keys}
    for a, b in cells:
        A, B = anc(a), anc(b)
        dA, dB = dM(a), dM(b)
        dAm, dAp, dBm, dBp = dM(a - h), dM(a + h), dM(b - h), dM(b + h)  # a+h == b, b-h == a
        D2a = dAp - 2 * dA + dAm
        D2b = dBp - 2 * dB + dBm
        for f in np.linspace(0, 1, 9)[1:-1]:
            K = a + f * h
            th = 1 - f
            ZK, CK = ch.snell(K)
            VK = ZK[0][ch.i0]
            Chat = [th * A["C"][m] + (1 - th) * B["C"][m] for m in range(E)]
            itp = ch.rule_value(K, ch.plugin_mask(K, Chat))[0]
            Xs = np.stack([ch.X(m, K) for m in range(E + 1)])          # (E+1, G)
            Xp = Xs[np.arange(E + 1)[None, :], path]                   # (NP, E+1)
            # exact optimal rule and interpolated rule along paths
            st_true = np.ones((NP, E + 1), bool)
            st_hat = np.ones((NP, E + 1), bool)
            for m in range(E):
                st_true[:, m] = ch.stopset(m, K, CK[m])[path[:, m]]
                st_hat[:, m] = ch.stopset(m, K, Chat[m])[path[:, m]]
            tau = first_stop(st_true)
            tauh = first_stop(st_hat)
            dlin = th * dA + (1 - th) * dB
            dneg = dlin - th * (1 - th) * (D2a + D2b)
            u = np.arange(E + 1)[None, :]
            use_pos_hat = (tauh[:, None] <= u - 1)        # stopped by u-1 -> W+ (= W_lin)
            use_pos_true = (tau[:, None] <= u - 1)
            dsgn = np.where(use_pos_hat, dlin, dneg)
            dsgo = np.where(use_pos_true, dlin, dneg)
            Zhat = [np.maximum(Xs[m], Chat[m]) for m in range(E)] + [Xs[E]]
            dhk = np.zeros((NP, E + 1))
            for m in range(1, E + 1):
                cond = ch.P @ Zhat[m]
                dhk[:, m] = Zhat[m][path[:, m]] - cond[path[:, m - 1]]
            vals = dict(int=(VK - itp, 0.0))
            for name, inc in (("dlin", dlin), ("dneg", dneg), ("dsgn", dsgn), ("dsgo", dsgo), ("dhk", dhk)):
                vals[name] = paired_gap(Xp, np.cumsum(inc, axis=1), tau)
            for k, (v, se) in vals.items():
                S_[k].append(v)
                if v > W[k][0]:
                    W[k] = (v, se)
    rows.append((h, W, {k: np.mean(S_[k]) for k in keys}))
    print(f"h={h:.5f} done ({time.time()-t0:.0f}s)", flush=True)

for label, idx in [("WORST over targets", 1), ("MEAN over targets", 2)]:
    print(f"\n{label}:")
    print(f"{'h':>8s} " + " ".join(f"{k:>10s}" for k in keys) + ("   (se of worst: dlin dsgn dhk)" if idx == 1 else ""))
    for h, Wd, Mn in rows:
        d = Wd if idx == 1 else Mn
        val = (lambda k: d[k][0]) if idx == 1 else (lambda k: d[k])
        extra = f"   {Wd['dlin'][1]:.1e} {Wd['dsgn'][1]:.1e} {Wd['dhk'][1]:.1e}" if idx == 1 else ""
        print(f"{h:8.5f} " + " ".join(f"{val(k):10.3e}" for k in keys) + extra)
    print("log2 slopes:")
    for (h1, W1, M1), (h2, W2, M2) in zip(rows[:-1], rows[1:]):
        d1, d2 = (W1, W2) if idx == 1 else (M1, M2)
        g = (lambda d, k: d[k][0]) if idx == 1 else (lambda d, k: d[k])
        sl = []
        for k in keys:
            x1, x2 = g(d1, k), g(d2, k)
            sl.append(f"{np.log2(x1/x2):10.2f}" if x1 > 0 and x2 > 0 else f"{'n/a':>10s}")
        print(f"  {h1:.4f}->{h2:.4f} " + " ".join(sl))
print(f"\ntotal time {time.time()-t0:.0f}s")
