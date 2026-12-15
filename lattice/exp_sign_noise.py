"""Experiment E12: sign-adapted vs fixed-weight martingale interpolation with APPROXIMATE anchors.

usage: uv run --no-project --with numpy python oracle/exp_sign_noise.py MODEL [G] [NP]

Anchor k_j supplies C_hat(k_j) = C(k_j) + eta * phi_j (smooth |phi|<=1), as in E5:
  indep : phi_j independent across anchors;  corr : phi_j identical across anchors.
Each anchor martingale is the EXACT Doob martingale of max(X(k_j), C_hat(k_j)) -> valid martingale.
Interpolated rule tau_hat uses theta*C_hat_a + (1-theta)*C_hat_b. dsgn switches W+/W- on tau_hat (predictable).
Gaps are paired pathwise gaps against the exact optimal rule at K: E = U(K, M) - V(K)  (pure bias, no stat noise
in the target value). Reported: mean and worst over targets (3 per cell) in [0.9, 1.1].
"""
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import chain as C  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "cev"
G = int(sys.argv[2]) if len(sys.argv) > 2 else 2401
NP = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
ch = {"gbm": C.model_gbm, "cev": C.model_cev, "ou": C.model_ou_jump}[MODEL](G=G)
E = ch.E
LO, HI = 0.9, 1.1
HS = [0.1, 0.05, 0.025, 0.0125]
rng = np.random.default_rng(2028)
path = ch.paths(NP, rng)
logS = np.log(np.maximum(ch.S, 1e-9)) if MODEL != "ou" else ch.S
t0 = time.time()


def phi(seed):
    r = np.random.default_rng(seed)
    out = []
    for m in range(E):
        w = r.uniform(2, 8, size=3); ph = r.uniform(0, 2 * np.pi, size=3)
        out.append(np.mean([np.sin(w[i] * logS + ph[i]) for i in range(3)], axis=0))
    return out


exact = {}


def snell(k):
    k = round(k, 12)
    if k not in exact:
        exact[k] = ch.snell(k)
    return exact[k]


def anchor(k, eta, seed):
    Z, Cc = snell(k)
    f = phi(seed)
    Ch = [Cc[m] + eta * f[m] for m in range(E)]
    Zh = [np.maximum(ch.X(m, k), Ch[m]) for m in range(E)] + [ch.X(E, k)]
    dm = np.zeros((NP, E + 1))
    for m in range(1, E + 1):
        cond = ch.P @ Zh[m]
        dm[:, m] = Zh[m][path[:, m]] - cond[path[:, m - 1]]
    return Ch, dm


def gap(Xp, inc, tau):
    Y = Xp - np.cumsum(inc, axis=1)
    return (Y.max(axis=1) - Y[np.arange(NP), tau]).mean()


print(f"model={MODEL} G={G} E={E} NP={NP}", flush=True)
print(f"{'eta':>8s} {'struct':>6s} {'h':>7s} | {'mean int':>9s} {'dlin':>9s} {'dsgn':>9s} {'dhk':>9s} |"
      f" {'worst int':>9s} {'dlin':>9s} {'dsgn':>9s} {'dhk':>9s} | sgn<lin (frac of targets)")
for eta in [0.0, 1e-4, 3e-4, 1e-3]:
    for struct in (["indep", "corr"] if eta > 0 else ["exact"]):
        for h in HS:
            ks = np.round(np.arange(LO - h, HI + h + 1e-9, h), 12)
            A = {k: anchor(k, eta, 1 if struct == "corr" else 1000 + j) for j, k in enumerate(ks)}
            res = {n: [] for n in ("int", "dlin", "dsgn", "dhk")}
            win = []
            for a in ks[1:-2]:
                b = round(a + h, 12); am = round(a - h, 12); bp = round(b + h, 12)
                (Ca, dA), (Cb, dB), (_, dAm), (_, dBp) = A[a], A[b], A[am], A[bp]
                D2a = dB - 2 * dA + dAm
                D2b = dBp - 2 * dB + dA
                for f in (0.25, 0.5, 0.75):
                    K = a + f * h; th = 1 - f
                    ZK, CK = ch.snell(K)
                    VK = ZK[0][ch.i0]
                    Chat = [th * Ca[m] + (1 - th) * Cb[m] for m in range(E)]
                    itp = ch.rule_value(K, ch.plugin_mask(K, Chat))[0]
                    Xs = np.stack([ch.X(m, K) for m in range(E + 1)])
                    Xp = Xs[np.arange(E + 1)[None, :], path]
                    st = np.ones((NP, E + 1), bool); sh = np.ones((NP, E + 1), bool)
                    for m in range(E):
                        st[:, m] = ch.stopset(m, K, CK[m])[path[:, m]]
                        sh[:, m] = ch.stopset(m, K, Chat[m])[path[:, m]]
                    tau, tauh = st.argmax(1), sh.argmax(1)
                    dlin = th * dA + (1 - th) * dB
                    dneg = dlin - th * (1 - th) * (D2a + D2b)
                    dsgn = np.where(tauh[:, None] <= np.arange(E + 1)[None, :] - 1, dlin, dneg)
                    Zh = [np.maximum(Xs[m], Chat[m]) for m in range(E)] + [Xs[E]]
                    dhk = np.zeros((NP, E + 1))
                    for m in range(1, E + 1):
                        cond = ch.P @ Zh[m]
                        dhk[:, m] = Zh[m][path[:, m]] - cond[path[:, m - 1]]
                    gl, gs = gap(Xp, dlin, tau), gap(Xp, dsgn, tau)
                    res["int"].append(VK - itp); res["dlin"].append(gl); res["dsgn"].append(gs)
                    res["dhk"].append(gap(Xp, dhk, tau)); win.append(gs < gl)
            mn = {n: np.mean(v) for n, v in res.items()}; wc = {n: np.max(v) for n, v in res.items()}
            print(f"{eta:8.1e} {struct:>6s} {h:7.4f} | {mn['int']:9.2e} {mn['dlin']:9.2e} {mn['dsgn']:9.2e} {mn['dhk']:9.2e} |"
                  f" {wc['int']:9.2e} {wc['dlin']:9.2e} {wc['dsgn']:9.2e} {wc['dhk']:9.2e} | {np.mean(win):.2f}", flush=True)
print(f"total {time.time()-t0:.0f}s")
