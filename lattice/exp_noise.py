"""Experiment E5: robustness to approximate anchors (exact chain; anchors perturbed).

usage: uv run --no-project --with numpy python oracle/exp_noise.py MODEL G [NP]

Anchor k_j supplies an approximate continuation function C_hat_t(k_j,.) = C_t(k_j,.) + eta * phi_{j,t}(.)
with smooth phi (|phi|<=1).  Two error structures:
  indep : phi independent across anchors (separately trained anchors)
  corr  : phi identical across anchors   (common random numbers / jointly trained: error smooth in k)
From C_hat each anchor builds (i) its plug-in stopping rule and (ii) a VALID Haugh-Kogan martingale
M_hat(k_j) = Doob(max(X(k_j), C_hat(k_j)))  (exact conditional expectations -> exact martingale).

Brackets at target K (all valid):
  value-only  : [max tangent of L(.,tau_hat_j) at anchors ,  chord of U(k_j, M_hat_j)]
  decision    : [L(K, plug-in with theta C_hat_a + (1-theta) C_hat_b) ,  U(K, theta M_hat_a + (1-theta) M_hat_b)]
  per-K floor : an anchor solved AT K with the same noise level (independent phi) -> what a fresh solve gives
Reported: worst bracket width over targets in [0.9,1.1] for each h, plus the floor.
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from chain import model_cev, model_gbm, model_ou_jump  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "cev"
G = int(sys.argv[2]) if len(sys.argv) > 2 else 1601
NP = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
ch = {"gbm": model_gbm, "cev": model_cev, "ou": model_ou_jump}[MODEL](G=G)
E = ch.E
rng = np.random.default_rng(99)
path = ch.paths(NP, rng)
logS = np.log(np.maximum(ch.S, 1e-9)) if MODEL != "ou" else ch.S


def phi(seed):
    r = np.random.default_rng(seed)
    out = []
    for m in range(E):
        w = r.uniform(2, 8, size=3); ph = r.uniform(0, 2 * np.pi, size=3)
        out.append(np.mean([np.sin(w[i] * logS + ph[i]) for i in range(3)], axis=0))
    return out


def anchor(k, eta, seed):
    Z, C = ch.snell(k)
    f = phi(seed)
    Ch = [C[m] + eta * f[m] for m in range(E)]
    Zh = [np.maximum(ch.X(m, k), Ch[m]) for m in range(E)] + [ch.X(E, k)]
    M = ch.doob_paths(Zh, path)
    mask = ch.plugin_mask(k, Ch)
    L, g = ch.rule_value(k, mask)
    U, se = ch.dual_stats(k, M, path, 0.0)
    return dict(V=Z[0][ch.i0], Ch=Ch, M=M, L=L, g=g, U=U, Use=se)


print(f"model={MODEL} G={G} NP={NP}")
HS = [0.2, 0.1, 0.05, 0.025]
for eta in [0.0, 3e-4, 1e-3, 3e-3]:
    for struct in (["indep", "corr"] if eta > 0 else ["exact"]):
        # per-K floor: fresh anchor at K with independent noise (average over a few K)
        fl = []
        for i, K in enumerate([0.93, 0.97, 1.01, 1.05, 1.09]):
            A = anchor(K, eta, 5000 + i)
            fl.append(A["U"] - A["L"])
        line = f"eta={eta:7.1e} {struct:5s} floor(width at fresh per-K solve) max={max(fl):.3e} | "
        res = []
        for h in HS:
            anchors = np.round(np.arange(0.9, 1.1 + 1e-9, h), 12)
            A = {k: anchor(k, eta, (1 if struct == "corr" else 1000 + j)) for j, k in enumerate(anchors)}
            wv, wd = 0.0, 0.0
            for a, b in zip(anchors[:-1], anchors[1:]):
                for f in [0.25, 0.5, 0.75]:
                    K = a + f * h; th = 1 - f
                    Aa, Ab = A[a], A[b]
                    lb_v = max(Aa["L"] + Aa["g"] * (K - a), Ab["L"] + Ab["g"] * (K - b))
                    ub_v = th * Aa["U"] + (1 - th) * Ab["U"]
                    Chat = [th * Aa["Ch"][m] + (1 - th) * Ab["Ch"][m] for m in range(E)]
                    lb_d = ch.rule_value(K, ch.plugin_mask(K, Chat))[0]
                    ub_d = ch.dual_stats(K, th * Aa["M"] + (1 - th) * Ab["M"], path, 0.0)[0]
                    wv, wd = max(wv, ub_v - lb_v), max(wd, ub_d - lb_d)
            res.append(f"h={h}: value {wv:.3e} decision {wd:.3e}")
        print(line + " | ".join(res), flush=True)
