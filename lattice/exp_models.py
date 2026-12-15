"""Experiment E4: exact-anchor rates in non-homogeneous models, UNIFORM (worst target) and MEAN errors.

usage: uv run --no-project --with numpy python oracle/exp_models.py MODEL G [NP]
  MODEL in {gbm, cev, ou, unif}; G grid size; NP Monte Carlo paths for duals (default 200000)
Lower bounds (exact):  tangent | frozen anchor policy | interpolated continuation (p=1)
Upper bounds:          chord (exact) | frozen anchor martingale (MC) | linear martingale interpolation (MC)
                       | boundary-aware HK dual: Doob(max(X(K), C_hat(K))) (MC, uses P at K)
Worst = max over 7 targets per cell and all cells in [0.9, 1.1]; mean = average over the same targets.
For MC columns the reported worst value carries its own standard error.
"""
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from chain import model_cev, model_gbm, model_ou_jump, model_uniform_increments  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "cev"
G = int(sys.argv[2]) if len(sys.argv) > 2 else 2401
NP = int(sys.argv[3]) if len(sys.argv) > 3 else 200000
HS = [0.1, 0.05, 0.025, 0.0125, 0.00625]
SEED = 2026
ch = {"gbm": model_gbm, "cev": model_cev, "ou": model_ou_jump, "unif": model_uniform_increments}[MODEL](G=G)
E = ch.E
t0 = time.time()
cache = {}


def anc(k):
    k = round(k, 12)
    if k not in cache:
        Z, C = ch.snell(k)
        mask = ch.plugin_mask(k, C)
        V, g = ch.rule_value(k, mask)
        cache[k] = dict(Z=Z, C=C, V=Z[0][ch.i0], g=g, mask=mask)
    return cache[k]


print(f"model={MODEL} G={G} E={E} NP={NP} seed={SEED}  V(1.0)={anc(1.0)['V']:.6f}")
print("stop regions contiguous at K=0.9,1.0,1.1:", [ch.stop_region_contiguous(k) for k in (0.9, 1.0, 1.1)])
rng = np.random.default_rng(SEED)
path = ch.paths(NP, rng)
Mc = {}


def Mpath(k):
    k = round(k, 12)
    if k not in Mc:
        Mc[k] = ch.doob_paths(anc(k)["Z"], path)
    return Mc[k]


keys = ["tan", "frz", "int", "chord", "dfrz", "dlin", "dhk"]
rows = []
for h in HS:
    cells = [(round(a, 12), round(a + h, 12)) for a in np.arange(0.9, 1.1 - 1e-9, h)]
    W = {k: (-np.inf, 0.0) for k in keys}; S_ = {k: [] for k in keys}
    for a, b in cells:
        A, B = anc(a), anc(b)
        for f in np.linspace(0, 1, 9)[1:-1]:
            K = a + f * h; th = 1 - f
            ZK, CK = ch.snell(K); VK = ZK[0][ch.i0]
            tan = max(A["V"] + A["g"] * (K - a), B["V"] + B["g"] * (K - b))
            frz = max(ch.rule_value(K, A["mask"])[0], ch.rule_value(K, B["mask"])[0])
            Chat = [th * A["C"][m] + (1 - th) * B["C"][m] for m in range(E)]
            itp = ch.rule_value(K, ch.plugin_mask(K, Chat))[0]
            chord = th * A["V"] + (1 - th) * B["V"]
            near = a if f <= 0.5 else b
            dfrz = ch.dual_stats(K, Mpath(near), path, VK)
            dlin = ch.dual_stats(K, th * Mpath(a) + (1 - th) * Mpath(b), path, VK)
            Zhat = [np.maximum(ch.X(m, K), Chat[m]) for m in range(E)] + [ch.X(E, K)]
            dhk = ch.dual_stats(K, ch.doob_paths(Zhat, path), path, VK)
            vals = dict(tan=(VK - tan, 0), frz=(VK - frz, 0), int=(VK - itp, 0), chord=(chord - VK, 0),
                        dfrz=dfrz, dlin=dlin, dhk=dhk)
            for k, (v, se) in vals.items():
                S_[k].append(v)
                if v > W[k][0]:
                    W[k] = (v, se)
    rows.append((h, W, {k: np.mean(S_[k]) for k in keys}))
    print(f"h={h:.5f} done ({time.time()-t0:.0f}s)", flush=True)

for label, idx in [("WORST over targets", 1), ("MEAN over targets", 2)]:
    print(f"\n{label}:")
    print(f"{'h':>8s} " + " ".join(f"{k:>10s}" for k in keys) + "   (se of worst: dfrz dlin dhk)")
    for h, W, Mn in rows:
        d = W if idx == 1 else Mn
        val = (lambda k: d[k][0]) if idx == 1 else (lambda k: d[k])
        extra = f"   {W['dfrz'][1]:.1e} {W['dlin'][1]:.1e} {W['dhk'][1]:.1e}" if idx == 1 else ""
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
