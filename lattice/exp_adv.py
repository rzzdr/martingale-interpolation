"""Experiment E6: adversarial regimes for the decision-interpolation rates.

usage: uv run --no-project --with numpy python oracle/exp_adv.py {digital|atoms|fineexercise}

digital      : discontinuous, non-convex payoff family X = 1{S<K} on the GBM chain. Primal (plug-in) and both
               duals. Chord/tangent are not valid certificates here (non-convex) and are omitted.
atoms        : CRR lattice (probability atoms, piecewise-linear V). Exact chord vs linear-martingale dual per
               cell, showing that slopes measured at h >> lattice spacing are a transient continuum regime and that
               for h << spacing errors are 0 in kink-free cells and O(h) (both methods) in kink cells.
fineexercise : GBM chain with E = 12, 24, 48 exercise dates: primal interpolation constant blows up as the
               exercise grid refines (smooth fit destroys transversality), as predicted.
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from chain import Chain, model_gbm  # noqa: E402

which = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else ""
rng = np.random.default_rng(7)


def run_family(ch, HS, lo=0.9, hi=1.1, ntg=7, NP=100000, duals=True, convex=True):
    E = ch.E
    path = ch.paths(NP, rng) if duals else None
    cache = {}

    def anc(k):
        k = round(k, 12)
        if k not in cache:
            Z, C = ch.snell(k)
            cache[k] = (Z, C, ch.doob_paths(Z, path) if duals else None)
        return cache[k]

    out = []
    for h in HS:
        w = dict(int=0.0, chord=0.0, dlin=0.0, dhk=0.0)
        for a in np.arange(lo, hi - 1e-9, h):
            a = round(a, 12); b = round(a + h, 12)
            (Za, Ca, Ma), (Zb, Cb, Mb) = anc(a), anc(b)
            for f in np.linspace(0, 1, ntg + 2)[1:-1]:
                K = a + f * h; th = 1 - f
                ZK, CK = ch.snell(K); VK = ZK[0][ch.i0]
                Chat = [th * Ca[m] + (1 - th) * Cb[m] for m in range(E)]
                w["int"] = max(w["int"], VK - ch.rule_value(K, ch.plugin_mask(K, Chat))[0])
                if convex:
                    w["chord"] = max(w["chord"], th * Za[0][ch.i0] + (1 - th) * Zb[0][ch.i0] - VK)
                if duals:
                    w["dlin"] = max(w["dlin"], ch.dual_stats(K, th * Ma + (1 - th) * Mb, path, VK)[0])
                    Zh = [np.maximum(ch.X(m, K), Chat[m]) for m in range(E)] + [ch.X(E, K)]
                    w["dhk"] = max(w["dhk"], ch.dual_stats(K, ch.doob_paths(Zh, path), path, VK)[0])
        out.append((h, w))
        print(f"  h={h:.5f} " + " ".join(f"{k}={v:.3e}" for k, v in w.items()), flush=True)
    for (h1, w1), (h2, w2) in zip(out[:-1], out[1:]):
        print(f"  slope {h1:.4f}->{h2:.4f}: " + " ".join(
            f"{k}={np.log2(w1[k]/w2[k]):.2f}" if w1[k] > 0 and w2[k] > 0 else f"{k}=n/a" for k in w1))
    return out


if which == "digital":
    base = model_gbm(G=2401)
    ch = Chain(base.S, base.P, base.disc, base.i0, lambda K, S: (S < K).astype(float))
    print("digital payoff 1{S<K}, GBM chain G=2401, worst over targets in [0.9,1.1]")
    run_family(ch, [0.1, 0.05, 0.025, 0.0125], convex=False)

elif which == "atoms":
    E, m, sig, r, T = 12, 20, 0.3, 0.05, 1.0
    N = E * m; dt = T / N
    u = np.exp(sig * np.sqrt(dt)); q = (np.exp(r * dt) - 1 / u) / (u - 1 / u)
    idx = np.arange(-N, N + 1); S = u ** idx; G = len(S)
    B = np.zeros((G, G))
    B[np.arange(G - 1), np.arange(1, G)] = q; B[np.arange(1, G), np.arange(G - 1)] = 1 - q
    B[0, 0] += 1 - q; B[-1, -1] += q  # reflecting edges, unreachable from S0 within N steps
    P = np.linalg.matrix_power(B, m)
    ch = Chain(S, P, np.exp(-r * T / E * np.arange(E + 1)), N, lambda K, S: np.maximum(K - S, 0))
    print(f"CRR lattice: E={E} exercise dates, {m} sub-steps each, node log-spacing {np.log(u):.4f}")
    run_family(ch, [0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125, 0.0015625], NP=200000)

elif which == "fineexercise":
    for E in [12, 24, 48]:
        ch = model_gbm(G=2401, E=E)
        print(f"GBM chain E={E}: primal interpolation error (worst), exact")
        out = run_family(ch, [0.1, 0.05, 0.025, 0.0125], duals=False)
