"""E10: resolve the falling WORST-CASE primal slopes (lattice-atom hypothesis).

Hypothesis (from the theory): the interpolated rule errs only on a sliver of states of width
w(h) ~ Gamma h^2 / (8 c0) next to each boundary. On a finite grid with spacing ds the chain has atoms:
once w(h) < ds, whether a grid node falls inside the sliver is a lottery in K, so the WORST-case error
over targets behaves like (node mass ~ density*ds) * (Gamma h^2/8) ~ ds*h^2 (slope 2), while the MEAN
over targets keeps slope 4. Prediction: the slope break moves to smaller h as G grows, roughly h* ~ G^{-1/2}.

GBM chain on a uniform log grid; P is applied by FFT convolution with exact per-row normalisation, which
reproduces the dense-matrix chain of chain.model_gbm (same truncation/normalisation) at O(G log G) cost,
so G up to ~80k is cheap.

usage: uv run --no-project --with numpy python oracle/exp_primal_lattice.py G1,G2,... [h-list]
"""
import sys
import time

import numpy as np

GS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2401, 4801, 9601, 19201]
HS = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125]
E, r, sig, T = 12, 0.05, 0.3, 1.0


class ConvGBM:
    def __init__(self, G):
        dt = T / E
        self.G = G
        x = np.linspace(-6 * sig, 6 * sig, G)
        self.S = np.exp(x)
        dx = x[1] - x[0]
        mu, sd = (r - 0.5 * sig**2) * dt, sig * np.sqrt(dt)
        # kernel k[j - i] = exp(-0.5*((x_j - x_i - mu)/sd)^2), offsets -(G-1)..(G-1)
        off = np.arange(-(G - 1), G) * dx
        k = np.exp(-0.5 * ((off - mu) / sd) ** 2)
        self.L = 1 << int(np.ceil(np.log2(3 * G)))
        kk = np.zeros(self.L)
        kk[: 2 * G - 1] = k
        self.kf = np.fft.rfft(kk)
        self.rowsum = self._raw(np.ones(G))
        self.disc = np.exp(-r * dt * np.arange(E + 1))
        self.i0 = G // 2

    def _raw(self, v):
        # (sum_j k[j-i] v_j)_i = correlation; implement via convolution with reversed v
        vv = np.zeros(self.L)
        vv[:self.G] = v[::-1]
        c = np.fft.irfft(np.fft.rfft(vv) * self.kf, self.L)
        # c[n] = sum_m kk[m] vv[n-m]; with m = (j-i)+(G-1), vv index = G-1-j  -> n = 2G-2-i
        return c[2 * self.G - 2 - np.arange(self.G)]

    def P(self, v):
        return self._raw(v) / self.rowsum

    def X(self, m, K):
        return self.disc[m] * np.maximum(K - self.S, 0.0)

    def snell(self, K):
        Z = [None] * (E + 1)
        C = [None] * E
        Z[E] = self.X(E, K)
        for m in range(E - 1, -1, -1):
            C[m] = self.P(Z[m + 1])
            Z[m] = np.maximum(self.X(m, K), C[m])
        return Z, C

    def rule_value(self, K, Chat):
        W = self.X(E, K)
        for m in range(E - 1, -1, -1):
            Xm = self.X(m, K)
            st = (Xm >= Chat[m]) & (Xm > 0)
            W = np.where(st, Xm, self.P(W))
        return W[self.i0]


def selftest():
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from chain import model_gbm
    G = 601
    a, b = ConvGBM(G), model_gbm(G=G)
    v = np.random.default_rng(0).normal(size=G)
    err = np.abs(a.P(v) - b.P @ v).max()
    Za, _ = a.snell(1.0)
    Zb, _ = b.snell(1.0)
    print(f"selftest G={G}: max|P_fft v - P_dense v| = {err:.2e};  V_fft={Za[0][a.i0]:.12f} V_dense={Zb[0][b.i0]:.12f}")


selftest()
t0 = time.time()
for G in GS:
    ch = ConvGBM(G)
    cache = {}

    def anc(k):
        k = round(k, 12)
        if k not in cache:
            cache[k] = ch.snell(k)[1]
        return cache[k]

    ds = (ch.S[ch.i0 + 1] - ch.S[ch.i0 - 1]) / 2
    print(f"\nG={G}: grid spacing at S0 = {ds:.2e}", flush=True)
    worst, mean, wK = [], [], []
    for h in HS:
        errs = []
        for a in np.arange(0.9, 1.1 - 1e-9, h):
            a = round(a, 12)
            b = round(a + h, 12)
            Ca, Cb = anc(a), anc(b)
            for f in np.linspace(0, 1, 9)[1:-1]:
                K = a + f * h
                th = 1 - f
                Z, _ = ch.snell(K)
                Chat = [th * Ca[m] + (1 - th) * Cb[m] for m in range(E)]
                errs.append((Z[0][ch.i0] - ch.rule_value(K, Chat), K))
        e = np.array([x for x, _ in errs])
        worst.append(e.max()); mean.append(e.mean()); wK.append(errs[int(e.argmax())][1])
        zero_frac = np.mean(e <= 1e-15)
        print(f"  h={h:.6f} worst={e.max():.3e} (K={wK[-1]:.5f}) mean={e.mean():.3e} median={np.median(e):.3e} "
              f"frac_exact_zero={zero_frac:.2f}  [{time.time()-t0:.0f}s]", flush=True)
    sw = [np.log2(worst[i] / worst[i + 1]) for i in range(len(HS) - 1)]
    sm = [np.log2(mean[i] / mean[i + 1]) for i in range(len(HS) - 1)]
    print("  worst slopes: " + " ".join(f"{s:.2f}" for s in sw))
    print("  mean  slopes: " + " ".join(f"{s:.2f}" for s in sm))
