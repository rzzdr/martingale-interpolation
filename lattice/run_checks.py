"""Executable audit of the APOS blueprint's mathematical claims on exact finite-state models.

Run:  uv run --no-project --with numpy python oracle/run_checks.py
All randomness is seeded (SEED below). Every expectation is an exact finite sum (no Monte Carlo).
A passing check is EVIDENCE on finite instances, not a proof; a failing check is a counterexample.
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from apos_oracle import PathSpace, Tree  # noqa: E402
from sandwich import (  # noqa: E402
    make_adversarial_oracle,
    run_sandwich,
    theory_bound,
    validate_bracket,
)

SEED = 20261215
rng = np.random.default_rng(SEED)
KS = np.linspace(0.7, 1.3, 61)
results = []


def report(name, ok, detail):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


tree = Tree(S0=1.0, r=0.05, sigma=0.3, Tmat=1.0, n=12)
ps = PathSpace(tree)
idx = np.arange(len(ps.prob))


def random_stop(p):
    return [rng.uniform(size=t + 1) < p for t in range(tree.n)] + [np.ones(tree.n + 1, bool)]


def random_mart(scale):
    return ps.predictable_martingale(lambda s, Jp: scale * np.sin(3.0 * Jp[:, -1] + s + rng.normal()))


# ---------------------------------------------------------------- C1/C3: gap >= 0, E[G] = U - L, Var <= R E
pairs = []
for K0 in [0.8, 1.0, 1.2]:
    Z, stop = tree.snell(K0)
    pairs.append((f"opt@{K0}", ps.tau(stop), ps.doob(Z)))
pairs.append(("stop-at-T, M=0", np.full(len(idx), tree.n), np.zeros((len(idx), tree.n + 1))))
for p in [0.1, 0.5]:
    for sc in [0.0, 0.05, 0.3]:
        pairs.append((f"rand p={p} sc={sc}", ps.tau(random_stop(p)), random_mart(sc)))

min_gap, max_id_err, worst_ratio = np.inf, 0.0, 0.0
for name, tau, M in pairs:
    assert ps.martingale_check(M) < 1e-12, name
    for K in KS:
        G = ps.gap_path(tau, M, K)
        min_gap = min(min_gap, G.min())
        U, L = ps.E(ps.dual_path(M, K)), ps.E(ps.primal_path(tau, K))
        max_id_err = max(max_id_err, abs(ps.E(G) - (U - L)))
        EG = ps.E(G)
        var = ps.E(G**2) - EG**2
        RG = G.max()  # tightest valid range for this instance
        if EG > 1e-14:
            worst_ratio = max(worst_ratio, var / (RG * EG))
report("C1 pathwise gap nonnegative", min_gap >= -1e-12, f"min G = {min_gap:.3e}")
report("C1 E[G] = U - L (optional stopping)", max_id_err < 1e-12, f"max |E G - (U-L)| = {max_id_err:.2e}")
report("C3 Var(G) <= R_G E[G]", worst_ratio <= 1 + 1e-12, f"max Var/(R_G E G) = {worst_ratio:.3f}")

# ---------------------------------------------------------------- C2: Lipschitz constant of G in K
Kf = np.linspace(0.5, 1.5, 801)
worst_slope = 0.0
for name, tau, M in pairs:
    Gs = np.array([ps.gap_path(tau, M, K) for K in Kf])  # (nK, P)
    worst_slope = max(worst_slope, (np.abs(np.diff(Gs, axis=0)) / np.diff(Kf)[:, None]).max())
report("C2 G is D_max-Lipschitz for monotone payoffs (blueprint states 2*D_max)", worst_slope <= tree.Dmax + 1e-9,
       f"max pathwise |dG/dK| = {worst_slope:.4f}, D_max = {tree.Dmax}")
# non-monotone convex payoff (straddle): 2D is the right constant there
Xs = lambda K: tree.disc[None, :] * np.abs(K - ps.Spath)
tau0 = np.full(len(idx), tree.n); tau0[ps.Spath[:, 1] > 1] = 1
M0 = np.zeros((len(idx), tree.n + 1))
Gst = np.array([(Xs(K) - M0).max(1) - Xs(K)[idx, tau0] for K in Kf])
sl = (np.abs(np.diff(Gst, axis=0)) / np.diff(Kf)[:, None]).max()
report("C2b straddle family: slope can exceed D_max (so 2D needed for non-monotone families)", sl > tree.Dmax,
       f"max |dG/dK| = {sl:.3f}")

# ---------------------------------------------------------------- C4: Doob martingale is surely optimal
worst = 0.0
for K in KS:
    Z, stop = tree.snell(K)
    M = ps.doob(Z)
    worst = max(worst, np.abs(ps.dual_path(M, K) - Z[0][0]).max(),
                np.abs(ps.gap_path(ps.tau(stop), M, K)).max())
report("C4 Doob martingale: max_t(X-M*) = Z_0 surely and G = 0 surely", worst < 1e-12, f"max dev = {worst:.2e}")

# ---------------------------------------------------------------- C5: zero gap does NOT imply low variance
K = 1.0
Z, stop = tree.snell(K)
Mstar = ps.doob(Z)
tau = ps.tau(stop)
# Weakly optimal martingale: N_t = 1[t>=1] c (1[up_1]-q). It is a martingale (deterministic coefficient).
# At K=1, X_0 = 0 so tau* >= 1 and delta_0 = Z_0 - X_0 = Z_0; choosing c(1-q) <= Z_0 keeps
# X_t - (M*+N)_t <= Z_0 - N_1 = X_tau - (M*+N)_tau for all t, so G = 0 surely while Var(N_1) > 0.
assert (tau >= 1).all()
c = 0.9 * Z[0][0] / (1 - tree.q)
N = np.zeros((len(idx), tree.n + 1))
N[:, 1:] = (c * (ps.ups[:, 0] - tree.q))[:, None]
Mw = Mstar + N
G = ps.gap_path(tau, Mw, K)
Wd = ps.dual_path(Mw, K)
Yp = ps.primal_path(tau, K) - Mw[idx, tau]
var_dual = ps.E(Wd**2) - ps.E(Wd) ** 2
ok = ps.martingale_check(N) < 1e-12 and np.abs(G).max() < 1e-12 and var_dual > 1e-8
report("C5 zero paired gap with non-zero dual/primal-CV variance (weakly optimal martingale)", ok,
       f"max|G|={np.abs(G).max():.1e}, E[dual]-V={ps.E(Wd)-Z[0][0]:.1e}, Var(dual)={var_dual:.3e}, "
       f"Var(primal CV)={ps.E(Yp**2)-ps.E(Yp)**2:.3e}, Var(raw primal)={ps.E(ps.primal_path(tau,K)**2)-ps.E(ps.primal_path(tau,K))**2:.3e}")

# ---------------------------------------------------------------- C6/C7: interpolation and reuse dominate geometry
anchors = np.linspace(0.7, 1.3, 5)
info = {}
for k in anchors:
    Zk, sk = tree.snell(k)
    info[k] = dict(V=Zk[0][0], M=ps.doob(Zk), stop=sk, tau=ps.tau(sk), g=tree.policy_subgradient(sk, k))
viol_chord, viol_tan, tighter_cnt, tot_cnt = 0.0, 0.0, 0, 0
gain_up, gain_low = [], []
for a, b in zip(anchors[:-1], anchors[1:]):
    for K in np.linspace(a, b, 41)[1:-1]:
        al = (b - K) / (b - a)
        Mi = al * info[a]["M"] + (1 - al) * info[b]["M"]
        Uint = ps.E(ps.dual_path(Mi, K))
        chord = al * info[a]["V"] + (1 - al) * info[b]["V"]
        Umin = min(ps.E(ps.dual_path(info[a]["M"], K)), ps.E(ps.dual_path(info[b]["M"], K)))
        VK = tree.V(K)
        tan = max(info[a]["V"] + info[a]["g"] * (K - a), info[b]["V"] + info[b]["g"] * (K - b))
        Lreuse = max(tree.eval_policy(info[a]["stop"], K), tree.eval_policy(info[b]["stop"], K))
        viol_chord = max(viol_chord, Uint - chord)
        viol_tan = max(viol_tan, tan - Lreuse)
        assert Uint >= VK - 1e-12 and Lreuse <= VK + 1e-12
        tot_cnt += 1
        tighter_cnt += Uint < Umin - 1e-12
        if chord - VK > 1e-12:
            gain_up.append((Uint - VK) / (chord - VK))
        if VK - tan > 1e-12:
            gain_low.append((VK - Lreuse) / (VK - tan))
report("C6 interpolated martingale bound <= chord of anchor upper values (joint convexity)", viol_chord <= 1e-12,
       f"max(U_interp - chord) = {viol_chord:.2e}; U_interp < min(U_a,U_b) at {tighter_cnt}/{tot_cnt} pts; "
       f"median (U_int-V)/(chord-V) = {np.median(gain_up):.3f}")
report("C7 reused policy value >= anchor tangent line (decision reuse dominates tangents)", viol_tan <= 1e-12,
       f"max(tangent - L_reuse) = {viol_tan:.2e}; median (V-L_reuse)/(V-tangent) = {np.median(gain_low):.3f}")

# ---------------------------------------------------------------- C8: invalid constructions
K = 1.0
VK = tree.V(K)
Ms = [info[k]["M"] for k in anchors] + [random_mart(0.3) for _ in range(3)]
pathwise_min = ps.E(np.min([ps.dual_path(M, K) for M in Ms], axis=0))
taus = [info[k]["tau"] for k in anchors] + [ps.tau(random_stop(0.3)) for _ in range(3)]
pathwise_max = ps.E(np.max([ps.primal_path(t, K) for t in taus], axis=0))
report("C8a E[min_j max_t(X-M^j)] can fall below V (pathwise dual selection invalid)", pathwise_min < VK - 1e-9,
       f"E[min_j ...] = {pathwise_min:.5f} < V = {VK:.5f}")
report("C8b E[max_i X_tau_i] can exceed V (pathwise policy selection invalid)", pathwise_max > VK + 1e-9,
       f"E[max_i ...] = {pathwise_max:.5f} > V = {VK:.5f}")
Kg = np.linspace(0.7, 1.3, 241)
Umin_curve = np.array([min(ps.E(ps.dual_path(info[0.7]["M"], k)), ps.E(ps.dual_path(info[1.3]["M"], k))) for k in Kg])
sec = np.diff(Umin_curve, 2)
report("C8c min_j U_j can be non-convex in K", sec.min() < -1e-10, f"min second difference = {sec.min():.2e}")


def is_stopping_time(tau):
    """{tau = t} must be determined by the first t moves."""
    for t in range(tree.n + 1):
        key = ps.ups[:, :t] @ (1 << np.arange(t)) if t > 0 else np.zeros(len(idx), dtype=np.int64)
        ev = (tau == t).astype(float)
        mx = np.zeros(key.max() + 1); mn = np.ones(key.max() + 1)
        np.maximum.at(mx, key, ev); np.minimum.at(mn, key, ev)
        if (mx != mn).any():
            return False
    return True


tau_look = ps.Xpath(1.0).argmax(axis=1)
report("C11 harness rejects future-aware 'policy' argmax_t X_t, accepts adapted ones",
       (not is_stopping_time(tau_look)) and is_stopping_time(info[1.0]["tau"]),
       f"lookahead value {ps.E(ps.primal_path(tau_look,1.0)):.4f} vs V {tree.V(1.0):.4f}")

# ---------------------------------------------------------------- C12/C13: law change and biased martingales
worst_rel = np.inf
for r2 in [0.0, 0.10, 0.15]:
    t2 = Tree(S0=1.0, r=r2, sigma=0.3, Tmat=1.0, n=12)
    ps2 = PathSpace(t2)  # same lattice moves u,d; different q and discounting
    for K in KS:
        Z1, _ = tree.snell(K)
        M1 = ps.doob(Z1)  # martingale under the ORIGINAL law only
        U2 = ps2.E((ps2.Xpath(K) - M1).max(axis=1))
        worst_rel = min(worst_rel, U2 - t2.V(K))
report("C12 reusing a martingale across a change of law can break the upper bound", worst_rel < -1e-9,
       f"min_K (U_newlaw - V_newlaw) = {worst_rel:.4f}")
bias_viol = np.inf
for K in KS:
    Z1, _ = tree.snell(K)
    for b in [-0.002, 0.002]:
        Mb = ps.doob(Z1) + b * np.arange(tree.n + 1)[None, :]  # residual with conditional mean b per step
        bias_viol = min(bias_viol, ps.E(ps.dual_path(Mb, K)) - Z1[0][0]) if b > 0 else min(
            bias_viol, ps.E(ps.dual_path(Mb, K)) - Z1[0][0])
report("C13 approximate martingale with biased conditional mean can give invalid 'upper bound'", bias_viol < -1e-9,
       f"min (U_biased - V) = {bias_viol:.5f}")

# ---------------------------------------------------------------- C14: gap identity for M = M* + N
# U(K, M*+N) - V(K) = E[max_t (N_tau* - N_t - delta_t)],  delta_t = Z_0 - X_t + M*_t >= 0,  delta_tau* = 0
worst_id, worst_ub = 0.0, -np.inf
for K in [0.8, 1.0, 1.2]:
    Z, stop = tree.snell(K)
    Ms_, tau_ = ps.doob(Z), ps.tau(stop)
    dl = Z[0][0] - (ps.Xpath(K) - Ms_)
    for sc in [0.01, 0.05, 0.3]:
        N = random_mart(sc)
        lhs = ps.E(ps.dual_path(Ms_ + N, K)) - Z[0][0]
        Ntau = N[idx, tau_][:, None]
        rhs = ps.E((Ntau - N - dl).max(axis=1))
        worst_id = max(worst_id, abs(lhs - rhs))
        worst_ub = max(worst_ub, lhs - ps.E((-N).max(axis=1)))  # bound U - V <= E max_t(-N_t)
report("C14 dual-gap identity U-V = E[max_t(N_tau*-N_t-delta_t)] and U-V <= E[max_t(-N_t)]",
       worst_id < 1e-12 and worst_ub <= 1e-12, f"identity err {worst_id:.1e}; max(U-V - E max(-N)) = {worst_ub:.2e}")

# ---------------------------------------------------------------- C15: joint convexity with NON-optimal martingales
viol = -np.inf
for _ in range(20):
    Ma, Mb = random_mart(0.2), random_mart(0.2)
    a_, b_ = sorted(rng.uniform(0.7, 1.3, size=2))
    for th in np.linspace(0, 1, 11):
        K = th * a_ + (1 - th) * b_
        lhs = ps.E(ps.dual_path(th * Ma + (1 - th) * Mb, K))
        rhs = th * ps.E(ps.dual_path(Ma, a_)) + (1 - th) * ps.E(ps.dual_path(Mb, b_))
        viol = max(viol, lhs - rhs)
report("C15 U(th a+(1-th) b, th Ma+(1-th) Mb) <= th U(a,Ma)+(1-th) U(b,Mb) for arbitrary martingales",
       viol <= 1e-12, f"max violation {viol:.2e}")

# ---------------------------------------------------------------- C9: inexact sandwich query scaling
from math import erf, exp, log, sqrt  # noqa: E402


def bs_put(K, S0=1.0, r=0.05, sig=0.3, T=1.0):
    K = np.asarray(K, float)
    d1 = (np.log(S0 / K) + (r + 0.5 * sig**2) * T) / (sig * sqrt(T))
    d2 = d1 - sig * sqrt(T)
    Phi = lambda x: 0.5 * (1 + np.vectorize(erf)(x / sqrt(2)))
    return K * exp(-r * T) * Phi(-d2) - S0 * Phi(-d1)


def kinked(K):
    K = np.asarray(K, float)
    return np.maximum.reduce([0.0 * K, 0.3 * (K - 0.8), 0.9 * (K - 1.0) + 0.06, 0.95 * (K - 1.25) + 0.285]) + 0.02 * (K - 0.7) ** 2  # slope <= 0.974 <= D


lo, hi, D = 0.7, 1.3, 1.0
print("\nC9 inexact sandwich: queries (median over 20 adversarial seeds) vs proof bound, W=0.6, D=1")
print(f"{'fn':8s} {'eps':>8s} {'eta':>9s} {'exact':>6s} {'adv_med':>7s} {'adv_max':>7s} {'bound':>6s} {'valid':>5s}")
all_ok = True
for fname, V in [("bs_put", bs_put), ("kinked", kinked)]:
    for eps in [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]:
        for eta in [0.0, eps / 8]:
            qe = run_sandwich(make_adversarial_oracle(V, lo, hi, D, 0.0, rng, mode="exact"), lo, hi, eps)[0]
            qs, valid = [], True
            for s in range(20):
                orc = make_adversarial_oracle(V, lo, hi, D, eta, np.random.default_rng(SEED + s), mode="random")
                q, nodes, fw, _ = run_sandwich(orc, lo, hi, eps)
                su, sl_, mw = validate_bracket(nodes, V, lo, hi, n=20001)
                valid &= (su >= -1e-9) and (sl_ >= -1e-7) and (mw <= eps + 1e-9)
                qs.append(q)
            bnd = theory_bound(D, hi - lo, eps, eta)
            all_ok &= valid and max(qs) <= bnd
            print(f"{fname:8s} {eps:8.0e} {eta:9.2e} {qe:6d} {int(np.median(qs)):7d} {max(qs):7d} {bnd:6d} {str(valid):>5s}")
report("C9 inexact sandwich: bracket valid, width <= eps, queries <= proof bound", all_ok, "see table")

print("\nSUMMARY:", sum(ok for _, ok in results), "/", len(results), "checks passed")
