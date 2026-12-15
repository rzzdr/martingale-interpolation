"""Inexact-oracle sandwich (blueprint Sec. 5.3) with an adversarial oracle.

Oracle contract at query k (blueprint Sec. 5.2):
  u_k >= V(k);  l_k(K) = a_k + g_k (K-k) <= V(K) for all K in domain;  g_k in [0, D];  u_k - a_k <= eta.
Algorithm: chord through (a,u_a),(b,u_b) is the upper bound on [a,b]; max(l_a,l_b) the lower bound;
bisect every cell whose max bracket width exceeds eps (dyadic refinement).
"""
from __future__ import annotations

import math

import numpy as np


def cell_width(a, b, oa, ob):
    """Exact max over [a,b] of chord(K) - max(l_a(K), l_b(K)); the difference is concave."""
    ua, aa, ga = oa
    ub, ab, gb = ob
    h = b - a
    chord = lambda K: ua + (ub - ua) * (K - a) / h
    low = lambda K: max(aa + ga * (K - a), ab + gb * (K - b))
    cands = [a, b]
    if gb != ga:
        Kx = (ab - gb * b - aa + ga * a) / (ga - gb)
        if a < Kx < b:
            cands.append(Kx)
    return max(chord(K) - low(K) for K in cands)


def run_sandwich(oracle, lo, hi, eps, max_queries=10**6):
    """Dyadic bisection. Returns (num_queries, nodes dict, final max width, levels split count)."""
    nodes = {lo: oracle(lo), hi: oracle(hi)}
    q = 2
    frontier = [(lo, hi, 0)]
    split_per_level = {}
    final_width = 0.0
    while frontier:
        new = []
        for a, b, lev in frontier:
            w = cell_width(a, b, nodes[a], nodes[b])
            if w > eps:
                m = 0.5 * (a + b)
                nodes[m] = oracle(m)
                q += 1
                split_per_level[lev] = split_per_level.get(lev, 0) + 1
                new += [(a, m, lev + 1), (m, b, lev + 1)]
                if q > max_queries:
                    raise RuntimeError("query cap exceeded")
            else:
                final_width = max(final_width, w)
        frontier = new
    return q, nodes, final_width, split_per_level


def theory_bound(D, W, eps, eta):
    """2 + sum_l min(2^l, 2 D W 2^{-l} / (4 eps - 10 eta)) from the blueprint's proof."""
    assert 4 * eps - 10 * eta > 0
    c = 2 * D * W / (4 * eps - 10 * eta)
    tot, l = 2, 0
    while c * 2.0**-l >= 1:  # a level with bound < 1 has no split cells, nor do deeper levels
        tot += min(2**l, math.floor(c * 2.0**-l))
        l += 1
    return tot


def make_adversarial_oracle(V, lo, hi, D, eta, rng, grid_n=20001, mode="random"):
    """Return oracle(k) producing a VALID but adversarially loose (u, a, g) triple.

    u = V(k) + e_u, a = V(k) - e_a with e_u + e_a <= eta, slope chosen at an extreme of the set of
    slopes for which the line through (k, a) stays below V on the whole domain (computed on a fine grid,
    shrunk by a safety margin)."""
    grid = np.linspace(lo, hi, grid_n)
    Vg = V(grid)

    def oracle(k):
        Vk = float(V(np.array([k]))[0])
        if mode == "exact":
            e_u = e_a = 0.0
        else:
            tot = eta * (rng.uniform(0.5, 1.0) if mode == "random" else 1.0)
            frac = rng.uniform() if mode == "random" else 0.5
            e_u, e_a = tot * frac, tot * (1 - frac)
        a = Vk - e_a - 1e-12
        left = grid < k - 1e-12
        right = grid > k + 1e-12
        g_lo = np.max((a - Vg[left]) / (k - grid[left])) if left.any() else 0.0
        g_hi = np.min((Vg[right] - a) / (grid[right] - k)) if right.any() else D
        g_lo, g_hi = max(g_lo, 0.0), min(g_hi, D)
        # safety margin for grid discretisation
        span = g_hi - g_lo
        g_lo2, g_hi2 = g_lo + 1e-9 * (1 + abs(span)), g_hi - 1e-9 * (1 + abs(span))
        if g_hi2 < g_lo2:
            g = 0.5 * (g_lo + g_hi)
        elif mode == "exact":
            g = 0.5 * (g_lo2 + g_hi2)
        else:
            g = g_lo2 if rng.uniform() < 0.5 else g_hi2
        return (Vk + e_u, a, g)

    return oracle


def validate_bracket(nodes, V, lo, hi, n=200001):
    """Check lower <= V <= upper on a fine grid using the final cells. Returns (min slack upper, min slack lower, max width)."""
    ks = sorted(nodes)
    K = np.linspace(lo, hi, n)
    Vk = V(K)
    idx = np.clip(np.searchsorted(ks, K, side="right") - 1, 0, len(ks) - 2)
    a = np.array(ks)[idx]
    b = np.array(ks)[idx + 1]
    ua = np.array([nodes[x][0] for x in a]); ub = np.array([nodes[x][0] for x in b])
    aa = np.array([nodes[x][1] for x in a]); ab = np.array([nodes[x][1] for x in b])
    ga = np.array([nodes[x][2] for x in a]); gb = np.array([nodes[x][2] for x in b])
    up = ua + (ub - ua) * (K - a) / (b - a)
    low = np.maximum(aa + ga * (K - a), ab + gb * (K - b))
    return float((up - Vk).min()), float((Vk - low).min()), float((up - low).max())
