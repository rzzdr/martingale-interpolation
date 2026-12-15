"""Counterexample: skipping inner-sample corrections based on the realised next state breaks the martingale property.

One step, S_u ~ N(0,1) given F_{u-1}, r(y) = y, inner mean Y = mean of 4 independent N(0,1) draws.
The increment 1{S_u in B}(r(S_u) - Y) with B = (0, inf) has conditional mean E[S 1{S>0}] = 1/sqrt(2 pi) != 0.
Predictable inclusion and an independent coin with inverse-probability weighting keep mean zero.
usage: uv run --no-project --with numpy python skip_counterexample.py
"""
import numpy as np

rng = np.random.default_rng(1)
n = 4_000_000
S = rng.standard_normal(n)
Y = rng.standard_normal((n, 4)).mean(1)
cases = {
    "skip on realised S_u": np.where(S > 0, S - Y, 0.0),
    "predictable inclusion (w=0.5)": 0.5 * (S - Y),
    "independent coin p=0.3 + IPW": np.where(rng.random(n) < 0.3, (S - Y) / 0.3, 0.0),
}
for name, x in cases.items():
    print(f"{name:32s} mean={x.mean():+.4f}  se={x.std() / np.sqrt(n):.4f}")
print("theory (skip case): 1/sqrt(2 pi) =", 1 / np.sqrt(2 * np.pi))
