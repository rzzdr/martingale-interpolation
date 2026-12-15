# Code and data: Sharp Approximation Rates for Fixed and Predictable Martingale Interpolation in Parametric Optimal Stopping

Reproducibility package for the manuscript by Rudr Pratap Singh (submitted to the *SIAM Journal on
Financial Mathematics*). **Licence: all rights reserved; viewing, and running unmodified code to verify
the paper's results, are permitted. Everything else requires written permission. See `LICENSE`.**

The code was written with the AI system Claude (Anthropic, Claude Opus 5.5), as stated in the paper's
"Disclosure on AI Use".

## Environment

- Python 3 with numpy and scipy (matplotlib for figures; torch for the neural baseline in §8.5). Double
  precision throughout.
- Each script runs with `uv run --no-project --with numpy --with scipy [--with matplotlib] python <script> ...`,
  or with any Python environment that has these packages.
- Parallelism in `exact_gap.py`: `PROCS=<n>` (default 8). Peak memory is about 300 MB per process; use
  `PROCS<=4` on a 16 GB machine.

## 1. Exact continuous-state computations (rate evidence)

| Manuscript item | Command | Output | Wall time |
|---|---|---|---|
| Table `tab:exact`, Fig. `fig:exact` (left): Bachelier put, T=2 | `python exact_gap.py bach results/x1_exact_bachelier.txt` | `results/x1_exact_bachelier.txt` | not recorded |
| Table `tab:exact`, Fig. `fig:exact` (right): sequential test, T=3 | `python exact_gap.py sprt results/x2_exact_sprt.txt` | `results/x2_exact_sprt.txt` | about 16 min, 4 procs |
| Table `tab:alpha`: α=1/2 | `python exact_gap.py bach_alpha=0.5 results/x3_alpha_0.5.txt` | `results/x3_alpha_0.5.txt` | not recorded |
| Table `tab:alpha`: α=2 | `python exact_gap.py bach_alpha=2 results/x3_alpha_2.txt` | `results/x3_alpha_2.txt` | not recorded |
| Quadrature-refinement spot check (§8.1) | `python quad_refine_check.py` | `results/x4_quad_refine.txt` | not recorded |
| Skip counterexample (inner-sample corrections dropped) | `python skip_counterexample.py` | `results/x5_skip_counterexample.txt` | seconds |
| Table `tab:gbm` (left): GBM put, σ=0.3, r=0.05, q=0, Δt=1, T=2 | `python exact_gap.py gbm results/x6_exact_gbm.txt` | `results/x6_exact_gbm.txt` | minutes |
| Table `tab:gbm` (right): σ=0.2, q=0.03 | `python exact_gap.py gbm_q results/x7_exact_gbm_q.txt` | `results/x7_exact_gbm_q.txt` | minutes |
| Numerical sanity checks of the GBM lemma inequalities (not part of the proof) | `python gbm_lemma_checks.py` | `results/x8_gbm_lemma_checks.txt` | seconds |
| All tables and figures | `python make_tables.py` (add `--with matplotlib`) | `$MANUSCRIPT_DIR/tables/*.tex`, `$MANUSCRIPT_DIR/figures/*.pdf` (default `../manuscript`) | seconds |

Notes:
- **`t0ok` column.** It records whether `sup|N_{τ*}| < δ_0` holds. Under that condition the reduced one-date
  formula equals the full gap identity. Rows with `t0ok=False` are excluded from slope fits and from the
  crossover calculation. Affected rows: Bachelier at h=0.2 (near, sgn, sgo); GBM q=0 at h=0.2 (near);
  GBM q=0.03 at h=0.2 (all methods). For sgn the reported value is then a lower bound, because the
  omitted date-0 term is nonnegative.
- **Fit window.** The fits use h = 0.2·2^{-j}, j=3..6. j=7 is excluded because the predictable gaps in the
  sequential test reach about 1e-15 there (floating-point cancellation). All local slopes are printed at the
  bottom of each results file.
- **Refinement check.** Subpanel refinement changes results by at most 3e-14 relatively. This does not bound
  cancellation error.
- **Independent cross-checks.** Bachelier: the independently written `crosscheck/semi_analytic_T2.py`
  (log `crosscheck/ax2_semianalytic_T2.txt`; home-directory paths in its warning lines replaced by `~`)
  agrees to five significant digits. GBM: a pathwise Monte Carlo check agreed within about 2 standard
  errors; that script is not included.

## 2. Lattice and Monte Carlo results (§8.3–8.5)

`lattice/rerun_round5.sh` reruns, sequentially, every lattice and Monte Carlo result quoted in the
manuscript. Outputs go to `results/rerun_round5/`, with timestamps and wall times in
`results/rerun_round5/_log.txt`. The logs of the original runs are in `results/original_logs/`.

| Manuscript statement | Command (in `lattice/`) | Rerun output (`results/rerun_round5/`) | Comparison with `results/original_logs/` |
|---|---|---|---|
| §8.3 lattice, sequential test (2401 nodes): worst-case slopes ≈2, mean ≈4 | `exp_sign.py sprt_cost 2401 200000` | `e8_sign_sprt_cost_G2401.txt` | identical, except that the original run also had an h=0.2 row, because it was given an extra h value |
| §8.3 primal lattice break point, GBM | `exp_primal_lattice.py 2401,4801,9601,19201,38401,76801` | `e10_primal_lattice_gbm.txt` | identical. These data do not support a scaling law for the break point, and the manuscript does not claim one |
| §8.3 digital payoff, slope ≈1 | `exp_adv.py digital` | `e6_digital.txt` | identical |
| §8.3 atoms counterexample | `exp_adv.py atoms` | `e6_atoms.txt` | identical |
| §8.3 bounded-support kernel, mean slopes 2.4–2.6 | `exp_models.py unif 2401 100000` | `e4_unif_G2401.txt` | identical |
| §8.4 approximate anchors (CEV, 2401 nodes, 1e5 paths; 4% wins at η=1e-3, independent errors) | `exp_sign_noise.py cev 2401 100000` | `e12_sign_noise_cev.txt` | identical |
| §8.5 multi-dimensional Monte Carlo, gbm and eou, d = 2, 3, 5, 10 | `exp_md.py {gbm,eou} {2,3,5,10} 11 full --nn` | `e9_md_{gbm,eou}_d{2,3,5,10}.txt` | all non-neural rows identical; the COND-NN rows differ in the 3rd–4th significant digit (torch training is not bit-reproducible). The manuscript statements (COND-NN narrowest in 6 of 8 settings; HOM vs per-target solves; factor ≈3 in evaluations) hold for both runs. (up to 20% over the next-best method, 23% over per-target solves) |

"Identical" means identical numerical output after removing wall-clock timings.

## 3. Integrity

`SHA256SUMS` lists the sha256 hash of every file in this repository. Check with `sha256sum -c SHA256SUMS`.
