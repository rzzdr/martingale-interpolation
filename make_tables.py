"""Build the manuscript tables and figures from repro/results/*.txt (outputs of exact_gap.py).

usage: uv run --no-project --with numpy --with matplotlib python make_tables.py
"""
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
MAN = os.environ.get("MANUSCRIPT_DIR", os.path.join(HERE, "..", "manuscript"))
os.makedirs(os.path.join(MAN, "tables"), exist_ok=True)
os.makedirs(os.path.join(MAN, "figures"), exist_ok=True)

ROW = re.compile(r"h=(\S+)\s+(\S+)\s+worst=(\S+) mean=(\S+) min=(\S+)\s+t0ok=(\w+)")


def load(fn):
    p = os.path.join(RES, fn)
    if not os.path.exists(p):
        return None
    d = {}
    for line in open(p):
        m = ROW.match(line.strip())
        if m:
            h, meth, w, mn, mi, ok = m.groups()
            d.setdefault(meth, []).append((float(h), float(w), float(mn), ok == "True"))
    return d or None


def ls_slope(rows, k=4, col=1, drop_finest=0):
    rows = [r for r in rows if r[3]]
    rows = sorted(rows, key=lambda r: -r[0])
    rows = rows[:len(rows) - drop_finest][-k:]
    x = np.log([r[0] for r in rows])
    y = np.log([r[col] for r in rows])
    return np.polyfit(x, y, 1)[0]


def crossover(d):
    """largest h from which sgn worst < lin worst for all smaller h"""
    # only rows where the reduced formula is exact (t0ok) on both sides
    lin = {r[0]: r[1] for r in d["lin"] if r[3]}
    sgn = {r[0]: r[1] for r in d["sgn"] if r[3]}
    lin = {h: v for h, v in lin.items() if h in sgn}
    hs = sorted(lin, reverse=True)
    best = None
    for h in hs:
        if all(sgn[g] < lin[g] for g in hs if g <= h):
            best = h
            break
    return best


meths = ["near", "lin", "neg", "cubic", "sgn", "sgo"]
pred = {"near": "2", "lin": "3", "neg": "3", "cubic": "3", "sgn": "4", "sgo": "4"}
bach, sprt = load("x1_exact_bachelier.txt"), load("x2_exact_sprt.txt")
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Least-squares slopes of $\log\gap$ against $\log h$ over $h=0.2\cdot2^{-j}$, $j=3,\dots,6$. The finest computed value $j=7$ is excluded because the predictable gaps in the sequential test there are of order $10^{-15}$, at the level of floating-point cancellation in the quadrature. "
         r"``worst'' is the maximum over $\theta\in\{0.1,0.25,0.4,0.5,0.6,0.75,0.9\}$, ``mean'' the average. "
         r"The last row gives the largest $h$ below which \texttt{sgn} beats \texttt{lin} in the worst case at every computed $h$.}\label{tab:exact}",
         r"\begin{tabular}{lccccc}", r"\toprule",
         r" & predicted & \multicolumn{2}{c}{Bachelier put, $T=2$} & \multicolumn{2}{c}{sequential test, $T=3$}\\",
         r"stencil & order & worst & mean & worst & mean\\", r"\midrule"]
for m in meths:
    cells = []
    for d in (bach, sprt):
        if d is None or m not in d:
            cells += ["--", "--"]
        else:
            cells += [f"{ls_slope(d[m], col=1, drop_finest=1):.2f}", f"{ls_slope(d[m], col=2, drop_finest=1):.2f}"]
    lines.append(rf"\texttt{{{m}}} & {pred[m]} & " + " & ".join(cells) + r"\\")
lines.append(r"\midrule")
cx = [f"{crossover(d):g}" if d else "--" for d in (bach, sprt)]
lines.append(rf"\multicolumn{{2}}{{l}}{{crossover $h$}} & \multicolumn{{2}}{{c}}{{{cx[0]}}} & \multicolumn{{2}}{{c}}{{{cx[1]}}}\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(MAN, "tables", "exact_table.tex"), "w").write("\n".join(lines) + "\n")

# alpha table
a05, a2 = load("x3_alpha_0.5.txt"), load("x3_alpha_2.txt")
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Margin-exponent test (Bachelier put, $T=2$, modified law of $S_1$; $\theta\in\{0.25,0.5,0.75\}$). "
     r"Local worst-case slope at the finest pair of $h$ values ($h=0.003125\to0.0015625$) and least-squares slope over the four smallest $h$.}\label{tab:alpha}",
     r"\begin{tabular}{lcccccc}", r"\toprule",
     r" & \multicolumn{3}{c}{$\alpha=1/2$} & \multicolumn{3}{c}{$\alpha=2$}\\",
     r"stencil & predicted & local & LS & predicted & local & LS\\", r"\midrule"]
for m, p05, p2 in (("lin", "2.5", "4"), ("neg", "2.5", "4"), ("sgn", "3", "6")):
    row = [rf"\texttt{{{m}}}"]
    for d, p in ((a05, p05), (a2, p2)):
        if d is None:
            row += [p, "--", "--"]
            continue
        r = sorted(d[m], key=lambda r: -r[0])
        loc = np.log(r[-2][1] / r[-1][1]) / np.log(r[-2][0] / r[-1][0])
        row += [p, f"{loc:.2f}", f"{ls_slope(d[m]):.2f}"]
    L.append(" & ".join(row) + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(MAN, "tables", "alpha_table.tex"), "w").write("\n".join(L) + "\n")

# GBM table (round 5): illustration of the GBM put theorem
g0, gq = load("x6_exact_gbm.txt"), load("x7_exact_gbm_q.txt")
if g0 is not None:
    G = [r"\begin{table}[t]", r"\centering",
         r"\caption{Bermudan put under geometric Brownian motion, $T=2$, $\Delta t=1$, $S_0=K=1$, $r=0.05$. "
         r"Least-squares slopes over $h=0.2\cdot2^{-j}$, $j=3,\dots,6$, as in \cref{tab:exact}. "
         r"Left: $\sigma=0.3$, $q=0$. Right: $\sigma=0.2$, dividend yield $q=0.03$. "
         r"About half of the date-$1$ states are out of the money. "
         r"\Cref{thm:gbm} proves order $4$ for \texttt{sgn}; no order is proved for puts for the other stencils. "
         r"Rows with $\sup|N_{\taus}|\ge\delta_0$ (only $h=0.2$, right) are excluded from the crossover.}\label{tab:gbm}",
         r"\begin{tabular}{lccccc}", r"\toprule",
         r" & predicted & \multicolumn{2}{c}{$\sigma=0.3$, $q=0$} & \multicolumn{2}{c}{$\sigma=0.2$, $q=0.03$}\\",
         r"stencil & order & worst & mean & worst & mean\\", r"\midrule"]
    for m in meths:
        cells = []
        for d in (g0, gq):
            if d is None or m not in d:
                cells += ["--", "--"]
            else:
                cells += [f"{ls_slope(d[m], col=1, drop_finest=1):.2f}", f"{ls_slope(d[m], col=2, drop_finest=1):.2f}"]
        G.append(rf"\texttt{{{m}}} & {'4' if m == 'sgn' else '--'} & " + " & ".join(cells) + r"\\")
    G.append(r"\midrule")
    cx = [f"{crossover(d):g}" if d else "--" for d in (g0, gq)]
    G.append(rf"\multicolumn{{2}}{{l}}{{crossover $h$}} & \multicolumn{{2}}{{c}}{{{cx[0]}}} & \multicolumn{{2}}{{c}}{{{cx[1]}}}\\")
    G += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(MAN, "tables", "gbm_table.tex"), "w").write("\n".join(G) + "\n")

# figures
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

style = {"near": ("#7f7f7f", "v"), "lin": ("#1f77b4", "o"), "neg": ("#2ca02c", "s"), "cubic": ("#9467bd", "D"),
         "sgn": ("#d62728", "^"), "sgo": ("#ff7f0e", "x")}
for d, name in ((bach, "exact_bach"), (sprt, "exact_sprt")):
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    if d is not None:
        for m in meths:
            if m not in d:
                continue
            r = sorted(d[m], key=lambda r: -r[0])
            c, mk = style[m]
            ax.loglog([x[0] for x in r], [x[1] for x in r], marker=mk, color=c, lw=1, ms=4, label=m)
        h = np.array(sorted({x[0] for x in d["lin"]}))
        for p, anchor in ((2, d["near"]), (3, d["lin"]), (4, d["sgn"])):
            r = sorted(anchor, key=lambda r: r[0])
            y0 = r[0][1] * 0.3
            ax.loglog(h, y0 * (h / h[0]) ** p, "k--", lw=0.6)
            ax.text(h[0], y0 * 0.6, f"slope {p}", fontsize=7)
    ax.set_xlabel("$h$")
    ax.set_ylabel("worst-case gap")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(MAN, "figures", name + ".pdf"))
    plt.close(fig)
print("tables and figures written")
