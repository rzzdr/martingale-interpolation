# Spot check: doubling Gauss-Legendre subpanels (nsub 4 -> 8) in exact_gap.gap. Output: results/x4_quad_refine.txt
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact_gap import *
for name,M in (("bach",Bachelier()),("sprt",SPRT())):
    for h in (0.05,0.00625):
        for meth in ("lin","sgn"):
            th=0.4; K=1.0; a=K-(1-th)*h
            g4=gap(M,K,a,h,meth,nsub=4)[0]; g8=gap(M,K,a,h,meth,nsub=8)[0]
            print(name,h,meth,g4,g8,abs(g8-g4)/g8, flush=True)
