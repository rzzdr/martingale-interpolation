"""E3b: worst-case (over targets) primal interpolation error, exact, grid-convergence check.
usage: uv run --no-project --with numpy python oracle/exp_primal_worst.py MODEL G"""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from chain import model_cev, model_gbm, model_ou_jump  # noqa: E402
from exp_adv import run_family  # noqa: E402

MODEL, G = sys.argv[1], int(sys.argv[2])
ch = {"gbm": model_gbm, "cev": model_cev, "ou": model_ou_jump}[MODEL](G=G)
print(f"{MODEL} G={G}: worst primal interpolation error over 7 targets/cell in [0.9,1.1], exact")
run_family(ch, [0.1, 0.05, 0.025, 0.0125, 0.00625], duals=False)
