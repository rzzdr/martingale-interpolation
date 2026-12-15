#!/usr/bin/env bash
# Round 5: rerun every earlier-round numerical result quoted in manuscript §8.3-8.5 (scripts copied verbatim
# from ../../oracle/ on 2026-12-15). Sequential, to keep memory bounded. Outputs: ../results/rerun_round5/
set -u
cd "$(dirname "$0")"
O=../results/rerun_round5
: > $O/_log.txt
R="uv run --no-project --with numpy python"
RT="uv run --no-project --with numpy --with torch python"
run() { local name=$1; shift; echo "### $(date -Is) start $name: $*" >> $O/_log.txt
        local t0=$SECONDS; "$@" > $O/$name.txt 2> $O/$name.err; local rc=$?
        echo "### $(date -Is) end $name rc=$rc wall=$((SECONDS-t0))s" >> $O/_log.txt; }
run e8_sign_sprt_cost_G2401 $R exp_sign.py sprt_cost 2401 200000
run e12_sign_noise_cev      $R exp_sign_noise.py cev 2401 100000
run e6_digital              $R exp_adv.py digital
run e6_atoms                $R exp_adv.py atoms
run e4_unif_G2401           $R exp_models.py unif 2401 100000
run e10_primal_lattice_gbm  $R exp_primal_lattice.py 2401,4801,9601,19201,38401,76801
for m in gbm eou; do for d in 2 3 5 10; do run e9_md_${m}_d$d $RT exp_md.py $m $d 11 full --nn; done; done
echo "### all done" >> $O/_log.txt
