#!/bin/bash
# AIM-E ladders with the solver tolerance matched throughout.
#
# The production AIM-E ladders run the AIM's forward solve and both
# equilibrations at write_mbe_feb's etol 1e-8 BFGS.  That is fine for the
# fixed-mass curve but not for the mass-balance one: linearised about
# J = J_o the two mass factors have tangents of opposite sign,
# dchi/deps = -1 against +phi_e/phi_c0 (1.5 on the aorta, 2.0 on the
# cylinder), so the same energy tolerance buys a different displacement
# accuracy and the mass-balance curve floors -- 6.5e-9 mm on the aorta,
# 2.2e-7 mm on the heart -- where the fixed-mass one keeps tracking the AIM
# residual.  The floor is the solver, not the model: the two mass laws share
# a fixed point exactly (both factors are 1 at J = J_o, which holds pointwise
# where AIM-E lands).  Matching the tolerance removes it; on the cylinder the
# mass-balance curve then tracks to 7.23e-12 and agrees with fixed mass to
# 0.5 %.
#
# Mass balance is what a G&R simulation run after the prestressing actually
# does -- elastin does not turn over, the turning-over families take up what
# it leaves -- so it is the curve the figures should carry, which is why the
# ladders have to be measured at a tolerance that can resolve it.
#
#   ./launch_tight.sh aorta130 heart
#
# 130 mmHg only: that is the pressure PRESETS['aorta'] carries and the one
# the manuscript states, and the figures draw nothing else.
set -eu
# The jobs import whatever is in REPO when they START, which can be hours after
# they were submitted, and every checkout syncs to the same default folder.  A
# sync from another checkout in between swaps the code under a queued run: the
# first uniform-mesh rerun waited 8 h and ran on the old mesh that way.  For
# uncommitted code, sync to a folder of its own and point REPO at it.
REPO=${REPO:-/home/mp2685/repos/Prestress}
S=/nfs/roberts/scratch/pi_mp2685/mp2685/Prestress
MKL=/apps/software/system/software/imkl/2024.2.0
PRE="source /etc/profile.d/modules.sh; module load Python/3.12.3-GCCcore-13.3.0; \
export LD_LIBRARY_PATH=$MKL/compiler/2024.2/lib:$MKL/mkl/2024.2/lib/intel64:\$LD_LIBRARY_PATH; \
export FEBIO_EXE=/home/mp2685/repos/FEBio/cbuild/bin/febio4; \
export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK; \
export PYTHONUNBUFFERED=1; cd $REPO"
PY=/home/mp2685/venvs/prestress/bin/python

NIT=${NIT:-48}

# The AIM phase is the gate -- it is serial in its iterates and the array
# waits on it -- so cores spent there buy wall clock directly.  Two aorta AIM
# iterates, scripts/bench_threads.sh:
#
#     threads    wall   speedup   efficiency
#          8     266s     1.00x        100%
#         16     183s     1.45x         73%
#         32     136s     1.96x         49%
#         64     107s     2.48x         31%
#
# Read it with some salt: Slurm put each count on a different node and the
# 32/64 runs landed on a-nodes against c-nodes for 8/16, so part of that
# curve is hardware, not threading.  The shape is the same either way --
# sublinear, and flattening.  32 is where it still roughly halves the AIM for
# cores the partition will actually hand over promptly.
#
# The array is the opposite case: 48 independent tasks, throughput not
# latency.  At 8 cores each it needs 384 cores to run in one wave; at 16 it
# needs 768, and on a partition this contended a second wave costs more than
# the 1.45x per task buys back.  It stays at 8.
AIM_CPUS=${AIM_CPUS:-32}
EQ_CPUS=${EQ_CPUS:-8}
# Tight, but reachable.  rtol is the only one of the four that has to move
# off 1e-16, and it moves one decade.  It is relative to the step's initial
# residual, so the limit it runs into is relative too and the same for every
# geometry: double precision floors the residual at about 6e-16 of R0 (the
# aorta, R0 = 3.1e+04, oscillates at 1.9e-11).  rtol 1e-16 asks for less than
# that and cannot be met, so every step burns its 200 reformations, retries
# smaller and dies -- which is how the first aorta attempt spent 45 minutes.
# rtol 1e-15 clears the floor by 1.6x on the aorta and by more on the heart
# (R0 = 6.6e+02) and the cylinder, both of which start from a smaller
# residual.  etol is not the binding criterion anywhere: the aorta was
# meeting it four decades over, energy 1.9e-18 against 5.8e-14 required.
#
# Reaching for more is not free accuracy, it is no answer at all, and giving
# up accuracy costs more than it looks: at rtol 1e-14 the cylinder's
# mass-balance curve floors at 5.5e-10 mm where at 1e-16 it reaches
# 7.2e-12 -- two decades of displacement for two decades of residual,
# because the mass-balance mixture has a nearly neutral volumetric mode.
TOL="--etol 1e-16 --rtol 1e-15 --min-residual 1e-16 --max-ups 0"
DEEP="--thresholds 1e-12 --max-iter $NIT"

aorta() {                       # $1 = pressure in mmHg
  local P=$1 O=output/aorta_k1_p${1}_tight
  local A B C
  A=$(sbatch --parsable -p day -c $AIM_CPUS --mem=64G -t 24:00:00 -J ao${P}Ta \
      -o $S/ao${P}_tight_aim_%j.log \
      --wrap "$PRE; $PY scripts/run_aorta_equilibrated.py --phase aim --aim mbe \
              --k-outer 1 --pressure-mmhg $P $DEEP $TOL --outdir $O")
  B=$(sbatch --parsable --dependency=afterok:$A --array=1-$NIT -p day -c $EQ_CPUS \
      --mem=64G -t 24:00:00 -J ao${P}Te -o $S/ao${P}_tight_eq_%A_%a.log \
      --wrap "$PRE; $PY scripts/run_aorta_equilibrated.py --phase equil \
              --iterate \$SLURM_ARRAY_TASK_ID --k-outer 1 \
              --pressure-mmhg $P $DEEP $TOL --outdir $O")
  C=$(sbatch --parsable --dependency=afterany:$B -p day -c 2 --mem=16G -t 0:30:00 \
      -J ao${P}Tc -o $S/ao${P}_tight_collect_%j.log \
      --wrap "$PRE; $PY scripts/run_aorta_equilibrated.py --phase collect \
              --k-outer 1 --pressure-mmhg $P $DEEP $TOL --outdir $O")
  echo "aorta ${P} tight: aim $A -> equil $B -> collect $C  ($O)"
}

heart() {
  local O=output/heart_tight N=${HEART_NIT:-24}
  local A B C
  A=$(sbatch --parsable -p day -c $AIM_CPUS --mem=120G -t 24:00:00 -J htTa \
      -o $S/heart_tight_aim_%j.log \
      --wrap "$PRE; $PY scripts/run_heart_equilibrated.py --phase aim --aim mbe \
              --homeostasis diastasis --thresholds 1e-12 \
              --max-iter $N $TOL --outdir $O")
  B=$(sbatch --parsable --dependency=afterok:$A --array=1-$N -p day -c $EQ_CPUS \
      --mem=120G -t 24:00:00 -J htTe -o $S/heart_tight_eq_%A_%a.log \
      --wrap "$PRE; $PY scripts/run_heart_equilibrated.py --phase equil \
              --iterate \$SLURM_ARRAY_TASK_ID \
              --homeostasis diastasis --thresholds 1e-12 --max-iter $N \
              $TOL --outdir $O")
  C=$(sbatch --parsable --dependency=afterany:$B -p day -c 2 --mem=32G -t 0:30:00 \
      -J htTc -o $S/heart_tight_collect_%j.log \
      --wrap "$PRE; $PY scripts/run_heart_equilibrated.py --phase collect \
              --homeostasis diastasis --thresholds 1e-12 \
              --max-iter $N $TOL --outdir $O")
  echo "heart tight: aim $A -> equil $B -> collect $C  ($O)"
}

# The same two AIMs with the families stiffening instead of held at sigma_h.
# The cylinder with Latorre's parameters cannot be solved under Eq. 3, and the
# paper is to run one method on all three cases.  The fixed point does not
# depend on the choice, so "check" starts each AIM at the stored answer of the
# Eq. 3 run and takes one step: the residual has to come back at that run's own
# floor, 2.7e-9 mm on the aorta and 1.0e-10 on the heart.  "aim" then runs from
# the image, for Fig. 3.  REF is where the Eq. 3 runs are.
stiff () {                      # $1 = check | aim
  local REF=${REF:-/nfs/roberts/scratch/pi_mp2685/mp2685/Prestress/output}
  local L=${L:-$S} N T J
  local Q="-p ${PART:-priority} -A ${ACCT:-prio_mp2685} -q ${ACCT:-prio_mp2685}"
  local FL="--phase aim --aim mbe --fiber-law constitutive --thresholds 1e-12"
  for c in aorta heart; do
    local X="" M=64G D="scripts/run_aorta_equilibrated.py --k-outer 1 --pressure-mmhg 130"
    local R=$REF/aorta_k1_p130_tight
    N=48; T=8:00:00
    if [ $c = heart ]; then
      M=120G; N=24; T=16:00:00; R=$REF/heart_tight
      D="scripts/run_heart_equilibrated.py --homeostasis diastasis"
    fi
    if [ "$1" = check ]; then
      N=1; T=1:00:00; X="--start-from $R/iterates.npz"
    fi
    J=$(sbatch --parsable $Q -c $AIM_CPUS --mem=$M -t $T -J st_${c}_$1 \
        -o $L/stiff_${c}_$1_%j.log \
        --wrap "$PRE; $PY $D $FL --max-iter $N $TOL $X \
                --outdir output/${c}_stiff_$1")
    echo "stiffening fibers, $c $1: $J -> output/${c}_stiff_$1"
  done
}

# Fig. 3's bottom row for those iterates: each one loaded under Eq. 3 and left
# to settle, as in aorta() and heart(), then the rows collected.  Fig. 3 stops
# at iteration 40 on the aorta and 15 on the heart.  At most 16 at a time.
stiffequil () {                 # $1 = aorta | heart
  local L=${L:-$S} O=output/${1}_stiff_aim N=40 M=64G B C D
  local Q="-p ${PART:-priority} -A ${ACCT:-prio_mp2685} -q ${ACCT:-prio_mp2685}"
  D="scripts/run_aorta_equilibrated.py --k-outer 1 --pressure-mmhg 130"
  if [ $1 = heart ]; then
    N=15; M=120G; D="scripts/run_heart_equilibrated.py --homeostasis diastasis"
  fi
  B=$(sbatch --parsable $Q --array=1-$N%16 -c $EQ_CPUS --mem=$M -t 8:00:00 \
      -J se_$1 -o $L/stiff_$1_eq_%A_%a.log \
      --wrap "$PRE; $PY $D --phase equil --iterate \$SLURM_ARRAY_TASK_ID \
              $TOL --outdir $O")
  C=$(sbatch --parsable $Q --dependency=afterany:$B -c 2 --mem=32G -t 0:30:00 \
      -J sc_$1 -o $L/stiff_$1_collect_%j.log \
      --wrap "$PRE; $PY $D --phase collect $TOL --outdir $O")
  echo "stiffening fibers, $1: equil $B (1-$N) -> collect $C  ($O)"
}

# All three cases with one set of settings, for the paper.  Same AIM on each:
# the mixture as forward model with stiffening fibres, IQN-ILS with a window of
# 15 after ten Aitken iterations (beta in [0.05, 2]), from the imaged geometry,
# 10 load steps with FEBio's auto stepper, the solver tolerances of TOL, run to
# SAME_NIT iterations.  The mouse aorta needs the Aitken start: from its imaged
# geometry IQN-ILS ends within six iterations on a configuration FEBio cannot
# load (scripts/mouse_dta.py runs, 2026-12-17), and the other two take it too
# so that nothing differs.  The aorta and the heart then equilibrate every
# iterate under Eq. 3; the mouse aorta does not, since it collapses there even
# from the converged answer (inner radius 0.17 against 0.647 mm, with and
# without mass balance), which is Eq. 30's -156 kPa.
#
#   REPO=/home/mp2685/repos/Prestress-<name> ./launch_tight.sh same-cylinder same-aorta same-heart
# NOT the paper's runs.  These targets use ten Aitken updates and then IQN-ILS,
# all from the imaged geometry; the paper uses Aitken with Anderson acceleration
# (Section 2.4) and starts the mouse aorta from the thin-wall solution, which
# launch_cylinder.sh fig2 and the stiff targets above run (manuscript/README.md).
# Anderson cannot start the mouse aorta from the image (docs/cylinder_vs_heart.md).
same () {                       # $1 = cylinder | aorta | heart
  local L=${L:-$S} N=${SAME_NIT:-60} O=output/${1}_same M=64G T=${SAME_TIME:-24:00:00} D A B C
  local Q="-p ${PART:-priority} -A ${ACCT:-prio_mp2685} -q ${ACCT:-prio_mp2685}"
  local AIMF="--aim mbe --fiber-law constitutive --qn iqn-ils --anderson 15 \
      --aitken-first 10 --beta-max 2 --thresholds 1e-12 --max-iter $N --n-steps 10 $TOL"
  # The equilibration of every iterate, the same for all three: held where
  # the AIM's forward solve left it, let go gradually with each family at
  # sigma_h, the release converged relative to the load, and the plugin's
  # unsymmetrised tangent, which the mass-balance law needs
  # (docs/cylinder_vs_heart.md).  The mouse aorta cannot be ramped: its
  # ramp passes a limit load and collapses.
  local EQF="--equil-start forward --equil-release fade --release-rtol 1e-15 \
      --full-tangent"
  if [ $1 = cylinder ]; then
    # the mesh study as well, so that no cylinder result in the paper has
    # other settings; n_r = 8 is the one the figures show, and only its
    # iterates are equilibrated (Fig. 3, bottom)
    local n c P
    for n in ${SAME_NRS:-3 4 6 8}; do
      c=$AIM_CPUS; [ $n -lt 8 ] && c=8
      P="scripts/run_cylinder_equilibrated.py --model mouse --n-r $n"
      A=$(sbatch --parsable $Q -c $c --mem=$M -t $T -J sm_cyl_r$n \
          -o $L/same_cylinder_r${n}_aim_%j.log \
          --wrap "$PRE; $PY $P --phase aim $AIMF --outdir ${O}_r$n")
      echo "same settings, cylinder n_r = $n: aim $A  (${O}_r$n)"
      [ $n = ${SAME_FIG_NR:-8} ] || continue
      B=$(sbatch --parsable $Q --dependency=afterok:$A --array=1-$N%16 \
          -c $EQ_CPUS --mem=$M -t 8:00:00 -J sm_cyl_eq \
          -o $L/same_cylinder_r${n}_eq_%A_%a.log \
          --wrap "$PRE; $PY $P --phase equil --iterate \$SLURM_ARRAY_TASK_ID \
                  $AIMF $EQF --outdir ${O}_r$n")
      C=$(sbatch --parsable $Q --dependency=afterany:$B -c 2 --mem=32G \
          -t 0:30:00 -J sm_cyl_col -o $L/same_cylinder_r${n}_collect_%j.log \
          --wrap "$PRE; $PY $P --phase collect $AIMF --outdir ${O}_r$n")
      echo "  equil $B (1-$N) -> collect $C"
    done
    return
  fi
  case $1 in
    aorta)    D="scripts/run_aorta_equilibrated.py --k-outer 1 --pressure-mmhg 130" ;;
    heart)    D="scripts/run_heart_equilibrated.py --homeostasis diastasis"; M=120G ;;
  esac
  A=$(sbatch --parsable $Q -c $AIM_CPUS --mem=$M -t $T -J sm_${1}_aim \
      -o $L/same_${1}_aim_%j.log \
      --wrap "$PRE; $PY $D --phase aim $AIMF --outdir $O")
  B=$(sbatch --parsable $Q --dependency=afterok:$A --array=1-$N%16 -c $EQ_CPUS \
      --mem=$M -t 8:00:00 -J sm_${1}_eq -o $L/same_${1}_eq_%A_%a.log \
      --wrap "$PRE; $PY $D --phase equil --iterate \$SLURM_ARRAY_TASK_ID \
              $AIMF $EQF --outdir $O")
  C=$(sbatch --parsable $Q --dependency=afterany:$B -c 2 --mem=32G -t 0:30:00 \
      -J sm_${1}_col -o $L/same_${1}_collect_%j.log \
      --wrap "$PRE; $PY $D --phase collect $AIMF --outdir $O")
  echo "same settings, $1: aim $A -> equil $B (1-$N) -> collect $C  ($O)"
}

for what in "$@"; do
  case "$what" in
    aorta130) aorta 130 ;;
    heart)    heart     ;;
    stiffcheck) stiff check ;;
    stiffaim)   stiff aim   ;;
    stiffequil-aorta) stiffequil aorta ;;
    stiffequil-heart) stiffequil heart ;;
    same-cylinder) same cylinder ;;
    same-aorta)    same aorta    ;;
    same-heart)    same heart    ;;
    *) echo "unknown target: $what" >&2; exit 1 ;;
  esac
done
