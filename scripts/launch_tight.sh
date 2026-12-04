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
REPO=/home/mp2685/repos/Prestress
S=/nfs/roberts/scratch/pi_mp2685/mp2685/Prestress
MKL=/apps/software/system/software/imkl/2024.2.0
PRE="source /etc/profile.d/modules.sh; module load Python/3.12.3-GCCcore-13.3.0; \
export LD_LIBRARY_PATH=$MKL/compiler/2024.2/lib:$MKL/mkl/2024.2/lib/intel64:\$LD_LIBRARY_PATH; \
export FEBIO_EXE=/home/mp2685/repos/FEBio/cbuild/bin/febio4; export OMP_NUM_THREADS=8; \
export PYTHONUNBUFFERED=1; cd $REPO"
PY=/home/mp2685/venvs/prestress/bin/python

NIT=${NIT:-48}
# Tight, but reachable.  1e-16 on all three worked on the cylinder and
# failed on the aorta after 45 min with "Max nr of reformations reached":
# etol was being met four decades over (energy 1.9e-18 against 5.8e-14
# required) and rtol was not, because rtol is relative to an initial residual
# of 3.1e+04, so it asked for 3.1e-12 absolute where round-off floors the
# residual at 1.9e-11.  min_residual 1e-16 removed the escape hatch that
# would have accepted it.  rtol 1e-14 asks for 3.1e-10, a 15x margin over
# that floor, and is still eight decades tighter than the production 1e-6 --
# far more than the one decade the mass-balance curve needs.
TOL="--etol 1e-16 --rtol 1e-14 --min-residual 1e-12 --max-ups 0"
DEEP="--thresholds 1e-12 --max-iter $NIT"

aorta() {                       # $1 = pressure in mmHg
  local P=$1 O=output/aorta_k1_p${1}_tight
  local A B C
  A=$(sbatch --parsable -p day -c 8 --mem=64G -t 24:00:00 -J ao${P}Ta \
      -o $S/ao${P}_tight_aim_%j.log \
      --wrap "$PRE; $PY scripts/run_aorta_equilibrated.py --phase aim --aim mbe \
              --no-laugon --k-outer 1 --pressure-mmhg $P $DEEP $TOL --outdir $O")
  B=$(sbatch --parsable --dependency=afterok:$A --array=1-$NIT -p day -c 8 \
      --mem=64G -t 24:00:00 -J ao${P}Te -o $S/ao${P}_tight_eq_%A_%a.log \
      --wrap "$PRE; $PY scripts/run_aorta_equilibrated.py --phase equil \
              --no-laugon --iterate \$SLURM_ARRAY_TASK_ID --k-outer 1 \
              --pressure-mmhg $P $DEEP $TOL --outdir $O")
  C=$(sbatch --parsable --dependency=afterany:$B -p day -c 2 --mem=16G -t 0:30:00 \
      -J ao${P}Tc -o $S/ao${P}_tight_collect_%j.log \
      --wrap "$PRE; $PY scripts/run_aorta_equilibrated.py --phase collect \
              --no-laugon --k-outer 1 --pressure-mmhg $P $DEEP $TOL --outdir $O")
  echo "aorta ${P} tight: aim $A -> equil $B -> collect $C  ($O)"
}

heart() {
  local O=output/heart_tight N=${HEART_NIT:-24}
  local A B C
  A=$(sbatch --parsable -p day -c 8 --mem=120G -t 24:00:00 -J htTa \
      -o $S/heart_tight_aim_%j.log \
      --wrap "$PRE; $PY scripts/run_heart_equilibrated.py --phase aim --aim mbe \
              --no-laugon --homeostasis diastasis --thresholds 1e-12 \
              --max-iter $N $TOL --outdir $O")
  B=$(sbatch --parsable --dependency=afterok:$A --array=1-$N -p day -c 8 \
      --mem=120G -t 24:00:00 -J htTe -o $S/heart_tight_eq_%A_%a.log \
      --wrap "$PRE; $PY scripts/run_heart_equilibrated.py --phase equil \
              --no-laugon --iterate \$SLURM_ARRAY_TASK_ID \
              --homeostasis diastasis --thresholds 1e-12 --max-iter $N \
              $TOL --outdir $O")
  C=$(sbatch --parsable --dependency=afterany:$B -p day -c 2 --mem=32G -t 0:30:00 \
      -J htTc -o $S/heart_tight_collect_%j.log \
      --wrap "$PRE; $PY scripts/run_heart_equilibrated.py --phase collect \
              --no-laugon --homeostasis diastasis --thresholds 1e-12 \
              --max-iter $N $TOL --outdir $O")
  echo "heart tight: aim $A -> equil $B -> collect $C  ($O)"
}

for what in "$@"; do
  case "$what" in
    aorta130) aorta 130 ;;
    heart)    heart     ;;
    *) echo "unknown target: $what" >&2; exit 1 ;;
  esac
done
