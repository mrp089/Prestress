#!/bin/bash
# Convergence of the AIM on the in vivo aorta and heart -- the top panel
# of Fig. 2, max|U^k| against k, for each iteration variant we have.
#
# AIM phase only.  The equilibration ladder that launch_tight.sh runs
# afterwards answers a different question (what each iterate is worth);
# this one is only about how fast the residual falls and whether one
# setting serves every geometry, so it stops after the AIM.
#
# Iterate budgets are fixed rather than threshold-driven, so the three
# geometries are compared over a stated number of iterates instead of
# over whatever each needed to hit a tolerance that means a different
# thing on each.  --thresholds is left at 1e-12, far below anything
# reachable, purely so nothing stops early.
#
#   ./launch_convergence.sh aorta heart
#
set -eu
REPO=/home/mp2685/repos/Prestress
S=/nfs/roberts/scratch/pi_mp2685/mp2685/Prestress
MKL=/apps/software/system/software/imkl/2024.2.0
PRE="source /etc/profile.d/modules.sh; module load Python/3.12.3-GCCcore-13.3.0; \
export LD_LIBRARY_PATH=$MKL/compiler/2024.2/lib:$MKL/mkl/2024.2/lib/intel64:\$LD_LIBRARY_PATH; \
export FEBIO_EXE=/home/mp2685/repos/FEBio/cbuild/bin/febio4; \
export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK; \
export PYTHONUNBUFFERED=1; cd $REPO"
PY=/home/mp2685/venvs/prestress/bin/python

CPUS=${CPUS:-32}
# Same tolerances launch_tight.sh established; rtol 1e-15 is the one that
# cannot go tighter, see the note there.  max-ups 0 is now the default in
# write_mbe_feb but is passed anyway so the job records what it ran.
TOL="--etol 1e-16 --rtol 1e-15 --min-residual 1e-16 --max-ups 0"
DEEP="--thresholds 1e-12"

aorta() {
  local NIT=${AORTA_NIT:-40} J
  for qn in anderson iqn-ils; do
    J=$(sbatch --parsable -p day -c $CPUS --mem=64G -t 24:00:00 \
        -J ao_${qn} -o $S/conv_ao_${qn}_%j.log \
        --wrap "$PRE; $PY scripts/run_aorta_equilibrated.py --phase aim \
                --aim mbe --k-outer 1 --pressure-mmhg 130 $DEEP $TOL \
                --max-iter $NIT --anderson 5 --qn $qn \
                --outdir output/conv_aorta_${qn}")
    echo "aorta $qn ($NIT iterates): job $J -> output/conv_aorta_${qn}"
  done
}

heart() {
  local NIT=${HEART_NIT:-25} J
  for qn in anderson iqn-ils; do
    J=$(sbatch --parsable -p day -c $CPUS --mem=120G -t 24:00:00 \
        -J ht_${qn} -o $S/conv_ht_${qn}_%j.log \
        --wrap "$PRE; $PY scripts/run_heart_equilibrated.py --phase aim \
                --aim mbe --homeostasis diastasis $DEEP $TOL \
                --max-iter $NIT --anderson 5 --qn $qn \
                --outdir output/conv_heart_${qn}")
    echo "heart $qn ($NIT iterates): job $J -> output/conv_heart_${qn}"
  done
}

# Algorithm 1 exactly as published: Aitken alone, no Anderson columns.
# --anderson 0 is what removes them.  beta_max and the backtracking stay
# at their defaults -- they only engage when a solve fails, so on a run
# that never fails they change nothing, and without them a failed trial
# configuration ends the run instead of being retried.
plain() {
  local NIT J
  NIT=${AORTA_NIT:-40}
  J=$(sbatch --parsable -p day -c $CPUS --mem=64G -t 24:00:00 \
      -J ao_plain -o $S/conv_ao_plain_%j.log \
      --wrap "$PRE; $PY scripts/run_aorta_equilibrated.py --phase aim \
              --aim mbe --k-outer 1 --pressure-mmhg 130 $DEEP $TOL \
              --max-iter $NIT --anderson 0 \
              --outdir output/conv_aorta_plain")
  echo "aorta plain Algorithm 1 ($NIT iterates): job $J -> output/conv_aorta_plain"

  NIT=${HEART_NIT:-25}
  J=$(sbatch --parsable -p day -c $CPUS --mem=120G -t 24:00:00 \
      -J ht_plain -o $S/conv_ht_plain_%j.log \
      --wrap "$PRE; $PY scripts/run_heart_equilibrated.py --phase aim \
              --aim mbe --homeostasis diastasis $DEEP $TOL \
              --max-iter $NIT --anderson 0 \
              --outdir output/conv_heart_plain")
  echo "heart plain Algorithm 1 ($NIT iterates): job $J -> output/conv_heart_plain"
}

for what in "$@"; do
  case "$what" in
    aorta) aorta ;;
    heart) heart ;;
    plain) plain ;;
    *) echo "unknown target: $what" >&2; exit 1 ;;
  esac
done
