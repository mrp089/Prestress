#!/bin/bash
# The mouse-DTA recovery runs, one SLURM job each, in parallel.
#
# These are small -- 1152 to 9216 elements, seconds per FEBio solve -- so
# the cost is the number of them, not the size of any one. Run sequentially
# a sweep takes the better part of an hour; as independent jobs it takes as
# long as its slowest member.
#
# Submitted to the priority partition against prio_mp2685, which is the
# unused allocation; -p day queues behind the general fairshare and was
# costing a day and a half per batch. Resources are deliberately small:
# 8 cores and 8G cover these meshes, and a small ask backfills sooner.
#
#   ./launch_cylinder.sh noramp      Eq. 3 with the load in 1, 2, 4, 8 steps
#   ./launch_cylinder.sh mesh        n_r convergence, constitutive
#   ./launch_cylinder.sh basin       how far the no-ramp solve can start out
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

CPUS=${CPUS:-8}
MEM=${MEM:-8G}
TIME=${TIME:-2:00:00}
PART=${PART:-priority}
ACCT=${ACCT:-prio_mp2685}
COMMON="--recover --max-iter 30 --scale prestretch --norm max --tol 1e-12 \
        --anderson 5"

submit () {   # name, then the flags that distinguish this run
  local name=$1; shift
  local J
  J=$(sbatch --parsable -p "$PART" -A "$ACCT" -q "$ACCT" \
      -c $CPUS --mem=$MEM -t $TIME -J "cy_$name" -o "$S/cyl_${name}_%j.log" \
      --wrap "$PRE; $PY scripts/mouse_dta.py $COMMON $* \
              --out output/cyl_$name")
  echo "  $name: job $J -> output/cyl_$name"
}

noramp () {
  # Eq. 3 cannot be reached by a load ramp; the question is how coarse a
  # ramp it tolerates before the continuation falls onto the collapsed
  # branch. n_steps 1 is no ramp at all.
  echo "Eq. 3, load applied in N steps:"
  for ns in 1 2 4 8; do
    submit "eq3_ns$(printf '%02d' $ns)" --eq3 --n-steps $ns
  done
}

mesh () {
  echo "n_r convergence, constitutive fibres:"
  for nr in 1 2 3 4 6 8 12 16 24; do
    submit "mesh_nr$(printf '%02d' $nr)" --n-steps 40 --n-r $nr
  done
}

basin () {
  # the no-ramp solve started from the imaged geometry rather than the
  # reference: --seed-analytic places the first iterate at the thin-wall
  # inverse, which is as close as the driver can start it
  echo "Eq. 3, no ramp, seeded:"
  submit "eq3_seeded"   --eq3 --n-steps 1
  submit "eq3_noseed"   --eq3 --n-steps 1 --no-seed
}

for what in "$@"; do
  case "$what" in
    noramp) noramp ;;
    mesh)   mesh ;;
    basin)  basin ;;
    *) echo "unknown target: $what" >&2; exit 1 ;;
  esac
done
