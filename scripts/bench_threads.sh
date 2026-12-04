#!/bin/bash
# How many threads is the AIM's forward solve actually worth?
#
# The aorta's tight AIM spends its time in two places that are both OpenMP
# threaded -- 53% in the Pardiso linear solver and 42% evaluating stiffness --
# so more cores should help, but a 128-core node spans sockets and Pardiso
# does not always cross them well.  Two AIM iterates at each thread count,
# launched together so they land on comparable hardware and finish in about
# the wall time of the slowest one.
#
#   ./bench_threads.sh            # 8 16 32 64
#   THREADS="8 32" ./bench_threads.sh
set -eu
REPO=/home/mp2685/repos/Prestress
S=/nfs/roberts/scratch/pi_mp2685/mp2685/Prestress
MKL=/apps/software/system/software/imkl/2024.2.0
PY=/home/mp2685/venvs/prestress/bin/python
TOL="--etol 1e-16 --rtol 1e-15 --min-residual 1e-16 --max-ups 0"

for N in ${THREADS:-8 16 32 64}; do
  PRE="source /etc/profile.d/modules.sh; module load Python/3.12.3-GCCcore-13.3.0; \
export LD_LIBRARY_PATH=$MKL/compiler/2024.2/lib:$MKL/mkl/2024.2/lib/intel64:\$LD_LIBRARY_PATH; \
export FEBIO_EXE=/home/mp2685/repos/FEBio/cbuild/bin/febio4; export OMP_NUM_THREADS=$N; \
export PYTHONUNBUFFERED=1; cd $REPO"
  J=$(sbatch --parsable -p day -c $N --mem=64G -t 2:00:00 -J bt$N \
      -o $S/bench_threads_${N}_%j.log \
      --wrap "$PRE; echo \"### NODE \$(hostname) CPUS \$SLURM_CPUS_PER_TASK OMP $N\"; \
              /usr/bin/time -v $PY scripts/run_aorta_equilibrated.py --phase aim \
                --aim mbe --k-outer 1 --pressure-mmhg 130 --thresholds 1e-12 \
                --max-iter 2 $TOL --outdir output/bench_t${N} 2>&1 | tail -30")
  echo "threads $N: job $J"
done
