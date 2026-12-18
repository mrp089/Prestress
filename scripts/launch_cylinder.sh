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
#   ./launch_cylinder.sh uniform     n_r, n_theta and n_z refined together
#   ./launch_cylinder.sh bulk        K/c_e at a fixed mesh
#   ./launch_cylinder.sh pullback    homogenised vs exact fibre pull-back
#   ./launch_cylinder.sh pbseq       the exact pull-back, refined like uniform
#   ./launch_cylinder.sh both        the exact pull-back and a stiffer penalty
#   ./launch_cylinder.sh endfix      the same, with a fixed-resultant end load
#   ./launch_cylinder.sh theta       n_theta alone, the other two held
#   ./launch_cylinder.sh axial       n_z alone, the other two held
#   ./launch_cylinder.sh radial      n_r alone, on the mesh those two justify
#   ./launch_cylinder.sh l2solver    which quasi-Newton step a fine mesh needs
#   ./launch_cylinder.sh l2          the levels l2_convergence.py reads
#
set -eu
# Overridable, because several sessions sync into repos/Prestress and a Slurm
# job imports the code when it starts, not when it is submitted -- so a sync
# from another checkout can swap the code under a queued run.  Branch or
# uncommitted code goes to a tree of its own and is launched with REPO= set.
REPO=${REPO:-/home/mp2685/repos/Prestress}
S=${S:-/nfs/roberts/scratch/pi_mp2685/mp2685/Prestress}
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

uniform () {
  # Refine all three directions together.  The n_r sweep stalls at about
  # 0.2 per cent because n_theta stays at 48 and the cylinder is short
  # (L/a = 1.5), so neither the circumferential error nor the end effects
  # move when only the radial mesh is refined -- the error looks like a
  # floor when it is simply a different direction's.  Ratios are held at
  # roughly n_theta/n_r = 16 and n_z/n_r = 2.7 so no direction pins it.
  echo "uniform refinement (n_r, n_theta, n_z together):"
  CPUS=16 MEM=32G TIME=12:00:00
  for lvl in "2 32 6" "3 48 8" "4 64 11" "6 96 16" "8 128 21" "12 192 32"; do
    set -- $lvl
    submit "unif_r$(printf '%02d' $1)" --n-steps 40 --n-r $1 --n-theta $2 --n-z $3
  done
}

bulk () {
  # The analytic thick-wall inverse is exactly incompressible; the FEM is
  # penalised, K = bulk_ratio * c_e.  At the default 1000 the wall gains
  # 0.26 per cent of volume under the 250 kPa axial traction, and lam_theta
  # sits about half a per cent high -- an offset that survives every mesh
  # refinement because it is constitutive, not discrete.  If that reading is
  # right the offset falls off like 1/K; if it does not, it is something
  # else and the mesh study is chasing the wrong quantity.
  echo "bulk modulus sweep at a fixed mesh:"
  CPUS=16 MEM=32G TIME=4:00:00
  for br in 1000 10000 100000; do
    submit "bulk$(printf '%06d' $br)" --n-steps 40 --n-r 4 --n-theta 64 \
           --n-z 11 --bulk-ratio $br
  done
}

both () {
  # The exact pull-back took the finest mesh from 0.536 to 0.373 per cent
  # and K/c_e = 10^4 took n_r = 4 from 0.583 to 0.335.  Neither reaches the
  # floor alone.  If the two reductions add, the floor is the penalty plus
  # the homogenised fibres and nothing else; if they do not, something is
  # holding it up that neither touches.  Three meshes, because one point
  # is what made the n_r = 4 pull-back look like a result.
  echo "exact pull-back and a stiffer penalty together:"
  CPUS=16 MEM=32G TIME=24:00:00
  for lvl in "4 64 11" "8 128 21" "12 192 32"; do
    set -- $lvl
    submit "both_r$(printf '%02d' $1)" --n-steps 40 --n-r $1 --n-theta $2 \
           --n-z $3 --exact-pullback --bulk-ratio 10000
  done
}

pbseq () {
  # The two-mesh comparison came out contradictory: at n_r = 4 the exact
  # pull-back moved lam_theta 0.68 per cent and lam_z 0.89 per cent, at
  # n_r = 8 it moved them 0.08 and 0.17, and iterate-to-iterate wander is
  # only 0.01 to 0.03 per cent, so neither reading is noise.  Running the
  # exact pull-back across the uniform sweep's own levels says which of
  # the two the sequence agrees with.
  echo "exact pull-back across the uniform sweep's levels:"
  CPUS=16 MEM=32G TIME=12:00:00
  for lvl in "3 48 8" "6 96 16" "12 192 32"; do
    set -- $lvl
    submit "pbseq_r$(printf '%02d' $1)" --n-steps 40 --n-r $1 --n-theta $2 \
           --n-z $3 --exact-pullback
  done
}

pullback () {
  # With one homogenised pull-back the in vivo angle the solve realises
  # spans 26.9 to 33.5 degrees instead of sitting at Table 1's 29.9, and
  # that is a modelling error the mesh cannot reach.  Two meshes each way,
  # so the comparison says whether fixing it moves the answer toward the
  # analytic inverse and whether what is left still refuses to refine.
  echo "homogenised vs exact fibre pull-back:"
  CPUS=16 MEM=32G TIME=8:00:00
  for lvl in "4 64 11" "8 128 21"; do
    set -- $lvl
    submit "pbold_r$(printf '%02d' $1)" --n-steps 40 --n-r $1 --n-theta $2 --n-z $3
    submit "pbnew_r$(printf '%02d' $1)" --n-steps 40 --n-r $1 --n-theta $2 \
           --n-z $3 --exact-pullback
  done
}

endfix () {
  # The follower end traction acts on the deformed annulus, which the end
  # bulges by 0.32 per cent, so the wall was carrying 41.999 mN against the
  # thick wall's 41.866 and lam_z sat 0.39 per cent high.  Dead nodal forces
  # carry the resultant exactly.  Same three meshes and the same exact
  # pull-back as "both", so the only thing that changed is the end load.
  echo "exact pull-back with a fixed-resultant end load:"
  CPUS=16 MEM=32G TIME=24:00:00
  for lvl in "4 64 11" "8 128 21" "12 192 32"; do
    set -- $lvl
    submit "endfix_r$(printf '%02d' $1)" --n-steps 40 --n-r $1 --n-theta $2 \
           --n-z $3 --exact-pullback
  done
}

theta () {
  # The three endfix runs refined n_r, n_theta and n_z together, and their
  # error tracks the inscribed-polygon deficit 1 - (n/2pi) sin(2pi/n) almost
  # exactly: 0.161 / 0.040 / 0.018 per cent against a measured 0.158 / 0.044
  # / 0.012.  So "second order in n_r" is equally well read as 1/n_theta^2.
  # Hold the other two and find out which.
  echo "circumferential refinement alone, n_r = 4, n_z = 11:"
  CPUS=8 MEM=8G TIME=4:00:00
  for nt in 32 64 128 192 256; do
    submit "th$(printf '%03d' $nt)" --n-steps 40 --n-r 4 --n-theta $nt \
           --n-z 11 --exact-pullback
  done
}

axial () {
  # A dead end load fixes the resultant, not the traction's distribution, so
  # a self-equilibrated Saint-Venant layer survives: lam_theta is flat to
  # 2e-6 out to z = 0.21, dips to -17e-4 by z = 0.79 and swings to +50e-4 at
  # the face.  The window at z < L/4 is clear of it.  The question is how
  # few elements the length can carry before the layer reaches the window,
  # or before the last element swallows it whole and spills.
  echo "axial refinement alone, n_r = 4, n_theta = 64:"
  CPUS=8 MEM=8G TIME=4:00:00
  for nz in 2 3 4 6 11 21; do
    submit "nz$(printf '%02d' $nz)" --n-steps 40 --n-r 4 --n-theta 64 \
           --n-z $nz --exact-pullback
  done
}

radial () {
  # What the two directional sweeps bought.  Holding n_r at 4 and refining
  # the circumference to 256 leaves lam_theta at 0.169 per cent and takes
  # lam_z to 0.005, so lam_theta's error is radial and lam_z's is not.
  # n_theta = 192 holds the lam_theta bias to 0.001 per cent, under the
  # 0.0026 that n_r = 32 should reach, and n_z = 6 costs 0.004 against
  # n_z = 21 while running three times faster.
  #
  # Refining all three together to n_r = 32 would be 1.4 million elements.
  # This is 36,864 at the top, which is the whole point.
  echo "radial refinement alone, n_theta = 192, n_z = 6:"
  CPUS=16 MEM=16G TIME=8:00:00
  for nr in 2 3 4 6 8 12 16 24 32; do
    submit "rad$(printf '%02d' $nr)" --n-steps 40 --n-r $nr --n-theta 192 \
           --n-z 6 --exact-pullback
  done
}

l2solver () {
  # After 30 iterations the endfix meshes are at 2e-7, 3e-6 and 9e-6 mm as
  # they get finer.  The first two were still falling.  The finest was flat
  # for its last seven, with the relaxation pinned at its lower bound of 0.05,
  # where an Anderson step hardly moves, and its L2 error in X_e is a fifth
  # above its interpolant's.  Continue the n_r = 8 iterate, at a quarter of
  # the cost, and see which change brings it down fastest: the same
  # method with its window emptied, a deeper window, or the IQN-ILS step,
  # which takes the leftover residual whole instead of at that relaxation.
  # XE holds the X_e.npz files pulled out of the finished runs.
  #
  # Result, 25 iterations on from 3.0e-6 mm: 3.7e-8 at depth 5, 5.4e-8 at
  # depth 15, 4.8e-9 with IQN-ILS.  The L2 errors agree to 1e-4 percentage
  # points, so the choice buys iterations and not accuracy.
  echo "continuing the n_r = 8 iterate three ways:"
  CPUS=16 MEM=32G TIME=3:00:00
  XE=${XE:-/nfs/roberts/scratch/pi_mp2685/mp2685/Prestress-l2/xe}
  local M="--n-steps 40 --n-r 8 --n-theta 128 --n-z 21 --exact-pullback
           --max-iter 25 --restart $XE/cyl_endfix_r08.npz"
  submit "l2s_a05"   $M
  submit "l2s_a15"   $M --anderson 15
  submit "l2s_ils15" $M --anderson 15 --qn iqn-ils
}

l2 () {
  # The L2 study: endfix's three meshes carried further, and n_r = 3 and 6
  # between them so that an order does not rest on three points.  n_r = 8 is
  # l2solver's own.  The finest level costs about 10 min an iteration and
  # writes X_e only when it ends, hence the generous limit.
  #
  # Keep the 40 load steps with a deep window.  On 4 x 32 x 11 with 10 steps,
  # 45 iterations left depth 15 at 8e-7 mm and depth 5 at 4e-8; with 40 steps
  # depth 15 was at 6e-9 on n_r = 3 after 35.  The forward solve moves by
  # 1e-7 mm between 10 steps and 40, which may be what the window is fitting.
  echo "L2 convergence levels:"
  XE=${XE:-/nfs/roberts/scratch/pi_mp2685/mp2685/Prestress-l2/xe}
  local F="--n-steps 40 --exact-pullback --anderson 15"
  CPUS=8 MEM=8G TIME=2:00:00
  submit "l2_r03" $F --n-r 3 --n-theta 48 --n-z 8  --max-iter 45
  submit "l2_r04" $F --n-r 4 --n-theta 64 --n-z 11 --max-iter 30 \
         --restart $XE/cyl_endfix_r04.npz
  CPUS=16 MEM=32G TIME=6:00:00
  submit "l2_r06" $F --n-r 6 --n-theta 96 --n-z 16 --max-iter 45
  TIME=16:00:00
  submit "l2_r12" $F --n-r 12 --n-theta 192 --n-z 32 --max-iter 30 \
         --restart $XE/cyl_endfix_r12.npz
}

fig2 () {
  # (named when the convergence figure was Fig. 2; it is Fig. 3 now)
  # Fig. 3's cylinder (data/ladders/cylinder_planar.json, first run as
  # output/cyl_planar_deep).  The settings all three columns share:
  # Anderson 15, beta_max 2, 10 load steps, launch_tight.sh's FEBio
  # tolerances; the planar end (the default); every iterate kept, then each
  # equilibrated by hold and release with the full tangent, then collected.
  # Not COMMON: no prestretch scaling and no Anderson 5.  Before 2026-12-18
  # this was l2_r06 again with a free end (output/cyl_fig2_r06).
  echo "Fig. 3 cylinder, every iterate kept and equilibrated:"
  local TOL="--etol 1e-16 --rtol 1e-15 --min-residual 1e-16 --max-ups 0"
  local M="--n-r 6 --n-theta 96 --n-z 16 --exact-pullback --n-steps 10"
  local A E C
  A=$(sbatch --parsable -p "$PART" -A "$ACCT" -q "$ACCT" \
      -c 16 --mem=32G -t 4:00:00 -J cy_fig2 -o "$S/cyl_fig2_%j.log" \
      --wrap "$PRE; $PY scripts/mouse_dta.py --recover --anderson 15 \
              --beta-max 2 --max-iter 30 --tol 1e-14 --store-all $M $TOL \
              --out output/cyl_fig2")
  E=$(sbatch --parsable -p "$PART" -A "$ACCT" -q "$ACCT" \
      --dependency=afterok:$A --array=1-30 -c 8 --mem=16G -t 4:00:00 \
      -J cy_fig2_eq -o "$S/cyl_fig2_eq_%A_%a.log" \
      --wrap "$PRE; $PY scripts/mouse_dta.py --equil \$SLURM_ARRAY_TASK_ID \
              $M --release-rtol 1e-15 --full-tangent $TOL --out output/cyl_fig2")
  C=$(sbatch --parsable -p "$PART" -A "$ACCT" -q "$ACCT" \
      --dependency=afterany:$E -c 1 --mem=8G -t 0:30:00 \
      -J cy_fig2_col -o "$S/cyl_fig2_col_%j.log" \
      --wrap "$PRE; $PY scripts/mouse_dta.py --collect --out output/cyl_fig2")
  echo "  AIM $A, equilibrations $E, collect $C -> output/cyl_fig2/summary.json"
}

unify () {
  # Why does the cylinder's AIM converge so differently from the heart's?
  # The aorta and heart run run_*_equilibrated.py with launch_tight.sh's
  # FEBio tolerances, 10 load steps, Anderson 5, beta_max 8, from the image,
  # absolute residual.  fig2_r06 ran the writer's default tolerances, 40
  # steps, Anderson 15, beta_max 2, from the thin-wall estimate, residual
  # scaled by the prestretch.  One change at a time, on Fig. 3's mesh.
  echo "Cylinder AIM, settings of the aorta and heart:"
  local TOL="--etol 1e-16 --rtol 1e-15 --min-residual 1e-16 --max-ups 0"
  local G="--recover --exact-pullback --n-r 6 --n-theta 96 --n-z 16 --tol 1e-12 --max-iter 48 --store-all"
  local AO="--n-steps 10 --anderson 5 --beta-max 8"
  sub2 () {
    local name=$1; shift
    local J
    J=$(sbatch --parsable -p "$PART" -A "$ACCT" -q "$ACCT" \
        -c 16 --mem=32G -t 12:00:00 -J "cy_$name" -o "$S/cyl_${name}_%j.log" \
        --wrap "$PRE; $PY scripts/mouse_dta.py $G $* --out output/cyl_$name")
    echo "  $name: job $J -> output/cyl_$name"
  }
  # ONLY="u_image u_image40" resubmits a subset
  local all="u_tol u_seed u_image u_image40" n
  for n in ${ONLY:-$all}; do
    case $n in
      u_tol)     sub2 u_tol      --scale prestretch --n-steps 40 --anderson 15 $TOL ;;
      u_seed)    sub2 u_seed     $AO $TOL ;;
      u_image)   sub2 u_image    $AO $TOL --no-seed ;;
      u_image40) sub2 u_image40  --n-steps 40 --anderson 5 --beta-max 8 $TOL --no-seed ;;
    esac
  done
}

fig2equil () {
  # Fig. 3's bottom row for the cylinder: every stored iterate of fig2_r06,
  # held where the AIM's forward solve left it and let go with every family
  # at sigma_h (mouse_dta.py --equil).  A solve that does not settle still
  # writes its row, marked as not converged.  AFTER=<job> waits for the AIM.
  echo "Fig. 3 cylinder, equilibrations:"
  # O and EQX pick another output folder (holding iterates.npz) and add
  # equilibration flags, e.g. EQX="--release-rtol 1e-15 $TOL"
  local O=${O:-output/cyl_fig2_r06} G="--n-steps 40 --exact-pullback --n-r 6 --n-theta 96 --n-z 16 ${EQX:-}"
  local DEP=${AFTER:+--dependency=afterok:$AFTER} A C
  A=$(sbatch --parsable $DEP -p "$PART" -A "$ACCT" -q "$ACCT" --array=1-45%16 \
      -c 8 --mem=16G -t 4:00:00 -J cy_f2eq -o "$S/cyl_fig2_eq_%A_%a.log" \
      --wrap "$PRE; $PY scripts/mouse_dta.py --equil \$SLURM_ARRAY_TASK_ID $G --out $O")
  C=$(sbatch --parsable --dependency=afterany:$A -p "$PART" -A "$ACCT" -q "$ACCT" \
      -c 1 --mem=4G -t 0:15:00 -J cy_f2col -o "$S/cyl_fig2_collect_%j.log" \
      --wrap "$PRE; $PY scripts/mouse_dta.py --collect $G --out $O")
  echo "  equil $A (1-45) -> collect $C  ($O)"
}

for what in "$@"; do
  case "$what" in
    noramp) noramp ;;
    fig2)   fig2 ;;
    fig2equil) fig2equil ;;
    unify) unify ;;
    mesh)   mesh ;;
    basin)  basin ;;
    uniform) uniform ;;
    bulk)   bulk ;;
    pullback) pullback ;;
    pbseq) pbseq ;;
    both) both ;;
    endfix) endfix ;;
    theta)  theta ;;
    axial)  axial ;;
    radial) radial ;;
    l2solver) l2solver ;;
    l2) l2 ;;
    *) echo "unknown target: $what" >&2; exit 1 ;;
  esac
done
