#!/usr/bin/env python3
"""How far does an imperfectly prestressed aorta end up from the image?

The question Gebauer et al. (BMMB 2023) asked of the generalized prestressing
algorithm, asked here of the AIM on a patient-specific geometry.  A
prestressing algorithm is always stopped at a finite residual, so the
prestressed state is not exactly in mechanobiological equilibrium, and the
vessel moves even though the loading never changes.

The AIM is stopped at a ladder of residuals; each resulting stress-free
elastin configuration is then loaded as the **equilibrated** constrained
mixture -- every family back at its deposition stretch, carrying the
prescribed homeostatic Cauchy stress along its current direction -- and the
distance from the imaged geometry is the spurious displacement.

Run it below the pressure at which the AIM stops converging (see
docs/aorta.md): the default is 97 mmHg, where the AIM reaches 1e-3 mm.

    python scripts/run_aorta_equilibrated.py [--pressure-mmhg 97]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prestress import PRESETS
from prestress.aim import make_force_solver, make_mbe_solver, run_aim
from prestress.febio import wall_model
from prestress.growth import equilibrated_forces_residual, mbe_residual
from prestress.ladder import (PHASES, collect_rows, load_iterates,
                              residual_metrics,
                              save_iterates, write_row)
from prestress.kinematics import fiber_stress_tensors, nodal_forces_from_stress
from prestress.material import fiber_cauchy_stress
from prestress.vtk import write_vtk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_aorta import SRC, build_wall


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--outdir", default="output/aorta_equil")
    ap.add_argument("--thickness-frac", type=float, default=0.10)
    ap.add_argument("--pressure-mmhg", type=float, default=97.0)
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[3e-1, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3])
    ap.add_argument("--max-iter", type=int, default=40)
    ap.add_argument("--n-steps", type=int, default=10)
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--etol", type=float, default=1e-8)
    ap.add_argument("--min-residual", type=float, default=1e-10)
    ap.add_argument("--max-ups", type=int, default=10)
    ap.add_argument("--opt-iter", type=int, default=30)
    ap.add_argument("--beta-max", type=float, default=8.0)
    ap.add_argument("--anderson", type=int, default=5)
    ap.add_argument("--qn", choices=("anderson", "iqn-ils"),
                    default="anderson",
                    help="multisecant variant once a window exists; "
                         "iqn-ils has no relaxation parameter")
    ap.add_argument("--scale", choices=("prestretch", "geometry"),
                    default=None,
                    help="measure the AIM residual against a length of the "
                         "problem rather than in mm, so one threshold means "
                         "the same thing on all three geometries; omit for "
                         "the absolute residual every stored run used")
    ap.add_argument("--norm", choices=("max", "rms"), default="max")
    ap.add_argument("--aitken-first", type=int, default=0,
                    help="Aitken updates for this many iterations before the "
                         "multisecant one takes over (0 = from the start)")
    ap.add_argument("--max-stop-residual", type=float, default=float("inf"),
                    help="skip iterates looser than this [mm]; "
                         "the default keeps every one")
    # this fixed point contracts 0.19 per iteration here and reaches
    # 2.4e-7 mm by step 10, well inside the cap -- unlike the heart
    ap.add_argument("--equil-max-iter", type=int, default=40)
    ap.add_argument("--equil-tol", type=float, default=1e-6)
    ap.add_argument("--k-outer", type=float, default=0.0,
                    help="external tissue support on the adventitia "
                         "[kPa/mm], as a Robin BC along the surface normal.  "
                         "0 is the traction-free wall of the manuscript.  "
                         "For scale, on the aorta Moireau et al. (2012) use "
                         "0.01 opposite the spine, 0.1 in its vicinity and "
                         "100 against it, and Baeumler et al. (2020) a "
                         "uniform 10 (1e7 N/m3)")
    ap.add_argument("--start-from", default=None,
                    help="npz holding a reference configuration to start the "
                         "AIM from, instead of the imaged geometry.  At "
                         "130 mmHg the iteration stalls from a cold start; "
                         "seeding it with the 97 mmHg answer is continuation")
    ap.add_argument("--equilibration", choices=("mbe", "forces"), default="mbe",
                    help="'mbe' hands the mixture to the prestress_mbe FEBio "
                         "material, which also runs G&R and so reports how "
                         "much the iterate would grow; 'forces' is the older "
                         "nodal-force fixed point, kept to compare against")
    ap.add_argument("--equil-start", choices=("ramp", "forward", "image"),
                    default="ramp",
                    help="how the equilibration reaches full load: ramp it "
                         "(every stored run), or hold the nodes at the "
                         "AIM's forward solution or at the image and let go "
                         "-- what Latorre's cylinder needs, run here to show "
                         "the two agree where the ramp works")
    ap.add_argument("--equil-release", choices=("fade", "jump"),
                    default="fade")
    ap.add_argument("--max-step", type=float, default=None,
                    help="cap each AIM update at this many times the first "
                         "residual (aim.run_aim)")
    ap.add_argument("--full-tangent", action="store_true",
                    help="assemble the plugin's tangent unsymmetrised "
                         "(prestress-mbe-solid domain); exact for the "
                         "mass-balance law, where the symmetric part is not")
    ap.add_argument("--release-rtol", type=float, default=None,
                    help="release floor relative to the hold's first load "
                         "step (growth.mbe_residual); the same 1e-15 as "
                         "rtol fits every geometry where no absolute "
                         "floor does")
    ap.add_argument("--release-min-residual", type=float, default=None,
                    help="absolute residual floor for the release step of "
                         "--equil-start forward/image only; it starts from "
                         "a residual far below a load step's, so rtol "
                         "alone cannot be met there")
    ap.add_argument("--no-growth", action="store_true",
                    help="stop the mbe run at the end of loading, so it "
                         "reports the equilibrated state only")
    ap.add_argument("--no-mass-balance", action="store_true",
                    help="hold the fibre mass fixed in the G&R stage, which "
                         "is the approximation the forces route makes")
    ap.add_argument("--phase", choices=PHASES, default="all",
                    help="'aim' runs the AIM and stores every iterate; "
                         "'equil' equilibrates one of them (--iterate); "
                         "'collect' merges the rows")
    ap.add_argument("--iterate", type=int, default=None,
                    help="which AIM iterate to equilibrate (--phase equil)")
    ap.add_argument("--aim", choices=("elastin", "mbe"), default="elastin",
                    help="which forward model the AIM iterates on. "
                         "'elastin' is the manuscript's black box: elastin "
                         "alone, the fibre families handed over as a load "
                         "assembled once on the imaged geometry.  'mbe' "
                         "iterates on the mixture itself, so the AIM's fixed "
                         "point is in equilibrium as a mixture and the "
                         "equilibrated residual has no floor to reach.  Not "
                         "a black box: the solver needs the fibre "
                         "architecture and rebuilds J_ref and lam_o every "
                         "iteration.")
    ap.add_argument("--fiber-law", choices=("prescribed", "constitutive"),
                    default="prescribed",
                    help="with --aim mbe, how the forward solve carries the "
                         "families: 'prescribed' holds each at sigma_h "
                         "(Eq. 3), 'constitutive' lets it stiffen from its "
                         "deposition stretch, as the Latorre cylinder needs. "
                         "Same fixed point.  The equil phase is Eq. 3 "
                         "either way")
    args = ap.parse_args()
    if args.fiber_law == "constitutive" and args.aim != "mbe":
        ap.error("--fiber-law constitutive needs --aim mbe: the elastin "
                 "forward model has no families to stiffen")

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    surf, mesh, radius, _, _ = build_wall(
        Path("output/aorta/radius.npz"), args.src, args.thickness_frac,
        run=outdir, new=args.phase in ("aim", "all"))
    model = wall_model(mesh, k_outer=args.k_outer)
    nf = mesh.node_fields
    fibers = [nf["fib1"], nf["fib2"]]

    mat = dataclasses.replace(PRESETS["aorta"],
                              pressure_mmHg=args.pressure_mmhg)
    sig = fiber_cauchy_stress(mat)
    print(f"wall: {model.n_elem} wedges, {model.n_node} nodes")
    print(f"pressure {mat.pressure:.3f} kPa ({args.pressure_mmhg:g} mmHg), "
          f"sigma_h {sig:.3f} kPa per family")

    feb_kw = dict(rtol=args.rtol, etol=args.etol,
                  min_residual=args.min_residual, max_ups=args.max_ups,
                  opt_iter=args.opt_iter, auto_step=True)
    if args.release_min_residual is not None:
        feb_kw["release_min_residual"] = args.release_min_residual
    if args.full_tangent:
        feb_kw["full_tangent"] = True

    # the exact fibre contribution, as dead nodal forces on the imaged mesh
    # the wall's own node fields, not the surface ones build_wall returns:
    # extrude_wall repeats and renumbers them to match model.elements
    S = fiber_stress_tensors(model.elements, model.elem_type,
                             [(sig, fibers[0]), (sig, fibers[1])])
    forces = nodal_forces_from_stress(mesh.nodes, model.elements,
                                      model.elem_type, S)

    # The AIM is a deterministic fixed point: iterate k is the same
    # configuration whether the run was told to stop there or carried on.  So
    # run it once to the tightest tolerance and equilibrate from every
    # iterate.  Those equilibrations share nothing -- each starts from its own
    # stored X_k -- so they go out as a Slurm array.  See prestress.ladder.
    families = [dict(c1=mat.c1, c2=mat.c2, lam_dep=mat.lam_dep,
                     phi=mat.phi_per_family) for _ in fibers]

    def run_the_aim():
        if args.aim == "mbe":
            solve = make_mbe_solver(model, mat, mat.pressure,
                                    outdir / "febio" / "aim", fibers,
                                    families=families,
                                    growth=args.fiber_law == "prescribed",
                                    n_steps=args.n_steps, **feb_kw)
        else:
            solve = make_force_solver(model, mat, mat.pressure,
                                      outdir / "febio" / "aim", forces=forces,
                                      n_steps=args.n_steps, **feb_kw)
        tol = min(args.thresholds)
        print("=" * 72)
        print(f"AIM to {tol:.1e} mm")
        print("=" * 72)
        X0 = None
        if args.start_from:
            z = np.load(args.start_from)
            X0 = z["X"] if "X" in z else z[sorted(
                k for k in z.files if k.startswith("X"))[-1]]
            print(f"continuation: starting from {args.start_from}")
        aim = run_aim(model, solve, max_iter=args.max_iter, tol=tol,
                      beta_max=args.beta_max, anderson=args.anderson, X0=X0,
                      scale=args.scale, norm=args.norm, qn=args.qn,
                      aitken_first=args.aitken_first,
                      max_step=args.max_step,
                      checkpoint=lambda c, r: save_iterates(outdir, c, r))
        if not aim.converged:
            print(f"!! AIM did not reach {tol:.1e} mm "
                  f"(stopped at {aim.residual[-1]:.3e})")
        save_iterates(outdir, aim.configs, aim.residual)
        print(f"\nstored {len(aim.configs)} iterates; "
              f"array range for the equil phase: 1-{len(aim.configs)}")
        return aim.configs, [float(v) for v in aim.residual]

    def equilibrate(k: int, X_k, trajectory):
        r_k = trajectory[k - 1]
        if r_k > args.max_stop_residual:
            print(f"iterate {k}: residual {r_k:.3e} mm is above the "
                  f"{args.max_stop_residual} mm cut; nothing to do")
            return None
        print(f"-- iterate {k}: equilibrating from {r_k:.3e} mm")
        grown = None
        if args.equilibration == "mbe":
            # two diagonal families sharing phi_ef, as PRESETS["aorta"] sets
            # them up; write_mbe_feb checks they close with phi_e
            kw = dict(families=families, n_steps=args.n_steps,
                      start=args.equil_start, release=args.equil_release,
                      release_rtol=args.release_rtol, **feb_kw)
            # the equilibrated state: mechanobiological equilibrium at fixed
            # mass, which is what the forces route solves and what the ladder
            # has always reported.  --no-growth asks for the embedded
            # constrained mixture instead, every family carried
            # constitutively.
            r_eq, x_eq, info = mbe_residual(
                model, mat, X_k, mesh.nodes, fibers,
                outdir / "febio" / f"it{k:02d}_equil",
                growth=not args.no_growth, mass_balance=False, **kw)
            hist = info["drift"]
            # and the same mixture with mass free to follow the volume
            # change: where a G&R simulation started from X_k comes to rest
            if not args.no_mass_balance:
                _, x_gr, gr = mbe_residual(
                    model, mat, X_k, mesh.nodes, fibers,
                    outdir / "febio" / f"it{k:02d}_grown",
                    growth=True, mass_balance=True, **kw)
                grown = dict(gr, x=x_gr)
        else:
            r_eq, x_eq, hist = equilibrated_forces_residual(
                model, mat, X_k, mesh.nodes, fibers,
                outdir / "febio" / f"it{k:02d}_equil", sigma=sig,
                n_steps=args.n_steps, max_iter=args.equil_max_iter,
                tol=args.equil_tol, **feb_kw)

        U = np.linalg.norm(x_eq - mesh.nodes, axis=1)
        row = dict(iteration=k, aim_residual=float(r_k), aim_iterations=k,
                   # the whole trajectory on every row, so a ladder still in
                   # progress still draws the full curve under its markers
                   residual=trajectory,
                   equilibrated_max=float(U.max()),
                   equilibrated_p50=float(np.percentile(U, 50)),
                   equilibrated_p99=float(np.percentile(U, 99)),
                   equil_iterations=len(hist))
        if grown is not None:
            G = np.linalg.norm(grown["x"] - mesh.nodes, axis=1)
            row.update(grown_max=float(G.max()),
                       grown_p99=float(np.percentile(G, 99)),
                       grown_p50=float(np.percentile(G, 50)),
                       drift=grown["drift"], times=grown["times"])
            print(f"   with mass balance: max {G.max():.4e}  p99 "
                  f"{np.percentile(G, 99):.4e} mm")
        m = residual_metrics(mesh.nodes, x_eq, model.elements,
                             model.elem_type)
        row.update(m)
        print(f"   spurious displacement max {U.max():.4e}  "
              f"p99 {np.percentile(U, 99):.4e}  median "
              f"{np.percentile(U, 50):.4e} mm   (ratio to AIM "
              f"{U.max() / r_k:.2f})")
        print(f"   rigid motion explains {100 * m['rigid_share']:.1f}% of it"
              f"   max |lambda-1| {m['max_stretch']:.4e}"
              f"   max |u| without the pose {m['max_u_rigid_removed']:.4e} mm")
        write_row(outdir, k, row)
        write_vtk(outdir / f"equilibrated_it{k:02d}.vtk", mesh.nodes,
                  model.elements,
                  point_data={"spurious_displacement": x_eq - mesh.nodes,
                              "magnitude_mm": U},
                  title=f"equilibrated state, AIM iterate {k} ({r_k:.2e} mm)")
        return row

    if args.phase == "aim":
        run_the_aim()
        return

    if args.phase == "equil":
        if args.iterate is None:
            raise SystemExit("--phase equil needs --iterate K")
        configs, trajectory = load_iterates(outdir)
        if not 1 <= args.iterate <= len(configs):
            # the array range is fixed before the AIM has said how many
            # iterates exist, so tasks past the end must exit 0 or an
            # afterok dependency would never release the collect phase
            print(f"iterate {args.iterate} is past the {len(configs)} the "
                  f"AIM produced; nothing to do")
            return
        equilibrate(args.iterate, configs[args.iterate - 1], trajectory)
        return

    if args.phase == "collect":
        rows = collect_rows(outdir)
        print(f"collected {len(rows)} rows into {outdir}/summary.json")
    else:
        configs, trajectory = run_the_aim()
        for k, X_k in enumerate(configs, start=1):
            equilibrate(k, X_k, trajectory)
        rows = collect_rows(outdir)

    print(f"\nwrote results to {outdir}")


if __name__ == "__main__":
    main()
