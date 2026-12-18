#!/usr/bin/env python3
"""How far does an imperfectly prestressed cylinder end up from the image?

The same question ``run_aorta_equilibrated.py`` and ``run_heart_equilibrated.py``
ask, asked of the idealized cylinder, and asked with *their* code: the same
``prestress.ladder`` storage, the same ``run_aim`` arguments, the same
``make_force_solver`` / ``make_mbe_solver`` forward models, the same
``mbe_residual`` equilibration run twice (fixed mass, then mass balance), the
same ``residual_metrics``, and the same per-iterate row schema.

``run_thresholds.py`` answers the manuscript's Fig. 3 and still does; it is
kept for that.  But it grew its own AIM call and its own JSON layout, and the
differences were not cosmetic:

  * it called ``run_aim`` with ``max_iter`` only, so Algorithm 1's relative
    criterion ``eps_c`` stopped the run -- at 16 iterates, with the residual
    already flat on its floor, where the other two drivers pass ``tol`` to
    demote that criterion to a printed note and carry on to ``max_iter``;
  * it ran plain Aitken capped at ``beta_max = 2`` with no Anderson mixing,
    where the other two use ``beta_max = 8`` and ``anderson = 5``;
  * it ramped the pressure in 5 steps with no auto stepper, against 10 and
    ``auto_step=True``;
  * it reported a bare ``max |u|`` into a ``{mode: {stops: [...]}}`` dict,
    where the ladder rows carry ``aim_residual`` / ``equilibrated_max`` /
    ``grown_max`` plus the rigid-motion and stretch diagnostics.

The measured quantity was always the same formula --
``max |x_eq - x_img|`` per node -- so the published numbers are comparable.
What was not the same was the path to it.

    python scripts/run_cylinder_equilibrated.py --aim mbe --max-iter 48
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prestress import PRESETS, CylinderGeometry
from prestress.aim import make_force_solver, make_mbe_solver, run_aim
from prestress.febio import _as_model
from prestress.growth import mbe_residual
from prestress.kinematics import fiber_stress_tensors, nodal_forces_from_stress
from prestress.ladder import (PHASES, collect_rows, load_iterates,
                              residual_metrics, save_iterates, write_row)
from prestress.material import fiber_cauchy_stress
from prestress.mesh import build_cylinder_mesh
from prestress.vtk import write_vtk


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", default="implied")
    ap.add_argument("--model", choices=("generic", "mouse"), default="generic",
                    help="'generic' is the cylinder the generator builds, with "
                         "--preset's single circumferential family; 'mouse' "
                         "is the mouse descending thoracic aorta of Latorre "
                         "and Humphrey (scripts/mouse_dta.py): elastin, smooth "
                         "muscle and four collagen families, end load, exact "
                         "fibre pull-back")
    ap.add_argument("--n-r", type=int, default=3,
                    help="--model mouse: elements through the wall; around "
                         "and along it follow as 16 n_r and 8/3 n_r")
    ap.add_argument("--fiber-law", choices=("prescribed", "constitutive"),
                    default="prescribed",
                    help="how the AIM's forward solve carries the families: "
                         "'prescribed' holds each at sigma_h, 'constitutive' "
                         "lets it stiffen from its deposition stretch.  Same "
                         "fixed point.  The equil phase holds them at sigma_h "
                         "either way, which the mouse aorta cannot carry")
    ap.add_argument("--aitken-first", type=int, default=0,
                    help="Aitken updates for this many iterations before the "
                         "multisecant one takes over (0 = from the start)")
    ap.add_argument("--outdir", default="output/cyl_equil")
    # 1e-12 is below the solver floor on this mesh (7e-12 mm at
    # etol/rtol 1e-16), so the AIM never "converges" and runs the full
    # --max-iter.  That is deliberate: the figures want a long flat tail
    # they can be cut back from, not an early stop.
    ap.add_argument("--thresholds", type=float, nargs="+", default=[1e-12])
    ap.add_argument("--max-iter", type=int, default=48)
    ap.add_argument("--n-steps", type=int, default=10)
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--etol", type=float, default=1e-8)
    ap.add_argument("--min-residual", type=float, default=1e-10)
    ap.add_argument("--max-ups", type=int, default=10)
    ap.add_argument("--opt-iter", type=int, default=30)
    ap.add_argument("--beta-max", type=float, default=8.0)
    ap.add_argument("--anderson", type=int, default=5)
    ap.add_argument("--qn", choices=("anderson", "iqn-ils"), default="anderson",
                    help="the quasi-Newton update behind the Anderson "
                         "columns; iqn-ils drops the relaxation parameter")
    ap.add_argument("--max-stop-residual", type=float, default=float("inf"),
                    help="skip iterates looser than this [mm]; "
                         "the default keeps every one")
    ap.add_argument("--no-growth", action="store_true",
                    help="stop the mbe run at the end of loading, so it "
                         "reports the equilibrated state only")
    ap.add_argument("--no-mass-balance", action="store_true",
                    help="skip the second solve, in which mass follows the "
                         "volume change")
    ap.add_argument("--phase", choices=PHASES, default="all",
                    help="'aim' runs the AIM and stores every iterate; "
                         "'equil' equilibrates one of them (--iterate); "
                         "'collect' merges the rows.  The cylinder is small "
                         "enough that the default 'all' runs the lot in one "
                         "process; the phases exist so it can go out as a "
                         "Slurm array like the other two if it ever needs to")
    ap.add_argument("--equil-start", choices=("ramp", "forward", "image"),
                    default="ramp",
                    help="as in run_aorta_equilibrated.py: ramp the load, or "
                         "hold the nodes at the AIM's forward solution or at "
                         "the image and let go.  The mouse aorta needs "
                         "forward: its ramp passes a limit load and collapses")
    ap.add_argument("--equil-release", choices=("fade", "jump"),
                    default="fade")
    ap.add_argument("--full-tangent", action="store_true",
                    help="assemble the plugin's tangent unsymmetrised "
                         "(prestress-mbe-solid domain); exact for the "
                         "mass-balance law, where the symmetric part is not")
    ap.add_argument("--release-rtol", type=float, default=None,
                    help="release floor relative to the hold's first load "
                         "step (growth.mbe_residual)")
    ap.add_argument("--iterate", type=int, default=None,
                    help="which AIM iterate to equilibrate (--phase equil)")
    ap.add_argument("--aim", choices=("elastin", "mbe"), default="mbe",
                    help="which forward model the AIM iterates on. "
                         "'elastin' is the manuscript's black box: elastin "
                         "alone, the fibre family handed over as a load "
                         "assembled once on the imaged geometry.  'mbe' "
                         "iterates on the mixture itself, so the AIM's fixed "
                         "point is in equilibrium as a mixture and the "
                         "equilibrated residual has no floor to reach.")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.model == "mouse":
        # The published vessel, built exactly as mouse_dta.py builds it.  Its
        # fibre directions are given in vivo, so the field handed to the
        # solver is the pull-back onto each iterate, rebuilt from X.
        import mouse_dta
        n = args.n_r
        geo, mat, mesh, model, _, families, frame, _ = mouse_dta.build(
            "axial", 16 * n, n, int(round(8 * n / 3)), 1.0)
        fibers = mouse_dta.exact_fiber_field(model, mesh.nodes, frame,
                                             "axial")
        print(f"mouse aorta: {model.n_elem} hexes, {model.n_node} nodes, "
              f"{len(families)} families, n_r = {n}")
        print(f"pressure {mat.pressure:.4f} kPa")
    else:
        geo = CylinderGeometry()
        mesh = build_cylinder_mesh(geo)
        model = _as_model(mesh)
        mat = PRESETS[args.preset]
        sig = fiber_cauchy_stress(mat)

        # The single circumferential family the cylindrical generator
        # produces, as a nodal field -- which is all the aorta and the heart
        # can offer, so it is what the shared material takes.
        nx, ny = mesh.nodes[:, 0], mesh.nodes[:, 1]
        rr = np.hypot(nx, ny)
        rr[rr == 0.0] = 1.0
        fibers = [np.column_stack([-ny / rr, nx / rr, np.zeros_like(rr)])]
        families = [dict(c1=mat.c1, c2=mat.c2, lam_dep=mat.lam_dep,
                         phi=mat.phi_per_family) for _ in fibers]

        print(f"cylinder: {model.n_elem} hexes, {model.n_node} nodes")
        print(f"pressure {mat.pressure:.4f} kPa, "
              f"sigma_h {sig:.4f} kPa per family")

    feb_kw = dict(rtol=args.rtol, etol=args.etol,
                  min_residual=args.min_residual, max_ups=args.max_ups,
                  opt_iter=args.opt_iter, auto_step=True)
    if args.full_tangent:
        feb_kw["full_tangent"] = True

    if args.model == "mouse" and args.aim != "mbe":
        raise SystemExit("--model mouse needs --aim mbe")
    if args.fiber_law == "constitutive" and args.aim != "mbe":
        raise SystemExit("--fiber-law constitutive needs --aim mbe")
    # the exact fibre contribution, as dead nodal forces on the imaged mesh
    forces = None
    if args.model == "generic":
        S = fiber_stress_tensors(model.elements, model.elem_type,
                                 [(sig, fibers[0])])
        forces = nodal_forces_from_stress(mesh.nodes, model.elements,
                                          model.elem_type, S)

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
        aim = run_aim(model, solve, max_iter=args.max_iter, tol=tol,
                      beta_max=args.beta_max, anderson=args.anderson,
                      qn=args.qn, aitken_first=args.aitken_first,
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
        # An iterate far from the fixed point can fail to settle: with
        # every family at sigma_h this wall is unstable, and the release
        # from the image's first iterates inverts it.  Its row keeps the
        # last state the solve reached, marked as not converged, as
        # mouse_dta.py --equil does, and the figure draws it as such.
        kw = dict(families=families, n_steps=args.n_steps,
                  start=args.equil_start, release=args.equil_release,
                  release_rtol=args.release_rtol, on_failure="return",
                  **feb_kw)
        f_k = fibers(X_k) if callable(fibers) else fibers
        # mechanobiological equilibrium at fixed mass: what the forces route
        # solves and what the ladder has always reported
        r_eq, x_eq, info = mbe_residual(
            model, mat, X_k, mesh.nodes, f_k,
            outdir / "febio" / f"it{k:02d}_equil",
            growth=not args.no_growth, mass_balance=False, **kw)
        hist = info["drift"]
        # and the same mixture with mass free to follow the volume change:
        # where a G&R simulation started from X_k comes to rest
        grown = None
        if not args.no_mass_balance:
            _, x_gr, gr = mbe_residual(
                model, mat, X_k, mesh.nodes, f_k,
                outdir / "febio" / f"it{k:02d}_grown",
                growth=True, mass_balance=True, **kw)
            grown = dict(gr, x=x_gr)

        U = np.linalg.norm(x_eq - mesh.nodes, axis=1)
        row = dict(iteration=k, aim_residual=float(r_k), aim_iterations=k,
                   # the whole trajectory on every row, so a ladder still in
                   # progress still draws the full curve under its markers
                   residual=trajectory,
                   equilibrated_max=float(U.max()),
                   equilibrated_p50=float(np.percentile(U, 50)),
                   equilibrated_p99=float(np.percentile(U, 99)),
                   equilibrated_converged=bool(info["converged"]),
                   equilibrated_time=info["time"],
                   equil_iterations=len(hist))
        if grown is not None:
            G = np.linalg.norm(grown["x"] - mesh.nodes, axis=1)
            row.update(grown_max=float(G.max()),
                       grown_p99=float(np.percentile(G, 99)),
                       grown_p50=float(np.percentile(G, 50)),
                       drift=grown["drift"], times=grown["times"],
                       grown_converged=bool(grown["converged"]),
                       grown_time=grown["time"])
            print(f"   with mass balance: max {G.max():.4e}  p99 "
                  f"{np.percentile(G, 99):.4e} mm")
        if not info["converged"] or (grown is not None
                                     and not grown["converged"]):
            print(f"   !! a release did not settle (fixed mass to t = "
                  f"{info['time']:.3f}"
                  + ("" if grown is None else
                     f", mass balance to t = {grown['time']:.3f}")
                  + "); the row keeps the last state reached")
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
                  title=f"equilibrated cylinder, AIM iterate {k} "
                        f"({r_k:.2e} mm)")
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
