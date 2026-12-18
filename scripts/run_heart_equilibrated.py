#!/usr/bin/env python3
"""The four-chamber heart as a constrained mixture, and what stopping costs.

The heart test case elsewhere in this repository is purely elastic (the
passive myocardium of Pfaller et al. 2019), which makes the AIM residual and
the spurious displacement the same number -- reloading the same reference
configuration reproduces the same deformation, so there is nothing to
equilibrate.  To put the heart on the same footing as the cylinder and the
aorta it needs a *mixture*, and this script gives it the myocardium of

    Gebauer, Pfaller, Braeu, Cyron & Wall, "A homogenized constrained mixture
    model of cardiac growth and remodeling: analyzing mechanobiological
    stability and reversal", Biomech Model Mechanobiol 22:1983-2002 (2023),

whose Table 1 is transcribed in ``prestress.params.GEBAUER23``.  Three
constituents: elastin (isotropic, the only one FEBio sees as a material),
cardiomyocytes along the fibre direction, and four collagen families in the
myocyte plane at 0, 90 and +/-45 degrees.

Two deliberate departures from Gebauer et al., both because their parameters
were calibrated on a *systolic* prolate-spheroid left ventricle and are used
here on an *end-diastolic* four-chamber mesh:

  * the active muscle tone of their Eq. (8) is off, as it is in Pfaller
    et al. (2019) during prestressing.  ``--active`` turns it on;
  * the load is end-diastolic (LV/RV 10, LA 10, RA 5 mmHg), not their
    120 mmHg systolic pressure.

So this is their constitutive model on our geometry and loading, not a
reproduction of their simulation.  Their own ladder, for reference (their
Sec. 3.1): eps_pre = 0.1 / 0.01 / 0.001 mm reached in 136 / 393 / 745
iterations, leaving 0.4 / 0.03 / 0.003 mm after G&R.

    python scripts/run_heart_equilibrated.py
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prestress.aim import make_mbe_solver, run_aim
from prestress.febio import read_node_log, run_febio, write_elastin_feb
from prestress.growth import equilibrated_forces_residual, mbe_residual
from prestress.ladder import (PHASES, collect_rows, load_iterates,
                              residual_metrics,
                              save_iterates, selected_iterates, write_row)
from prestress.heart import CHAMBERS, cmm_fiber_families, heart_model, load_heart
from prestress.kinematics import fiber_stress_tensors, nodal_forces_from_stress
from prestress.params import (GEBAUER23, GEBAUER23_RHO0, HOMEOSTASIS, PRESETS,
                              gebauer23_active_stress_kPa)
from prestress.vtk import write_vtk


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh", default="eva.vtu")
    ap.add_argument("--outdir", default="output/heart_equil")
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[3e-1, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3])
    ap.add_argument("--homeostasis", choices=sorted(HOMEOSTASIS),
                    default="diastasis",
                    help="which homeostatic set: 'gebauer' is their Table 1, "
                         "arterial stretches homeostatic at a systolic LV at "
                         "120 mmHg; 'diastasis' is the cardiac estimate for "
                         "this state (see params.MYOCARDIUM_DIASTASIS)")
    ap.add_argument("--active", action="store_true",
                    help="add the active muscle tone of Gebauer Eq. (8); off "
                         "by default, since this is an end-diastolic state")
    ap.add_argument("--max-iter", type=int, default=40)
    # The equilibration is a fixed point in its own right and its
    # contraction rate is a property of the mesh and material, not of
    # the threshold it starts from.  On the aorta it is 0.19 per
    # iteration and 10 steps reach 2.4e-7 mm.  The heart mixture
    # contracts at 0.42, so the library default of 12 stops it at
    # ~1e-4 mm -- which would show up in the ladder as a floor that
    # is nothing but a truncated fixed point.  Give it room.
    # Every iterate gets an equilibrated run: they are independent and go
    # out in parallel, so skipping the loose ones saves nothing and they are
    # the only stops that can show the curve rising off the floor towards
    # the identity line.  The cut is kept as an escape hatch, off by default.
    ap.add_argument("--max-stop-residual", type=float, default=float("inf"),
                    help="skip iterates looser than this [mm]; "
                         "the default keeps every one")
    ap.add_argument("--equil-max-iter", type=int, default=40)
    ap.add_argument("--phase", choices=PHASES, default="all",
                    help="'aim' runs the AIM and stores every iterate; "
                         "'equil' equilibrates one of them (--iterate); "
                         "'collect' merges the rows.  The default runs all "
                         "three serially")
    ap.add_argument("--iterate", type=int, default=None,
                    help="which AIM iterate to equilibrate (--phase equil)")
    ap.add_argument("--equilibration", choices=("mbe", "forces"), default="mbe",
                    help="'mbe' hands the mixture to the prestress_mbe FEBio "
                         "material, which also runs G&R and so reports how "
                         "much the iterate would grow; 'forces' is the older "
                         "nodal-force fixed point, kept to compare against")
    ap.add_argument("--no-growth", action="store_true")
    ap.add_argument("--no-mass-balance", action="store_true")
    ap.add_argument("--equil-start", choices=("ramp", "forward", "image"),
                    default="ramp",
                    help="as in run_aorta_equilibrated.py: ramp the load, or "
                         "hold the nodes at the AIM's forward solution or "
                         "the image and let go")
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
    ap.add_argument("--release-min-residual", type=float, default=None)
    ap.add_argument("--equil-tol", type=float, default=1e-6)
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
    ap.add_argument("--aim", choices=("elastin", "mbe"), default="elastin",
                    help="which forward model the AIM iterates on. "
                         "'elastin' is the manuscript's black box; 'mbe' "
                         "iterates on the mixture itself, which removes the "
                         "model gap that sets the equilibrated floor.")
    ap.add_argument("--start-from", default=None,
                    help="npz holding a reference configuration to start the "
                         "AIM from, instead of the imaged geometry; the last "
                         "X in it is taken")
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

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    h = load_heart(args.mesh, surfaces={**CHAMBERS, "vessels": "dsurf20",
                                        "epi": "dsurf8", "base": "dsurf19"})
    model, pressures = heart_model(h)
    mat = PRESETS["heart_cmm"]

    fibers, labels = cmm_fiber_families(h)
    rho = GEBAUER23_RHO0
    mix = HOMEOSTASIS[args.homeostasis]
    sigmas = [mix["myocytes"].sigma_h_kPa(rho)]
    if args.active:
        sigmas[0] += gebauer23_active_stress_kPa(mix["myocytes"].lam_h)
    sigmas += [mix["collagen"].sigma_h_kPa(rho)] * 4

    # The same five constituents as a mixture the solver carries itself.
    # PRESETS["heart_cmm"] folds elastin's mass fraction into c_e, because
    # only elastin reaches FEBio on the forces route; prestress_mbe wants the
    # fractions explicit and space-filling, so it is unfolded here with K
    # held where it was.
    el = mix["elastin"]
    phi_e = el.mass_fraction
    mat_mbe = dataclasses.replace(
        mat, phi_ef=1.0 - phi_e, c_e=mat.c_e / phi_e,
        bulk_ratio=mat.K / (mat.c_e / phi_e))
    myo_c, col_c = mix["myocytes"], mix["collagen"]
    families = [dict(c2=myo_c.b, lam_dep=myo_c.lam_h,
                     phi=myo_c.mass_fraction, sigma_h=sigmas[0])]
    families += [dict(c2=col_c.b, lam_dep=col_c.lam_h,
                      phi=col_c.mass_fraction / col_c.n_families,
                      sigma_h=sigmas[1 + i])
                 for i in range(col_c.n_families)]

    print(f"nodes {model.n_node}  elements {model.n_elem}")
    print(f"elastin  c1 = {mat.phi_e * mat.c_e:.3f} kPa   k = {mat.K:.1f} kPa")
    for lab, sg in zip(labels, sigmas):
        print(f"  {lab:18s} sigma_h = {sg:7.4f} kPa")
    print(f"  total fibre stress  {sum(sigmas):7.4f} kPa"
          f"   [{args.homeostasis}]"
          f"{'  (active tone on)' if args.active else ''}")

    feb_kw = dict(rtol=args.rtol, etol=args.etol,
                  min_residual=args.min_residual, max_ups=args.max_ups,
                  opt_iter=args.opt_iter, auto_step=True)
    if args.release_min_residual is not None:
        feb_kw["release_min_residual"] = args.release_min_residual
    if args.full_tangent:
        feb_kw["full_tangent"] = True

    # the fibre contribution as dead nodal forces on the imaged mesh
    S = fiber_stress_tensors(model.elements, model.elem_type,
                             list(zip(sigmas, fibers)))
    forces = nodal_forces_from_stress(h.nodes, model.elements,
                                      model.elem_type, S)

    # The AIM is a deterministic fixed point, so stopping it early only
    # truncates the sequence -- iterate k is the same configuration whether
    # the run was told to stop there or carried on.  So run it once to the
    # tightest tolerance and equilibrate from every iterate.
    #
    # Those equilibrations share nothing: each starts from its own stored
    # X_k.  Serially they are ~15 h on this mesh; as a Slurm array they are
    # the longest single one, ~2 h.  See prestress.ladder.
    work = outdir / "febio" / "aim"

    # Materials 1-4 carry the prescribed fibre stress; material 5, the great
    # vessels, has no myocardium and so no homeostatic state to sit in.  A
    # whole-mesh max is dominated by it -- it is the softest part of the model
    # and spring-supported -- which measures the response of a region the
    # prestressing never addressed.  Report both, and lead with the myocardium.
    myo = h.myocardial_nodes() if h.material is not None else None
    if myo is None:
        print("!! mesh carries no material ids; myocardial metrics skipped")

    def run_the_aim():
        work.mkdir(parents=True, exist_ok=True)

        if args.aim == "mbe":
            solve = make_mbe_solver(model, mat_mbe, mat.pressure, work,
                                    fibers, families=families,
                                    growth=args.fiber_law == "prescribed",
                                    n_steps=args.n_steps, **feb_kw)
        else:
            def solve(X: np.ndarray, k: int) -> np.ndarray:
                feb = write_elastin_feb(work / f"aim_{k:03d}.feb", model, mat,
                                        mat.pressure, coords=X,
                                        nodal_forces=forces,
                                        n_steps=args.n_steps, **feb_kw)
                run_febio(feb)
                return read_node_log(work / f"aim_{k:03d}_pos.txt",
                                     model.n_node)

        tol = min(args.thresholds)
        print("=" * 72)
        if args.scale:
            print(f"AIM to {tol:.1e} relative ({args.scale}, {args.norm})")
        else:
            print(f"AIM to {tol:.1e} mm")
        print("=" * 72)
        X0 = None
        if args.start_from:
            z = np.load(args.start_from)
            X0 = z[sorted(k for k in z.files if k.startswith("X"))[-1]]
            print(f"starting from {args.start_from}")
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
        picked = selected_iterates(aim.residual, args.max_stop_residual)
        print(f"\nstored {len(aim.configs)} iterates; "
              f"{len(picked)} are at or below {args.max_stop_residual} mm "
              f"and will be equilibrated: {picked}")
        print(f"array range for the equil phase: 1-{len(aim.configs)} "
              f"(iterates above the cut exit immediately)")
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
            kw = dict(families=families, n_steps=args.n_steps,
                      start=args.equil_start, release=args.equil_release,
                      release_rtol=args.release_rtol, **feb_kw)
            # mechanobiological equilibrium at fixed mass: the number the
            # ladder reports, and what the forces route solves
            r_eq, x_eq, info = mbe_residual(
                model, mat_mbe, X_k, h.nodes, fibers,
                outdir / "febio" / f"it{k:02d}_equil",
                growth=not args.no_growth, mass_balance=False, **kw)
            hist = info["drift"]
            # the same mixture with mass free to follow the volume change
            if not args.no_mass_balance:
                _, x_gr, gr = mbe_residual(
                    model, mat_mbe, X_k, h.nodes, fibers,
                    outdir / "febio" / f"it{k:02d}_grown",
                    growth=True, mass_balance=True, **kw)
                grown = (gr, x_gr)
        else:
            r_eq, x_eq, hist = equilibrated_forces_residual(
                model, mat, X_k, h.nodes, fibers,
                outdir / "febio" / f"it{k:02d}_equil", sigma=sigmas,
                n_steps=args.n_steps, max_iter=args.equil_max_iter,
                tol=args.equil_tol, **feb_kw)

        U = np.linalg.norm(x_eq - h.nodes, axis=1)
        row = dict(iteration=k, aim_residual=float(r_k), aim_iterations=k,
                   # the whole trajectory on every row, so a ladder still in
                   # progress still draws the full curve under its markers
                   residual=trajectory,
                   equilibrated_max=float(U.max()),
                   equilibrated_p50=float(np.percentile(U, 50)),
                   equilibrated_p99=float(np.percentile(U, 99)),
                   equil_iterations=len(hist))
        if grown is not None:
            info, x_grown = grown
            Ug = np.linalg.norm(x_grown - h.nodes, axis=1)
            row.update(grown_max=float(Ug.max()),
                       grown_p99=float(np.percentile(Ug, 99)),
                       grown_p50=float(np.percentile(Ug, 50)),
                       drift=info["drift"], times=info["times"])
            if myo is not None:
                row["grown_max_myo"] = float(Ug[myo].max())
            print(f"   after G&R: max {Ug.max():.4e}  p99 "
                  f"{np.percentile(Ug, 99):.4e} mm  (loading stage "
                  f"{U.max():.4e} mm)")
        # max|u| alone mixes a drifting pose with real strain; these do not
        m = residual_metrics(h.nodes, x_eq, model.elements, model.elem_type,
                             mask=myo)
        row.update({f"myo_{k}" if myo is not None else k: v
                    for k, v in m.items()})
        print(f"   rigid motion explains {100 * m['rigid_share']:.1f}% of it"
              f"   max |lambda-1| {m['max_stretch']:.4e}"
              f"   max |u| without the pose {m['max_u_rigid_removed']:.4e} mm")
        if myo is not None:
            Um = U[myo]
            row.update(equilibrated_max_myo=float(Um.max()),
                       equilibrated_p50_myo=float(np.percentile(Um, 50)),
                       equilibrated_p99_myo=float(np.percentile(Um, 99)))
            print(f"   myocardium  max {Um.max():.4e}  "
                  f"p99 {np.percentile(Um, 99):.4e}  "
                  f"median {np.percentile(Um, 50):.4e} mm")
            print(f"   whole mesh  max {U.max():.4e}  "
                  f"p99 {np.percentile(U, 99):.4e}  "
                  f"median {np.percentile(U, 50):.4e} mm")
        else:
            print(f"   spurious displacement max {U.max():.4e} mm")

        write_row(outdir, k, row)
        write_vtk(outdir / f"equilibrated_it{k:02d}.vtk", h.nodes,
                  model.elements,
                  point_data={"spurious_displacement": x_eq - h.nodes,
                              "magnitude_mm": U},
                  title=f"equilibrated heart, AIM iterate {k} ({r_k:.2e} mm)")
        return row

    if args.phase == "aim":
        run_the_aim()
        return

    if args.phase == "equil":
        if args.iterate is None:
            raise SystemExit("--phase equil needs --iterate K")
        configs, trajectory = load_iterates(outdir)
        if not 1 <= args.iterate <= len(configs):
            # A Slurm array range is fixed at submit time, before the AIM has
            # run and said how many iterates there are, so it is set
            # generously.  Tasks past the end are a no-op and must exit 0, or
            # an afterok dependency would never let the collect phase run.
            print(f"iterate {args.iterate} is past the {len(configs)} the "
                  f"AIM produced; nothing to do")
            return
        equilibrate(args.iterate, configs[args.iterate - 1], trajectory)
        return

    if args.phase == "collect":
        rows = collect_rows(outdir)
        print(f"collected {len(rows)} rows into {outdir}/summary.json")
    else:                                            # "all", run it serially
        configs, trajectory = run_the_aim()
        for k, X_k in enumerate(configs, start=1):
            equilibrate(k, X_k, trajectory)
        rows = collect_rows(outdir)

    key = "equilibrated_max_myo" if myo is not None else "equilibrated_max"
    print(f"\n AIM residual [mm]   {key} [mm]   ratio")
    for r in rows:
        print(f"   {r['aim_residual']:.3e}          {r[key]:.3e}"
              f"        {r[key] / r['aim_residual']:.2f}")
    print(f"\nwrote results to {outdir}")


if __name__ == "__main__":
    main()
