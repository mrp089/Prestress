#!/usr/bin/env python3
"""The cylinder with an axial boundary condition, so its axial prestretch means something.

The manuscript's cylinder holds one end on an axial symmetry plane and
leaves the other carrying nothing.  Under internal pressure such a tube
shortens -- there is no fibre family along the axis and nothing pulling on
it -- so the AIM reports an elastin prestretch whose axial component is
**below one**: the *in vivo* state is shorter than elastin's own stress-free
state.  Excised arteries do the opposite, retracting by 20 to 40 %.

That is not a failure of the algorithm.  ``G_e`` is whatever the geometry,
the loads and the boundary conditions make it, and a traction-free end is a
boundary condition that says the vessel is attached to nothing.  Avril's
group put the same point the other way round in 2021: with the axial
condition unstated, "the choice of the longitudinal prestretch remained
arbitrary".  The AIM takes the arbitrariness out only once the tether is
committed to, which is what this script does.

Three conditions, each one line of model:

    --axial free      the manuscript's: nothing at the open end
    --axial closed    an end cap, so the end carries p * pi r_i^2 -- the
                      smallest axial load that is not a modelling choice
    --axial <kPa>     a tether, as mean axial Cauchy stress on the wall

and ``--target-gz`` bisects the tether to land on a given axial prestretch,
which is how the measured deposition stretch gets turned into a force.

Everything is reported in the wall's own frame (circumferential, axial,
radial) rather than sorted, because a sorted triple cannot be matched to a
measurement axis.  On this geometry the two agree, which the output states.

    python scripts/cylinder_axial.py --axial free closed 150 --out output/cyl_axial
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

#: Measured for the mouse descending thoracic aorta, for the two quantities
#: this script predicts.  They are *not* the same quantity and the difference
#: is the point: the first is a whole-vessel kinematic measurement, the
#: second a constituent's own deposition stretch.
MEASURED = {
    "lambda_z_in_vivo": (1.6, "nominal in vivo axial stretch of the mouse DTA, "
                              "from the crossover test"),
    "G_e_circumferential": ((1.81, 2.00), "elastin deposition stretch, control mice"),
    "G_e_axial": ((1.52, 1.58), "elastin deposition stretch, control mice"),
}


def wall_frame(x: np.ndarray):
    nx, ny = x[:, 0], x[:, 1]
    rr = np.hypot(nx, ny)
    rr = np.where(rr == 0.0, 1.0, rr)
    return (np.column_stack([-ny / rr, nx / rr, np.zeros_like(rr)]),
            np.tile(np.array([0.0, 0.0, 1.0]), (len(x), 1)),
            np.column_stack([nx / rr, ny / rr, np.zeros_like(rr)]))


def build(mat, geo, axial_stress: float, angle_deg: float | None):
    """Mesh, model, fibre fields and family dicts for one condition."""
    from prestress.febio import cylinder_model
    from prestress.mesh import build_cylinder_mesh

    mesh = build_cylinder_mesh(geo)
    model = cylinder_model(mesh, axial_stress=axial_stress)
    circ, axial, radial = wall_frame(mesh.nodes)

    if angle_deg is None:
        fibers = [circ]
    else:
        # +/- angle_deg from the local AXIAL direction, the convention
        # MaterialParams.fiber_angle_deg documents
        a = np.radians(angle_deg)
        fibers = [np.cos(a) * axial + np.sin(a) * circ,
                  np.cos(a) * axial - np.sin(a) * circ]
        fibers = [f / np.linalg.norm(f, axis=1, keepdims=True) for f in fibers]
    phi = mat.phi_ef / len(fibers)
    families = [dict(c1=mat.c1, c2=mat.c2, lam_dep=mat.lam_dep, phi=phi)
                for _ in fibers]
    return mesh, model, fibers, families, (circ, axial, radial)


def directed_stretches(model, X, x, frame):
    """``(circumferential, axial, radial)`` stretch of ``F_o = dx/dX``.

    Two ways, which agree on this geometry and are reported together as the
    check that they do:

    ``referential``  ``|F M|`` for ``M`` the wall direction in the AIM
                     reference, which is how a deposition stretch is defined;
    ``spatial``      ``1 / sqrt(c . b^-1 . c)`` for ``c`` the wall direction
                     in the deformed configuration, which is what a
                     measurement on the imaged vessel sees.
    """
    from prestress.febio import _gp_directions
    from prestress.kinematics import deformation_gradients

    F = deformation_gradients(X, x, model.elements, model.elem_type)
    b = np.einsum("egik,egjk->egij", F, F)
    binv = np.linalg.inv(b)

    ref, spa = [], []
    for d in frame:
        M = _gp_directions(model, d)
        ref.append(np.median(np.linalg.norm(
            np.einsum("egij,egj->egi", F, M), axis=-1)))
        q = np.einsum("egi,egij,egj->eg", M, binv, M)
        spa.append(np.median(1.0 / np.sqrt(np.clip(q, 1e-300, None))))
    return np.array(ref), np.array(spa)


def radial_profile(model, X, x, frame):
    """``(radius, lam_theta)`` per element, for the thick-wall comparison.

    :func:`directed_stretches` takes a median over every integration point,
    which on this wall collapses a field spanning 34 per cent to one
    number.  That is the right statistic to quote but the wrong one to
    converge: it hides whether the mesh resolves the gradient at all.
    Here each element contributes its own circumferential stretch, the
    radius it sits at in the imaged configuration, and its axial station,
    so the profile can be laid over the analytic one and the ends dropped.

    The radius is the mean of the nodes' own radii, not the radius of the
    mean node.  Averaging the node *positions* first puts the point inside
    the true arc by ``cos(pi / n_theta)`` -- 0.21 per cent at the default
    48 -- and ``lam_theta`` falls about 14 per mm across this wall, so that
    small offset reads as a 0.015 error in stretch.  That is roughly the
    whole discrepancy against the analytic profile, and it does not shrink
    when the radial mesh is refined, so it looks like a floor rather than
    the post-processing artifact it is.
    """
    from prestress.febio import _gp_directions
    from prestress.kinematics import deformation_gradients

    F = deformation_gradients(X, x, model.elements, model.elem_type)
    M = _gp_directions(model, frame[0])              # circumferential
    lam = np.linalg.norm(np.einsum("egij,egj->egi", F, M), axis=-1)

    nodes = x[model.elements]                        # imaged, (e, n, 3)
    rad = np.hypot(nodes[..., 0], nodes[..., 1]).mean(axis=1)
    z = nodes[..., 2].mean(axis=1)
    return rad, lam.mean(axis=1), z


def sorted_principal(model, X, x):
    from prestress.kinematics import deformation_gradients

    F = deformation_gradients(X, x, model.elements, model.elem_type)
    C = np.einsum("egki,egkj->egij", F, F)
    lam = np.sqrt(np.clip(np.linalg.eigvalsh(C), 0.0, None))[..., ::-1]
    return np.median(lam.reshape(-1, 3), axis=0)


def closed_end_stress(mat, geo) -> float:
    """Mean axial Cauchy stress of an end cap: ``p r_i^2 / (r_o^2 - r_i^2)``."""
    return mat.pressure * geo.r_inner ** 2 / (geo.r_outer ** 2 - geo.r_inner ** 2)


def run_one(mat, geo, axial_stress, angle_deg, workdir, max_iter, n_steps,
            unload: bool = True, verbose: bool = True):
    """One AIM at one axial condition, plus the excised vessel it implies."""
    from prestress.aim import make_mbe_solver, run_aim
    from prestress.febio import cylinder_model, read_node_log_all, run_febio, \
        write_mbe_feb
    from prestress.growth import mbe_reference_maps

    workdir = Path(workdir)
    mesh, model, fibers, families, frame = build(mat, geo, axial_stress,
                                                 angle_deg)
    x_ivo = mesh.nodes
    solve = make_mbe_solver(model, mat, mat.pressure, workdir / "aim", fibers,
                            families=families, n_steps=n_steps)
    aim = run_aim(mesh, solve, max_iter=max_iter, verbose=False)
    X = aim.configs[-1]

    ref, spa = directed_stretches(model, X, x_ivo, frame)
    prin = sorted_principal(model, X, x_ivo)
    out = dict(axial_stress=float(axial_stress), fiber_angle=angle_deg,
               iterations=int(aim.iterations),
               residual=float(aim.residual[-1]),
               G_e_referential=dict(zip(("circ", "axial", "radial"),
                                        map(float, ref))),
               G_e_spatial=dict(zip(("circ", "axial", "radial"),
                                    map(float, spa))),
               G_e_principal=[float(v) for v in prin],
               L_reference=float(X[:, 2].max()),
               R_i_reference=float(np.hypot(X[:, 0], X[:, 1]).min()))

    if unload:
        # An excised vessel carries neither pressure nor tether, so the
        # unloaded model is the one with no end load at all -- this is the
        # configuration the crossover test measures the in vivo stretch
        # against.
        free = cylinder_model(mesh, axial_stress=0.0, end_load="nodal")
        J_ref, lam_o = mbe_reference_maps(model, X, x_ivo, fibers)
        d = workdir / "unloaded"
        d.mkdir(parents=True, exist_ok=True)
        feb = write_mbe_feb(d / "run.feb", free, mat, 0.0, X, J_ref=J_ref,
                            lam_o=lam_o, fibers=fibers, families=families,
                            growth=False, mass_balance=False,
                            n_steps=n_steps, auto_step=True)
        run_febio(feb, plugin=True)
        xs, _ = read_node_log_all(d / "run_pos.txt", free.n_node)
        xu = xs[-1]
        ru = np.hypot(xu[:, 0], xu[:, 1])
        out["unloaded"] = dict(L=float(xu[:, 2].max()),
                               r_i=float(ru.min()),
                               h=float(ru.max() - ru.min()))
        out["lambda_z_in_vivo"] = float(geo.length / xu[:, 2].max())
        out["lambda_theta_in_vivo"] = float(geo.r_mid
                                            / (0.5 * (ru.min() + ru.max())))

    if verbose:
        tag = ("free" if not axial_stress
               else f"{axial_stress:.1f} kPa axial")
        print(f"  {tag:>16s}  {aim.iterations:3d} it, residual "
              f"{aim.residual[-1]:.2e} mm   G_e (c, z, r) = "
              f"{ref[0]:.4f} {ref[1]:.4f} {ref[2]:.4f}"
              + (f"   lambda_z^iv {out['lambda_z_in_vivo']:.4f}"
                 if unload else ""))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axial", nargs="+", default=["free", "closed"],
                    help="one or more end conditions: 'free', 'closed', or a "
                         "mean axial Cauchy stress in kPa")
    ap.add_argument("--target-gz", type=float, default=None,
                    help="bisect the end traction until the axial component "
                         "of G_e reaches this value; 1.52-1.58 is what is "
                         "measured for the mouse DTA")
    ap.add_argument("--fiber-angle", type=float, default=None,
                    help="two diagonal families at +/- this angle from the "
                         "axial direction instead of one circumferential "
                         "family, sharing the same phi_ef. A purely "
                         "circumferential family carries no axial load at "
                         "all, which leaves the tether entirely on elastin.")
    ap.add_argument("--preset", default="implied")
    ap.add_argument("--out", default="output/cyl_axial")
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--n-steps", type=int, default=5)
    ap.add_argument("--bisect-iter", type=int, default=12)
    args = ap.parse_args()

    from prestress import PRESETS, CylinderGeometry

    mat = PRESETS[args.preset]
    geo = CylinderGeometry()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sig_closed = closed_end_stress(mat, geo)
    area = np.pi * (geo.r_outer ** 2 - geo.r_inner ** 2)
    print(f"cylinder {geo.r_inner}-{geo.r_outer} mm x {geo.length} mm, "
          f"{mat.pressure_mmHg:g} mmHg, c_e = {mat.c_e:g} kPa"
          + (f", two families at +/-{args.fiber_angle:g} deg from the axis"
             if args.fiber_angle is not None else
             ", one circumferential family"))
    print(f"end cap would carry {sig_closed:.2f} kPa over {area:.5f} mm^2 "
          f"= {sig_closed * area:.3f} mN\n")

    results = []
    for spec in args.axial:
        if spec == "free":
            s = 0.0
        elif spec == "closed":
            s = sig_closed
        else:
            s = float(spec)
        results.append(run_one(mat, geo, s, args.fiber_angle,
                               out / f"s{spec}", args.max_iter, args.n_steps))

    if args.target_gz is not None:
        print(f"\n--- bisecting the tether for G_e axial = {args.target_gz} ---")
        lo, hi = 0.0, max(sig_closed, 100.0)
        cache = {}

        def gz(s):
            if s not in cache:
                r = run_one(mat, geo, s, args.fiber_angle,
                            out / f"bisect{s:.2f}", args.max_iter,
                            args.n_steps, unload=False)
                cache[s] = (r["G_e_referential"]["axial"], r)
            return cache[s][0]

        # bracket upwards first: nothing says the target is reachable
        while gz(hi) < args.target_gz and hi < 1e5:
            lo, hi = hi, hi * 2.0
        if gz(hi) < args.target_gz:
            print(f"  not reachable below {hi:.0f} kPa")
        else:
            for _ in range(args.bisect_iter):
                mid = 0.5 * (lo + hi)
                if gz(mid) < args.target_gz:
                    lo = mid
                else:
                    hi = mid
            s = 0.5 * (lo + hi)
            print(f"\n  tether {s:.1f} kPa = {s * area:.3f} mN gives "
                  f"G_e axial {gz(s):.4f}")
            results.append(run_one(mat, geo, s, args.fiber_angle,
                                   out / "target", args.max_iter,
                                   args.n_steps))
            results[-1]["is_target"] = True

    print("\n--- summary ---")
    print("  axial load        G_e circ   G_e axial  G_e radial  "
          "lambda_z^iv   sorted principal")
    for r in results:
        g = r["G_e_referential"]
        p = r["G_e_principal"]
        s = ("free" if not r["axial_stress"]
             else f"{r['axial_stress']:.1f} kPa")
        print(f"  {s:>14s}   {g['circ']:8.4f}   {g['axial']:8.4f}   "
              f"{g['radial']:8.4f}   "
              f"{r.get('lambda_z_in_vivo', float('nan')):9.4f}   "
              f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}")
    print("\n  measured, mouse descending thoracic aorta:")
    for k, (v, src) in MEASURED.items():
        txt = f"{v[0]}-{v[1]}" if isinstance(v, tuple) else f"{v}"
        print(f"    {k:24s} {txt:>12s}   ({src})")

    (out / "cylinder_axial.json").write_text(json.dumps(
        dict(preset=args.preset, fiber_angle=args.fiber_angle,
             closed_end_stress=float(sig_closed), wall_area=float(area),
             measured={k: v[0] for k, v in MEASURED.items()},
             runs=results), indent=2))
    print(f"\nwrote {out / 'cylinder_axial.json'}")


if __name__ == "__main__":
    main()
