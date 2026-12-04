"""Pressure-diameter response of the prestressed wall, in the directions a
measurement reports.

``scripts/prestretch_hist.py`` histograms the three principal stretches of
``G_e``.  Two things keep those numbers from being comparable to anything
measured:

* They are *sorted*, not *directed*.  Nothing checks that the largest one is
  circumferential; at the aorta's branch junctions it almost certainly is
  not, and those are exactly the elements in the tail.
* They are one point on a curve.  ``lambda_1 - 1 = 2.4 %`` is the strain from
  the AIM's reference to the imaged geometry, which spans 0 to 97 mmHg.  MRI
  reports circumferential strain over *pulse* pressure, about 40 mmHg.
  Comparing the two through a nonlinear curve is not an argument.

This script fixes both.  It projects onto the wall's own
(circumferential, axial, radial) frame rather than diagonalising, and it
sweeps the pressure so the model produces the same quantity a scan does:
circumferential strain between two pressures.

The forward model is the constrained mixture carried **constitutively**
(``growth=0``), not the mechanobiologically equilibrated one.  A scan sees
the acute elastic response of the wall as it is; mechanobiological
equilibrium is where the wall would end up if it had time to remodel at that
pressure, which is a different experiment.

Every stretch here is measured against the **imaged** configuration, because
that is what a scan measures against: the diastolic frame is the reference
for MRI strain.  So ``lambda_c(p_image) = 1`` by construction, and the sweep
says how the wall moves away from it.

Usage (FEBio is only on the cluster, so this runs there)::

    python scripts/pressure_diameter.py --case aorta \\
        --ladder output/aorta_k1_p97_mbe --out output/pd_aorta.npz

    python scripts/pressure_diameter.py --case cylinder \\
        --preset implied --out output/pd_cylinder.npz
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

# mmHg at which the sweep is run.  Dense through the physiological range,
# because that is where the comparison lives, and sparse outside it.
PRESSURES = (0.0, 10.0, 20.0, 40.0, 60.0, 80.0, 97.0, 110.0, 120.0, 140.0,
             160.0)
AXES = ("circumferential", "axial", "radial")


def _ramp(c_from: float, c_to: float, factor: float, tol: float):
    """Stiffness continuation steps, each with the tolerance to solve it to.

    Only the last step has to be accurate: the ones before it exist to give
    the next AIM a starting configuration close enough that its first step
    does not invert anything.
    """
    steps, c = [], float(c_from)
    while c * factor > c_to:
        c *= factor
        steps.append(c)
    steps.append(float(c_to))
    return [(c, 1e-2 if i < len(steps) - 1 else tol)
            for i, c in enumerate(steps)]


def unit(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def directional_stretch(F: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Stretch along SPATIAL directions ``dirs``, for the map ``F``.

    A material line whose *deformed* direction is the unit vector ``c`` came
    from ``M`` proportional to ``F^-1 c`` and was stretched by

        lambda = |c| / |F^-1 c| = 1 / sqrt(c . (F F^T)^-1 . c) ,

    which is the left Cauchy-Green tensor ``b = F F^T`` evaluated in the
    configuration the direction field lives in.  Diagonalising ``C = F^T F``
    instead gives the principal stretches, which are sorted rather than
    directed and so cannot be matched to a measurement axis.

    ``F`` is ``(n_elem, n_gp, 3, 3)`` and ``dirs`` is ``(n_elem, 3, 3)`` --
    one frame per element, three unit vectors each.  Returns
    ``(n_elem, n_gp, 3)``.
    """
    b = np.einsum("egik,egjk->egij", F, F)                  # F F^T
    binv = np.linalg.inv(b)
    # c . binv . c for each of the three frame vectors, broadcast over gp
    q = np.einsum("eai,egij,eaj->ega", dirs, binv, dirs)
    return 1.0 / np.sqrt(np.clip(q, 1e-300, None))


# ------------------------------------------------------------------ cases

def _cylinder_case(args):
    """Mesh, fibres, material and the AIM-E reference for the cylinder."""
    from prestress import PRESETS, CylinderGeometry
    from prestress.aim import make_mbe_solver, run_aim
    from prestress.febio import _as_model
    from prestress.mesh import build_cylinder_mesh

    mat = PRESETS[args.preset]
    mesh = build_cylinder_mesh(CylinderGeometry())
    model = _as_model(mesh)
    x = mesh.nodes
    nx, ny = x[:, 0], x[:, 1]
    rr = np.hypot(nx, ny)
    rr[rr == 0.0] = 1.0
    circ = np.column_stack([-ny / rr, nx / rr, np.zeros_like(rr)])
    axial = np.tile(np.array([0.0, 0.0, 1.0]), (len(x), 1))
    radial = np.column_stack([nx / rr, ny / rr, np.zeros_like(rr)])
    fibers = [circ]

    solve = make_mbe_solver(model, mat, mat.pressure,
                            Path(args.workdir) / "aim", fibers, n_steps=5,
                            laugon=args.laugon, augtol=args.augtol)
    aim = run_aim(mesh, solve, max_iter=args.max_iter, verbose=False)
    print(f"  cylinder AIM-E: {aim.iterations} iterations, "
          f"residual {aim.residual[-1]:.3e} mm")
    frame = {"circumferential": circ, "axial": axial, "radial": radial}
    return model, mat, fibers, None, aim.configs[-1], x, frame


def _aorta_case(args):
    from prestress import PRESETS
    from prestress.febio import wall_model
    from prestress.ladder import load_iterates
    from run_aorta import build_wall
    import dataclasses

    _, mesh, _, _, _ = build_wall(Path("output/aorta/radius.npz"), args.src,
                                  args.thickness_frac)
    model = wall_model(mesh, k_outer=args.k_outer)
    nf = mesh.node_fields
    f1, f2 = nf["fib1"], nf["fib2"]
    fibers = [f1, f2]

    mat = PRESETS["aorta"]
    if args.c_e is not None:
        mat = dataclasses.replace(mat, c_e=args.c_e)
    mat = dataclasses.replace(mat, pressure_mmHg=args.image_mmhg)
    families = [dict(c1=mat.c1, c2=mat.c2, lam_dep=mat.lam_dep,
                     phi=mat.phi_per_family) for _ in fibers]

    # The AIM reference is a property of the MATERIAL, not just the image:
    # a softer elastin needs a smaller reference to reach the same geometry
    # under the same pressure.  Reusing the c_e = 1000 ladder with c_e = 270
    # therefore sweeps a reference that belongs to a different problem --
    # the wall inflates past the image by 40 mmHg and the exponential fibre
    # law diverges by 60.  So any c_e that is not the ladder's gets its own
    # AIM-E run here.
    configs, res = load_iterates(Path(args.ladder))
    print(f"  aorta ladder (c_e {PRESETS['aorta'].c_e:g} kPa): "
          f"{len(configs)} iterates, final residual {res[-1]:.3e} mm")
    X = configs[-1]

    if args.recompute_aim or args.c_e is not None:
        from prestress.aim import make_mbe_solver, run_aim
        feb_kw = dict(rtol=args.rtol, etol=args.etol,
                      min_residual=args.min_residual, max_ups=args.max_ups,
                      opt_iter=args.opt_iter, auto_step=True,
                      laugon=args.laugon, augtol=args.augtol)
        # Softening the wall in one jump does not work.  Starting the AIM at
        # the imaged geometry with c_e = 270 gives max|U| = 2.68 mm on the
        # first iterate, and by the third the half-step has pushed two
        # integration points -- the branch-junction wedges the mesh already
        # flags -- through det(F_o) <= 0.  So walk the stiffness down,
        # starting each AIM from the reference the previous one converged
        # to, which keeps every step small.
        for c, tol in _ramp(PRESETS["aorta"].c_e, mat.c_e, args.ramp_factor,
                            args.aim_tol):
            m = dataclasses.replace(mat, c_e=c)
            fams = [dict(f, c1=m.c1) for f in families]
            solve = make_mbe_solver(model, m, m.pressure,
                                    Path(args.workdir) / f"aim_ce{c:.0f}",
                                    fibers, families=fams,
                                    n_steps=args.n_steps, **feb_kw)
            aim = run_aim(model, solve, max_iter=args.max_iter, tol=tol,
                          beta0=args.beta0, X0=X)
            X = aim.configs[-1]
            print(f"  AIM-E at c_e {c:7.1f} kPa: {aim.iterations:3d} "
                  f"iterations, residual {aim.residual[-1]:.3e} mm")

    # With f1 = c*ax + s*circ and f2 = c*ax - s*circ, the sum and difference
    # of the two diagonal families recover the wall's own axes.  This is the
    # frame scripts/check_principal_frame.py measures the principal
    # directions against.
    axial = unit(f1 + f2)
    circ = unit(f1 - f2)
    radial = unit(np.cross(axial, circ))
    frame = {"circumferential": circ, "axial": axial, "radial": radial}
    return model, mat, fibers, families, X, mesh.nodes, frame


# ------------------------------------------------------------------ sweep

def solve_at(model, mat, X, fibers, families, J_ref, lam_o, p_mmhg, workdir,
             n_steps, feb_kw):
    """One forward solve of the constitutive mixture at ``p_mmhg``."""
    import dataclasses

    from prestress.febio import read_node_log_all, run_febio, write_mbe_feb

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    p_kpa = dataclasses.replace(mat, pressure_mmHg=p_mmhg).pressure
    feb = write_mbe_feb(workdir / "pd.feb", model, mat, p_kpa, X,
                        J_ref=J_ref, lam_o=lam_o, fibers=fibers,
                        families=families, growth=False, mass_balance=False,
                        n_steps=n_steps, **feb_kw)
    run_febio(feb, plugin=True)
    xs, _ = read_node_log_all(workdir / "pd_pos.txt", model.n_node)
    if len(xs) == 0:
        raise RuntimeError(f"no output written for {feb}")
    return xs[-1]


def elem_frame(model, frame):
    """Nodal direction fields averaged onto elements: ``(n_elem, 3, 3)``."""
    return np.stack([unit(frame[a][model.elements].mean(axis=1))
                     for a in AXES], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=("cylinder", "aorta"), required=True)
    ap.add_argument("--ladder", default="output/aorta_k1_p97_mbe",
                    help="AIM-E output directory (aorta); the last iterate "
                         "is the reference the sweep loads from")
    ap.add_argument("--preset", default="implied",
                    help="cylinder material preset")
    ap.add_argument("--c-e", type=float, default=None,
                    help="override the elastin stiffness [kPa]; Table 1 says "
                         "1000, three independent routes say 160-275")
    ap.add_argument("--image-mmhg", type=float, default=97.0,
                    help="the pressure the imaged geometry sits at, which is "
                         "the pressure the AIM reference was solved for")
    ap.add_argument("--pressures", type=float, nargs="+", default=None)
    ap.add_argument("--src", default=None)
    ap.add_argument("--thickness-frac", type=float, default=0.10)
    ap.add_argument("--k-outer", type=float, default=1.0)
    ap.add_argument("--max-iter", type=int, default=18)
    ap.add_argument("--aim-tol", type=float, default=1e-6,
                    help="AIM stopping tolerance when the reference is "
                         "recomputed; below the floor it is a stall detector")
    ap.add_argument("--ramp-factor", type=float, default=0.75,
                    help="largest stiffness ratio between two steps of the "
                         "continuation that walks c_e down to --c-e")
    ap.add_argument("--beta0", type=float, default=0.5,
                    help="the AIM's first step; smaller is safer on a soft "
                         "wall, where a half step can invert an element")
    ap.add_argument("--recompute-aim", action="store_true",
                    help="solve the AIM-E here instead of loading --ladder. "
                         "Implied by --c-e, because the reference belongs to "
                         "the material it was solved for.")
    ap.add_argument("--n-steps", type=int, default=10)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--out", default=None)
    # solver, matched to the drivers
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--etol", type=float, default=1e-8)
    ap.add_argument("--min-residual", type=float, default=1e-10)
    ap.add_argument("--max-ups", type=int, default=10)
    ap.add_argument("--opt-iter", type=int, default=30)
    # The stored AIM-E references were solved with the bulk penalty
    # (launch_v2b.sh passes --no-laugon on every phase).  Sweeping them with
    # an augmented Lagrangian is the same operator mismatch this whole study
    # is about, and it does not even converge: at augtol 1e-8 the aorta's
    # augmentation loop creeps by 1e-9 per pass and never arrives, after
    # writing 600 MB of per-augmentation output.
    ap.add_argument("--laugon", action="store_true",
                    help="enforce incompressibility with an augmented "
                         "Lagrangian rather than the bulk penalty the AIM-E "
                         "references were solved with")
    ap.add_argument("--augtol", type=float, default=1e-4,
                    help="augmentation tolerance when --laugon is given; the "
                         "writer's own default of 1e-8 is unreachable here")
    args = ap.parse_args()

    warnings.filterwarnings("ignore")
    if args.src is None:
        from run_aorta import SRC
        args.src = SRC
    out = Path(args.out or f"output/pd_{args.case}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.workdir is None:
        args.workdir = f"output/febio_pd_{args.case}"
    pressures = list(args.pressures or PRESSURES)
    if args.image_mmhg not in pressures:
        pressures.append(args.image_mmhg)
    pressures.sort()

    from prestress.growth import mbe_reference_maps
    from prestress.kinematics import deformation_gradients

    build = _cylinder_case if args.case == "cylinder" else _aorta_case
    model, mat, fibers, families, X, x_img, frame = build(args)
    print(f"  {model.n_elem} elements, {model.n_node} nodes, "
          f"c_e {mat.c_e:g} kPa, imaged at {args.image_mmhg:g} mmHg")

    # The homeostatic state is a property of the imaged configuration, so
    # these maps are built once, from F_o = d(image)/dX, and held fixed while
    # the pressure moves.
    J_ref, lam_o = mbe_reference_maps(model, X, x_img, fibers)
    dirs = elem_frame(model, frame)

    feb_kw = dict(rtol=args.rtol, etol=args.etol,
                  min_residual=args.min_residual, max_ups=args.max_ups,
                  opt_iter=args.opt_iter, auto_step=True,
                  laugon=args.laugon, augtol=args.augtol)

    # G_e itself, projected: the first thing the histogram could not say
    F_o = deformation_gradients(X, x_img, model.elements, model.elem_type)
    lam_o_dir = directional_stretch(F_o, dirs)
    print("\n  G_e projected onto the wall frame (median over elements):")
    for a, j in zip(AXES, range(3)):
        v = lam_o_dir[..., j].ravel()
        print(f"    {a:17s} {np.median(v):.4f}   "
              f"({np.percentile(v, 5):.4f}-{np.percentile(v, 95):.4f} "
              f"5-95 %)")

    rows, fields = [], {}
    for p in pressures:
        work = Path(args.workdir) / f"p{p:g}".replace(".", "_")
        try:
            x_p = solve_at(model, mat, X, fibers, families, J_ref, lam_o,
                           p, work, args.n_steps, feb_kw)
        except RuntimeError as exc:
            print(f"  {p:6.1f} mmHg: FEBio did not converge "
                  f"-- {str(exc).splitlines()[0]}")
            rows.append(dict(mmhg=p, failed=True))
            continue
        # measured against the IMAGE, which is what a scan measures against
        G = deformation_gradients(x_img, x_p, model.elements, model.elem_type)
        lam = directional_stretch(G, dirs)
        med = [float(np.median(lam[..., j])) for j in range(3)]
        rows.append(dict(mmhg=p, **dict(zip(AXES, med))))
        fields[f"lam_{p:g}"] = lam.astype(np.float32)
        print(f"  {p:6.1f} mmHg:  circ {med[0]:.5f}  axial {med[1]:.5f}  "
              f"radial {med[2]:.5f}")

    np.savez_compressed(out, pressures=np.array([r["mmhg"] for r in rows]),
                        G_e_frame=lam_o_dir.astype(np.float32), **fields)
    (out.with_suffix(".json")).write_text(json.dumps(
        dict(case=args.case, c_e=float(mat.c_e),
             image_mmhg=args.image_mmhg, rows=rows), indent=2))
    print(f"\nwrote {out} and {out.with_suffix('.json')}")

    _report(rows, args.image_mmhg)


def _report(rows, image_mmhg: float) -> None:
    """The two numbers a measurement can be held against."""
    ok = {r["mmhg"]: r for r in rows if not r.get("failed")}

    def strain(p1, p2):
        if p1 not in ok or p2 not in ok:
            return None
        return ok[p2]["circumferential"] / ok[p1]["circumferential"] - 1.0

    print()
    s = strain(80.0, 120.0)
    if s is not None:
        print(f"  circumferential strain, 80 -> 120 mmHg : {100 * s:6.2f} %")
        print("    MRI, descending aorta over pulse pressure: "
              "11.4 +- 2.2 % young, 4.8 % older")
    s = strain(0.0, image_mmhg)
    if s is not None:
        print(f"  circumferential strain, 0 -> {image_mmhg:g} mmHg : "
              f"{100 * s:6.2f} %")
        print("    this is the span the AIM's G_e covers, so it is the "
              "number the histogram's median reports")


if __name__ == "__main__":
    main()
