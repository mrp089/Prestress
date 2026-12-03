#!/usr/bin/env python3
"""Does the floor follow from the fibre-force mismatch alone?

`docs/heart.md` explains the equilibrated floor as a model gap rather than an
AIM error: the AIM's forward model carries the fibre families as a load
assembled **once** on the imaged geometry with the directions as given, while
the mixture carries them as a follower stress along **convected** directions.
At the AIM's fixed point the two configurations coincide, so the whole
difference between the two models is one force field,

    df_a = -int [ sigma_ef(n) - sigma_ef(m) ] . grad(N_a) dv ,
                                       n = F_o m / |F_o m| ,  F_o = dx/dX*

and the floor should be whatever that force field pushes the structure to,

    d_inf  ~=  || K^-1 df ||_inf .

That has been an explanation, not a measurement.  This script measures it.

The trick is that **both** models are the same elastin problem with a
different fibre load, so no mixture solve and no stiffness assembly is needed
-- the elastin solver alone gives K^-1 to all the accuracy there is:

    internal elastin force = F_pressure + f_dead   -> x_0  (the AIM's answer)
    internal elastin force = F_pressure + f_foll   -> x_1

and `x_1 - x_0` is the response to `df = f_foll - f_dead`.  If the mechanism
is right, `max|x_1 - x_0|` reproduces the floor that the `prestress_mbe`
material measures, from a completely different code path.

Scaling `df` by alpha tests the `K^-1` half of the claim: a linear response
means the floor really is a fixed perturbation through a fixed compliance,
not a nonlinear effect.

    python scripts/predict_floor.py [--alphas 0.5 1 2] [--max-iter 20]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prestress import PRESETS, CylinderGeometry
from prestress.aim import make_solver, run_aim
from prestress.febio import _as_model, read_node_log, run_febio, write_elastin_feb
from prestress.kinematics import (convect_directions, deformation_gradients,
                                  fiber_stress_tensors,
                                  nodal_forces_from_stress,
                                  stress_from_gp_directions)
from prestress.material import fiber_cauchy_stress
from prestress.mesh import build_cylinder_mesh


def circumferential(nodes: np.ndarray) -> np.ndarray:
    x, y = nodes[:, 0], nodes[:, 1]
    r = np.hypot(x, y)
    r[r == 0.0] = 1.0
    return np.column_stack([-y / r, x / r, np.zeros_like(r)])


def elastin_solve(mesh, mat, pressure, X, forces, work: Path,
                  stem: str) -> np.ndarray:
    """The AIM's own black box: elastin on ``X`` under pressure + ``forces``."""
    work.mkdir(parents=True, exist_ok=True)
    feb = write_elastin_feb(work / f"{stem}.feb", mesh, mat, pressure,
                            coords=X, nodal_forces=forces, n_steps=5)
    run_febio(feb)
    return read_node_log(work / f"{stem}_pos.txt", mesh.n_node)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", default="implied")
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[0.25, 0.5, 1.0, 2.0, 4.0],
                    help="multipliers on df, to test linearity")
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args()

    work = Path(args.workdir) if args.workdir else ROOT / "output/predict_floor"
    mat = PRESETS[args.preset]
    mesh = build_cylinder_mesh(CylinderGeometry())
    model = _as_model(mesh)
    x = mesh.nodes                      # the imaged geometry
    et = model.elem_type
    el = model.elements

    # ---- the AIM, exactly as the ladder runs it -------------------------
    solve = make_solver(mesh, mat, mat.pressure, work / "aim", mode="nodal")
    aim = run_aim(mesh, solve, max_iter=args.max_iter, verbose=False)
    Xs = aim.configs[-1]
    r_inf = float(aim.residual[-1])
    print(f"AIM: {aim.iterations} iterations, final residual {r_inf:.3e} mm")

    # ---- the two fibre force fields -------------------------------------
    sigma_h = fiber_cauchy_stress(mat, mat.lam_dep)
    m = circumferential(x)
    # what the AIM assembles: directions as given, once, on the image
    S_dead = fiber_stress_tensors(el, et, [(sigma_h, m)], deviatoric=True)
    f_dead = nodal_forces_from_stress(x, el, et, S_dead)
    # what the mixture carries: the same M convected from X* to the image
    F_o = deformation_gradients(Xs, x, el, et)
    n = convect_directions(m, F_o, el, et)
    S_foll = stress_from_gp_directions([(sigma_h, n)], deviatoric=True)
    f_foll = nodal_forces_from_stress(x, el, et, S_foll)

    df = f_foll - f_dead
    # the fibre rotation between X* and the image, which is what df is made of
    from prestress.elements import element_for
    m_gp = np.einsum("gn,eni->egi", element_for(et).values(), m[el])
    m_gp /= np.linalg.norm(m_gp, axis=-1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(
        np.einsum("egi,egi->eg", n, m_gp), -1.0, 1.0)))
    print(f"sigma_h {sigma_h:.4f} kPa   fibre rotation X*->image: "
          f"median {np.median(ang):.3f} deg, max {ang.max():.3f} deg")
    print(f"|df| max {np.abs(df).max():.4e}   "
          f"|f_dead| max {np.abs(f_dead).max():.4e}   "
          f"ratio {np.abs(df).max() / np.abs(f_dead).max():.4e}")
    print(f"resultant of df {np.linalg.norm(df.sum(axis=0)):.3e} "
          f"(self-equilibrated if ~0)")

    # ---- baseline: the AIM's own model, which should land on the image --
    x0 = elastin_solve(mesh, mat, mat.pressure, Xs, f_dead, work, "base")
    print(f"\nbaseline  max|x_0 - x| {np.abs(x0 - x).max():.3e} mm "
          f"(the AIM residual, {r_inf:.3e})")

    # ---- the same model with the mixture's fibre load --------------------
    print(f"\n{'alpha':>7} {'max|u| [mm]':>14} {'max|u|/alpha':>14}")
    rows = []
    for a in args.alphas:
        xa = elastin_solve(mesh, mat, mat.pressure, Xs, f_dead + a * df,
                           work, f"pert_{a:g}".replace(".", "p"))
        u = float(np.linalg.norm(xa - x0, axis=1).max())
        rows.append((a, u))
        print(f"{a:7.3g} {u:14.4e} {u / a:14.4e}")

    base = [u for a, u in rows if a == 1.0]
    if base:
        print(f"\npredicted floor  max|K^-1 df|  = {base[0]:.4e} mm")
    lin = np.array([u / a for a, u in rows])
    print(f"linearity: max|u|/alpha spread "
          f"{lin.min():.4e} .. {lin.max():.4e} "
          f"({100 * (lin.max() / lin.min() - 1):.2f} % over "
          f"{min(a for a, _ in rows):g}-{max(a for a, _ in rows):g}x)")


if __name__ == "__main__":
    main()
