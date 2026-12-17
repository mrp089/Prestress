#!/usr/bin/env python3
"""L2 error of the recovered stress-free cylinder against the thick wall.

The AIM returns nodal positions ``X_e``, and the thick-wall inverse at the
FEM's own bulk modulus (``thickwall.solve(w, K=...)``) gives the exact ones:
``X = R(r) e_r + z / G_z e_z``.  Two norms over the imaged wall,

    e_X = |X_h - X|      / |x - X|         order 2 expected for hex8
    e_G = |G_h - G|_F    / |G - I|_F       order 1 expected

with ``G = dx/dX``.  Both are relative to the prestress itself rather than to
the size of the vessel, and both leave out ``z > L/4``, where the dead end
load carries the resultant but not the distribution of the axial stress.

Nothing is averaged or interpolated to a radius first.  The shell profile in
``plot_mesh_convergence.py`` compares an element mean with the exact value at
the element centre, and that mismatch alone is more than half of what it
plots.

A mesh only says something about the mesh if its AIM residual is small enough,
and the residual in ``|U|`` understates the error it leaves in ``X``: the
softest modes of the forward map respond at about 0.015, so ``X`` can be off
by much more than ``U``.  Earlier iterates are therefore measured as well when
they were kept, and the drift between them is printed beside the error.  A
drift means the iteration is not done.  No drift is not proof that it is: a
stalled iteration does not move either, so read it with the residual.

``interp.`` is the error of the exact positions sampled at the nodes, which is
what these elements can represent.  It is not a lower bound: the best fit in
L2 is a little better than the interpolant.

    python scripts/l2_convergence.py DIR_OR_NPZ [...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def exact(bulk: float, n: int = 4001):
    """Callables ``R(r), G_r(r), G_theta(r)`` and ``G_z`` of the thick wall.

    The meshed wall is a polygon, so its quadrature points dip below ``r_i``
    by the sagitta, ``r_i (1 - cos(pi / n_theta))``.  The fields are smooth
    and the dip is under two per cent of the wall, so the spline is continued
    over it.
    """
    from scipy.interpolate import CubicSpline
    from thickwall import CE_EQ11, solve, wall

    st = solve(wall("axial"), K=bulk * CE_EQ11, n=n)
    r = st["r"]
    return (CubicSpline(r, st["R"]), CubicSpline(r, st["lam_r"]),
            CubicSpline(r, st["lam_t"]), float(st["lam_z"]))


def norms(X_h, mesh, ref, z_max: float) -> dict:
    """Relative L2 errors of ``X_h`` and of ``dx/dX_h`` over ``z < z_max``."""
    from prestress.elements import _hex8_grad, _hex8_val

    R, Gr, Gt, Gz = ref
    el = mesh.hexes[mesh.nodes[mesh.hexes][..., 2].mean(axis=1) < z_max]
    xe, Xe = mesh.nodes[el], X_h[el]

    def exact_at(x):
        r = np.hypot(x[..., 0], x[..., 1])
        er = np.stack([x[..., 0] / r, x[..., 1] / r, 0 * r], -1)
        et = np.stack([-x[..., 1] / r, x[..., 0] / r, 0 * r], -1)
        ez = np.zeros_like(er)
        ez[..., 2] = 1.0
        X = R(r)[..., None] * er + (x[..., 2] / Gz)[..., None] * ez
        dy = lambda v: v[..., :, None] * v[..., None, :]        # noqa: E731
        G = (Gr(r)[..., None, None] * dy(er) + Gt(r)[..., None, None] * dy(et)
             + Gz * dy(ez))
        return X, G

    p1, w1 = np.polynomial.legendre.leggauss(3)
    num = den = vol = 0.0
    for i in range(3):
        for j in range(3):
            for k in range(3):
                xi = np.array([p1[i], p1[j], p1[k]])
                N, dN = _hex8_val(xi), _hex8_grad(xi)
                dv = w1[i] * w1[j] * w1[k] * np.linalg.det(
                    np.einsum("eni,nj->eij", xe, dN))
                x = np.einsum("n,eni->ei", N, xe)
                Xx, _ = exact_at(x)
                num += (dv * ((np.einsum("n,eni->ei", N, Xe) - Xx) ** 2).sum(-1)).sum()
                den += (dv * ((x - Xx) ** 2).sum(-1)).sum()
                vol += dv.sum()
    gn = gd = 0.0
    for xi in np.array(np.meshgrid(*3 * [[-1, 1]])).reshape(3, -1).T / np.sqrt(3):
        N, dN = _hex8_val(xi), _hex8_grad(xi)
        Jx = np.einsum("eni,nj->eij", xe, dN)
        JX = np.einsum("eni,nj->eij", Xe, dN)
        dv = np.linalg.det(Jx)
        _, G = exact_at(np.einsum("n,eni->ei", N, xe))
        gn += (dv * ((Jx @ np.linalg.inv(JX) - G) ** 2).sum((-1, -2))).sum()
        gd += (dv * ((G - np.eye(3)) ** 2).sum((-1, -2))).sum()
    return dict(e_X=float(np.sqrt(num / den)), e_G=float(np.sqrt(gn / gd)),
                e_X_mm=float(np.sqrt(num / vol)))


def load(p: Path):
    """``(meta, {iterate: X})`` from a run folder or an extracted .npz."""
    p = p / "X_e.npz" if p.is_dir() else p
    z = np.load(p)
    return json.loads(str(z["meta"])), {int(k[1:]): z[k] for k in z.files
                                        if k != "meta"}


def measure(p: Path) -> dict:
    from prestress.mesh import build_cylinder_mesh
    from prestress.params import CylinderGeometry

    d, its = load(p)
    m, g = d["mesh"], d["table1"]["geometry_mm"]
    mesh = build_cylinder_mesh(CylinderGeometry(
        r_inner=g["a_o"], thickness=g["h_o"], length=m["length"],
        n_theta=m["n_theta"], n_r=m["n_r"], n_z=m["n_z"]))
    ref = exact(d["bulk_ratio"])
    z_max = 0.25 * m["length"] + 1e-9
    last = max(its)
    out = norms(its[last], mesh, ref, z_max)
    # the interpolant of the exact field: the best these elements could do
    R, _, _, Gz = ref
    r = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1])
    s = (R(r) / r)[:, None]
    best = norms(np.column_stack([mesh.nodes[:, :2] * s,
                                  mesh.nodes[:, 2] / Gz]), mesh, ref, z_max)
    out.update(name=p.name.replace(".npz", ""), n_r=m["n_r"],
               n_theta=m["n_theta"], n_z=m["n_z"], iterate=last,
               residual=d["aim"]["residual"], best_X=best["e_X"],
               best_G=best["e_G"],
               earlier={k: norms(its[k], mesh, ref, z_max)
                        for k in sorted(its) if k != last})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    rows = [measure(p) for p in args.runs]
    print(f"{'run':18s} {'n_r':>3} {'n_th':>4} {'n_z':>3} {'it':>3} "
          f"{'residual':>9} | {'e_X %':>8} {'interp.':>8} {'drift':>8} | "
          f"{'e_G %':>8} {'interp.':>8} {'drift':>8}")
    for r in rows:
        prev = r["earlier"][max(r["earlier"])] if r["earlier"] else None
        dr = (lambda k: f"{100 * (r[k] - prev[k]):+8.4f}" if prev else f"{'-':>8}")
        print(f"{r['name']:18s} {r['n_r']:3d} {r['n_theta']:4d} {r['n_z']:3d} "
              f"{r['iterate']:3d} {r['residual']:9.1e} | {100 * r['e_X']:8.4f} "
              f"{100 * r['best_X']:8.4f} {dr('e_X')} | {100 * r['e_G']:8.4f} "
              f"{100 * r['best_G']:8.4f} {dr('e_G')}")
    for a, b in zip(rows, rows[1:]):
        if b["n_r"] > a["n_r"]:
            q = np.log(b["n_r"] / a["n_r"])
            print(f"  {a['name']} -> {b['name']}: order in n_r  "
                  f"X {np.log(a['e_X'] / b['e_X']) / q:5.2f}   "
                  f"G {np.log(a['e_G'] / b['e_G']) / q:5.2f}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
