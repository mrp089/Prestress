#!/usr/bin/env python3
"""What sets the equilibration floor?

Hypothesis: the AIM integrates its fibre forces once, on the imaged
geometry, with the fibre directions as given.  The equilibrated solve
convects those directions with F and integrates over the deformed volume.
At the AIM's fixed point the two configurations agree, so the only thing
left between them is the *rotation of the fibres* between the stress-free
reference X and the image.  If that is the floor's cause, the floor should
scale with that rotation, and should be largest where the rotation is.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from prestress.kinematics import convect_directions, deformation_gradients


def read_pos(path, n):
    rows = [l.split() for l in Path(path).read_text().splitlines()
            if l and not l.startswith("*")]
    a = np.array(rows, dtype=float)
    a = a[:, 1:4] if a.shape[1] == 4 else a
    assert len(a) == n, (len(a), n)
    return a


def rotation_deg(dirs, F, elements, elem_type):
    """Angle between each fibre direction and its convected image.

    Compared at the Gauss point against the *same* interpolated direction
    the convection starts from.  Averaging the nodal directions over an
    element instead would be wrong: a fibre is an axis, not a vector, so
    neighbouring nodes may carry v and -v for the same fibre and the mean
    of those is meaningless -- which shows up as spurious 90 deg rotations
    under a stretch of a few per cent.
    """
    from prestress.elements import element_for
    N = element_for(elem_type).values()
    M = np.einsum("gn,eni->egi", N, np.asarray(dirs)[elements])
    M /= np.linalg.norm(M, axis=-1, keepdims=True)            # (nel, ngp, 3)
    n = convect_directions(dirs, F, elements, elem_type)
    c = np.clip(np.einsum("egi,egi->eg", n, M), -1.0, 1.0)
    return np.degrees(np.arccos(np.abs(c)))                   # (nel, ngp)


def report(name, X, x_img, x_eq, elements, elem_type, fibers, floor,
           sigmas):
    F = deformation_gradients(X, x_img, elements, elem_type)
    rot = np.concatenate([rotation_deg(f, F, elements, elem_type)
                          for f in fibers], axis=1)
    per_el = rot.max(axis=1)

    u = np.linalg.norm(x_eq - x_img, axis=1)
    u_el = u[elements].mean(axis=1)
    diag = np.linalg.norm(x_img.max(0) - x_img.min(0))

    lam = np.linalg.svd(F.reshape(-1, 3, 3), compute_uv=False)
    stretch = np.abs(lam - 1.0).max(axis=1)

    print(f"\n=== {name} ===")
    print(f"  floor                       {floor:.3e} mm")
    print(f"  model diagonal              {diag:.1f} mm  "
          f"-> floor/diag {floor/diag:.2e}")
    print(f"  fibre rotation X -> image   median {np.median(per_el):6.3f} deg"
          f"   p99 {np.percentile(per_el,99):6.3f}   max {per_el.max():6.3f}")
    print(f"  |F-I| principal             median {np.median(stretch):6.4f}"
          f"      p99 {np.percentile(stretch,99):6.4f}")
    print(f"  equilibrated |u|            median {np.median(u):.3e}"
          f"  p99 {np.percentile(u,99):.3e}  max {u.max():.3e} mm")

    # does the residual live where the fibres rotate?
    hi = per_el >= np.percentile(per_el, 90)
    lo = per_el <= np.percentile(per_el, 50)
    print(f"  mean |u| in the top 10% of rotation   {u_el[hi].mean():.3e} mm")
    print(f"  mean |u| in the bottom 50%            {u_el[lo].mean():.3e} mm"
          f"    ratio {u_el[hi].mean()/max(u_el[lo].mean(),1e-30):5.1f}x")
    r = np.corrcoef(np.log10(per_el + 1e-9), np.log10(u_el + 1e-12))[0, 1]
    print(f"  corr(log rotation, log |u|)           {r:+.3f}")

    # The two force fields that actually differ.  The AIM integrates the
    # fibre stress once, on the image, with the directions as given.  The
    # equilibrated solve convects them with F.  Both are evaluated here on
    # the *same* (imaged) configuration, so the only difference left is the
    # convection -- which is the quantity under test.
    from prestress.kinematics import (nodal_forces_from_stress,
                                      stress_from_gp_directions)
    sig = sigmas if np.ndim(sigmas) else [float(sigmas)] * len(fibers)
    ngp = F.shape[1]
    f_dead = np.zeros_like(x_img, dtype=float)
    f_foll = np.zeros_like(x_img, dtype=float)
    # chunked: the heart is 167k tet10 x 8 Gauss points, and a (nel, ngp, 3, 3)
    # stress array for five families does not fit in memory at once
    for a in range(0, len(elements), 20000):
        el = elements[a:a + 20000]
        Fc = F[a:a + 20000]
        plain, conv = [], []
        for s_, f in zip(sig, fibers):
            M = convect_directions(f, np.broadcast_to(
                np.eye(3), Fc.shape).copy(), el, elem_type)
            plain.append((s_, M))
            conv.append((s_, convect_directions(f, Fc, el, elem_type)))
        f_dead += nodal_forces_from_stress(x_img, el, elem_type,
                                           stress_from_gp_directions(plain))
        f_foll += nodal_forces_from_stress(x_img, el, elem_type,
                                           stress_from_gp_directions(conv))
    n_dead = np.linalg.norm(f_dead, axis=1)
    d = np.linalg.norm(f_foll - f_dead, axis=1)
    print(f"  |f_follower - f_dead| / max|f_dead|  "
          f"median {np.median(d)/n_dead.max():.3e}"
          f"   max {d.max()/n_dead.max():.3e}")
    print(f"  resultant of the difference          "
          f"{np.linalg.norm((f_foll - f_dead).sum(0)):.3e} mN")
    return dict(floor=floor, rot_med=float(np.median(per_el)),
                rot_p99=float(np.percentile(per_el, 99)), diag=float(diag))


def main():
    out = ROOT / "output"

    # ---- aorta ---------------------------------------------------------
    from prestress.febio import wall_model
    from run_aorta import SRC, build_wall
    _, mesh, _, _, _ = build_wall(out / "p97" / "radius.npz", SRC, 0.10)
    model = wall_model(mesh)
    nf = mesh.node_fields
    X = np.load(out / "p97" / "aim_nodal.npz")["X"]
    eq = sorted((out / "aorta_equil/febio/thr_1em03_equil")
                .glob("equil_*_pos.txt"))
    report("aorta (VMR 0012_H_AO_H)", X, mesh.nodes,
           read_pos(eq[-1], model.n_node), model.elements, model.elem_type,
           [nf["fib1"], nf["fib2"]], 2.5216e-2, 14.297)

    # ---- heart ---------------------------------------------------------
    from prestress.heart import cmm_fiber_families, load_heart
    h = load_heart(ROOT / "eva.vtu")
    X = np.load(out / "heart_equil" / "aim_thr_1em03.npz")["X"]
    eq = sorted((out / "heart_equil/febio/thr_1em03_equil")
                .glob("equil_*_pos.txt"))
    x_eq = read_pos(eq[-1], len(h.nodes))
    report("heart (Pfaller19, Gebauer23 mixture)", X, h.nodes, x_eq,
           h.elements, "tet10", cmm_fiber_families(h)[0], 5.3288e-1,
           [4.0228, 5.1634, 5.1634, 5.1634, 5.1634])
    heart_by_region(h, x_eq)


NAMES = {1: "active myocardium", 2: "passive myo 2", 3: "passive myo 3",
         4: "passive myo 4", 5: "great vessels"}


def heart_by_region(h, x_eq):
    """Split the heart's floor by material.

    Material 5 is the great vessels: soft isotropic neo-Hookean, no
    myocardium, and so no prescribed fibre stress at all.  If the floor were
    only the fibre-convection effect it would be small there.
    """
    import pyvista as pv
    g = pv.read(ROOT / "eva.vtu")
    is_tet = np.array([c == 24 for c in g.celltypes])
    mat = np.asarray(g.cell_data["element-material"])[is_tet]
    assert len(mat) == len(h.elements), (len(mat), len(h.elements))

    u = np.linalg.norm(x_eq - h.nodes, axis=1)
    u_el = u[h.elements].mean(axis=1)
    print("\n  --- heart floor by material ---")
    print(f"  {'region':20s} {'elems':>7s} {'median |u|':>12s} {'max':>11s}")
    for m in sorted(set(mat.tolist())):
        k = mat == m
        print(f"  {NAMES.get(m, str(m)):20s} {k.sum():7d} "
              f"{np.median(u_el[k]):12.4e} {u_el[k].max():11.4e}")
    myo = np.isin(mat, [1, 2, 3, 4])
    ratio = np.median(u_el[~myo]) / np.median(u_el[myo])
    print(f"  the no-fibre region (great vessels) moves {ratio:.2f}x the "
          f"fibred one,\n  so on the heart the floor is a global structural "
          f"response, not a\n  local fibre effect as it is on the aorta.")


if __name__ == "__main__":
    main()
