#!/usr/bin/env python3
"""Is the equilibrated residual a real strain mismatch, or just a pose?

max|u| answers "how far did a node move", which on a model held by springs
rather than clamps mixes two quite different things: the body drifting as a
whole, and the tissue actually sitting at the wrong stretch.  The first is
not a prestressing error at all.

This splits the equilibrated displacement into

    u  =  (best-fit rigid motion)  +  (what is left)

by Kabsch, and alongside it measures the stretch between the imaged and the
equilibrated configurations, which no rigid motion can change.

    python scripts/decompose_residual.py [--case heart|aorta]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from prestress.kinematics import deformation_gradients


def read_pos(path: Path, n: int) -> np.ndarray:
    rows = [l.split() for l in Path(path).read_text().splitlines()
            if l and not l.startswith("*")]
    a = np.array(rows, dtype=float)
    a = a[:, 1:4] if a.shape[1] == 4 else a
    assert len(a) == n, (len(a), n)
    return a


def best_fit_rigid(A: np.ndarray, B: np.ndarray, w: np.ndarray | None = None):
    """Kabsch: the R, t minimising |R A + t - B| over the selected nodes."""
    if w is None:
        w = np.ones(len(A), dtype=bool)
    a, b = A[w], B[w]
    ca, cb = a.mean(0), b.mean(0)
    H = (a - ca).T @ (b - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def stretch_stats(X, x, elements, elem_type, chunk=20000):
    """max |lambda - 1| per element, from X to x.  Rigid-invariant."""
    out = []
    for a in range(0, len(elements), chunk):
        el = elements[a:a + chunk]
        F = deformation_gradients(X, x, el, elem_type)
        lam = np.linalg.svd(F.reshape(-1, 3, 3), compute_uv=False)
        out.append(np.abs(lam - 1.0).max(axis=1)
                   .reshape(len(el), -1).max(axis=1))
    return np.concatenate(out)


def report(name, X_ref, x_img, x_eq, elements, elem_type, mask=None):
    """``X_ref`` is the prestressed reference; the pair (x_img, x_eq) is the
    mismatch being judged."""
    sel = np.ones(len(x_img), dtype=bool) if mask is None else mask
    u = x_eq - x_img
    n = np.linalg.norm(u, axis=1)

    R, t = best_fit_rigid(x_img, x_eq, sel)
    resid = x_eq - (x_img @ R.T + t)
    nr = np.linalg.norm(resid, axis=1)

    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    diag = np.linalg.norm(x_img.max(0) - x_img.min(0))

    print(f"\n=== {name} ===")
    print(f"  nodes judged              {sel.sum()} of {len(sel)}")
    print(f"  max |u|                   {n[sel].max():.4e} mm")
    print(f"  rms |u|                   {np.sqrt((n[sel]**2).mean()):.4e} mm")
    print(f"  best-fit rigid motion     "
          f"translation {np.linalg.norm(t):.4e} mm, rotation {ang:.4f} deg")
    print(f"  max |u| after removing it {nr[sel].max():.4e} mm")
    print(f"  rms |u| after removing it {np.sqrt((nr[sel]**2).mean()):.4e} mm")
    share = 1.0 - (nr[sel] ** 2).sum() / max((n[sel] ** 2).sum(), 1e-300)
    print(f"  -> rigid motion explains  {100 * share:.1f}% of the "
          f"squared displacement")

    lam = stretch_stats(x_img, x_eq, elements, elem_type)
    emask = (np.ones(len(elements), bool) if mask is None
             else sel[elements].all(axis=1))
    print(f"  max |lambda-1| image->equilibrated   "
          f"{lam[emask].max():.4e}   p99 {np.percentile(lam[emask], 99):.4e}"
          f"   median {np.median(lam[emask]):.4e}")
    print(f"  (model diagonal {diag:.1f} mm)")
    return dict(max_u=float(n[sel].max()), max_u_rigid_removed=float(nr[sel].max()),
                rigid_share=float(share), max_stretch=float(lam[emask].max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="heart", choices=("heart", "aorta"))
    ap.add_argument("--equil-dir", default=None)
    args = ap.parse_args()
    out = ROOT / "output"

    if args.case == "heart":
        from prestress.heart import load_heart
        h = load_heart(ROOT / "eva.vtu")
        d = Path(args.equil_dir or
                 out / "heart_equil_thresholds/febio/thr_1em03_equil")
        x_eq = read_pos(sorted(d.glob("equil_*_pos.txt"))[-1], len(h.nodes))
        myo = h.myocardial_nodes()
        report("heart, whole mesh", None, h.nodes, x_eq, h.elements, "tet10")
        report("heart, myocardium only", None, h.nodes, x_eq, h.elements,
               "tet10", mask=myo)
    else:
        from prestress.febio import wall_model
        from run_aorta import SRC, build_wall
        d = Path(args.equil_dir or
                 out / "aorta_equil_thresholds/febio/thr_1em03_equil")
        _, mesh, *_ = build_wall(out / "p97" / "radius.npz", SRC, 0.10,
                                 run=d.parents[1])     # <run>/febio/<equil>
        model = wall_model(mesh)
        x_eq = read_pos(sorted(d.glob("equil_*_pos.txt"))[-1], model.n_node)
        report("aorta", None, mesh.nodes, x_eq, model.elements,
               model.elem_type)


if __name__ == "__main__":
    main()
