#!/usr/bin/env python3
"""Where does the spurious displacement actually sit?

At the plateau the AIM residual is far below the displacement that survives
equilibrated G&R, so the number says the prestress is converged while the
model still moves.  A scalar cannot say *where* it moves, and the
decomposition (scripts/decompose_residual.py) already rules out a rigid
pose, so the field itself is worth looking at.

Each case is drawn at its tightest stop, warped by its own exaggeration
factor so the motion is visible on a model of that size, with the imaged
geometry behind it as a grey outline.

    python scripts/plot_equilibrated_3d.py [--cases heart aorta cylinder]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

VTK_CELL = {"hex8": 12, "tet10": 24, "wedge6": 13, "penta6": 13}
NPE = {"hex8": 8, "tet10": 10, "wedge6": 6, "penta6": 6}

# how far the warped model should move, as a fraction of its own diagonal
TARGET_SWING = 0.06


def read_pos(path: Path, n: int) -> np.ndarray:
    """Last time step of an FEBio node data record.

    Some of these files carry one block per load step rather than only the
    converged one, so take the final block instead of assuming a single one.
    """
    blocks, cur = [], []
    for line in Path(path).read_text().splitlines():
        if not line:
            continue
        if line.startswith("*"):
            if line.startswith("*Step") and cur:
                blocks.append(cur)
                cur = []
            continue
        cur.append(line.split())
    if cur:
        blocks.append(cur)
    a = np.array(blocks[-1], dtype=float)
    a = a[:, 1:4] if a.shape[1] == 4 else a
    assert len(a) == n, (len(a), n, len(blocks))
    return a


def latest_pos(d: Path) -> Path:
    files = [p for p in sorted(d.glob("*_pos.txt")) if p.stat().st_size > 0]
    if not files:
        raise FileNotFoundError(f"no position file under {d}")
    return files[-1]


def aim_residual_field(out: Path, run: str, iterate: int | None = None):
    """``(nodes, elements, elem_type, x_k, extra)`` for an AIM iterate.

    The AIM's stopping criterion is one number, ``max |U|``.  This is the
    field behind it: where the loaded prestressed wall still fails to land
    on the image, at whichever iteration you ask for.
    """
    from prestress.febio import wall_model
    from run_aorta import SRC, build_wall
    _, mesh, *_ = build_wall(out / "p97" / "radius.npz", SRC, 0.10,
                             run=out / run)
    model = wall_model(mesh)
    d = out / run / "febio" / "aim"
    files = sorted(p for p in d.glob("aim_*_pos.txt") if p.stat().st_size)
    if not files:
        raise FileNotFoundError(f"no AIM iterates under {d}")
    f = files[-1] if iterate is None else files[iterate - 1]
    print(f"  AIM residual field from {f.name} of {len(files)}")
    return (mesh.nodes, model.elements, model.elem_type,
            read_pos(f, model.n_node), {})


# VTK cell type -> the element-type name this script already understands
CELL_VTK = {12: "hex8", 24: "tet10", 13: "wedge6"}

# Each ladder now writes the equilibrated state as a self-contained VTK:
# the imaged geometry as POINTS and the spurious displacement as a point
# vector field.  Reading that is both simpler and safer than rebuilding the
# mesh here and re-reading FEBio's positions -- the aorta's mesh depends on
# a min_quality that has changed once already, and a mesh rebuilt with the
# wrong one lines up node-for-node with the wrong displacement.
EQ_VTK = {"cylinder": "thresholds_mbe",
          "aorta": "aorta_k1_p97_mbe",
          "heart": "heart_deep"}


def read_equilibrated_vtk(path: Path):
    """``(nodes, elements, elem_type, x_eq)`` from one equilibrated_it*.vtk."""
    lines = Path(path).read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("POINTS"))
    n = int(lines[i].split()[1])
    nodes = np.array([l.split() for l in lines[i + 1:i + 1 + n]], float)

    j = next(k for k, l in enumerate(lines) if l.startswith("CELLS"))
    ne = int(lines[j].split()[1])
    cells = [l.split() for l in lines[j + 1:j + 1 + ne]]
    npe = int(cells[0][0])
    assert all(int(c[0]) == npe for c in cells), "mixed element types"
    elements = np.array([c[1:] for c in cells], int)

    t = next(k for k, l in enumerate(lines) if l.startswith("CELL_TYPES"))
    etyp = CELL_VTK[int(lines[t + 1].split()[0])]

    v = next(k for k, l in enumerate(lines)
             if l.startswith("VECTORS spurious_displacement"))
    u = np.array([l.split() for l in lines[v + 1:v + 1 + n]], float)
    return nodes, elements, etyp, nodes + u


def tightest_vtk(root: Path, case: str) -> Path | None:
    """Highest-numbered equilibrated_it*.vtk of this case's ladder."""
    d = root / EQ_VTK.get(case, "")
    files = sorted(d.glob("equilibrated_it*.vtk")) if d.is_dir() else []
    return files[-1] if files else None


def case_data(case: str, out: Path):
    """(nodes, elements, elem_type, x_eq, extra) at the tightest stop."""
    vtk = tightest_vtk(out, case)
    if vtk is not None:
        nodes, elements, etyp, x_eq = read_equilibrated_vtk(vtk)
        extra = {}
        if case == "heart":
            # the clip is the four-chamber plane, which needs the chamber
            # surfaces; the VTK carries geometry, not named surfaces
            from prestress.heart import load_heart
            h = load_heart(ROOT / "eva.vtu")
            assert len(h.nodes) == len(nodes), (len(h.nodes), len(nodes))
            extra["chambers"] = [h.nodes[np.unique(h.surfaces[c])].mean(axis=0)
                                 for c in ("LV", "RV", "LA", "RA")]
        print(f"  {case}: {vtk.relative_to(out)}")
        return nodes, elements, etyp, x_eq, extra
    # --- the older runs, rebuilt mesh plus FEBio positions ----------------
    if case == "heart":
        from prestress.heart import load_heart
        h = load_heart(ROOT / "eva.vtu")
        d = out / "heart_equil_thresholds/febio/thr_1em03_equil"
        if not d.is_dir():
            d = out / "heart_equil/febio/it08_equil"
        cen = [h.nodes[np.unique(h.surfaces[c])].mean(axis=0)
               for c in ("LV", "RV", "LA", "RA")]
        return (h.nodes, h.elements, "tet10",
                read_pos(latest_pos(d), len(h.nodes)), {"chambers": cen})
    if case == "aorta":
        from prestress.febio import wall_model
        from run_aorta import SRC, build_wall
        _, mesh, *_ = build_wall(out / "p97" / "radius.npz", SRC, 0.10)
        model = wall_model(mesh)
        d = out / "aorta_equil_thresholds/febio/thr_1em03_equil"
        if not d.is_dir():
            d = out / "aorta_equil/febio/it18_equil"
        return (mesh.nodes, model.elements, model.elem_type,
                read_pos(latest_pos(d), model.n_node), {})
    if case == "cylinder":
        from prestress.mesh import CylinderGeometry, build_cylinder_mesh
        mesh = build_cylinder_mesh(CylinderGeometry())
        cands = sorted((out / "thresholds/febio").glob("eq_nodal_*"))
        d = cands[-1]
        return (mesh.nodes, mesh.hexes, "hex8",
                read_pos(latest_pos(d), mesh.n_node), {})
    raise SystemExit(case)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", nargs="+",
                    default=["cylinder", "aorta", "heart"])
    ap.add_argument("--root", type=Path, default=ROOT / "output")
    ap.add_argument("--outdir", type=Path, default=ROOT / "output")
    ap.add_argument("--exaggerate", type=float, default=None,
                    help="warp factor; default scales each model so its "
                         "largest motion is 6%% of its own diagonal")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--aim-run", default=None,
                    help="draw the AIM residual field of this run directory "
                         "(e.g. aorta_equil_97mmHg) instead of the "
                         "equilibrated field")
    ap.add_argument("--aim-iterate", type=int, default=None,
                    help="which AIM iterate; the last one by default")
    args = ap.parse_args()

    import pyvista as pv
    pv.OFF_SCREEN = True
    from visualize_prestress import CASE_VIEW, _camera, clip_plane

    for case in args.cases:
        if args.aim_run:
            nodes, elements, etyp, x_eq, extra = aim_residual_field(
                args.root, args.aim_run, args.aim_iterate)
        else:
            nodes, elements, etyp, x_eq, extra = case_data(case, args.root)
        u = x_eq - nodes
        mag = np.linalg.norm(u, axis=1)
        diag = float(np.linalg.norm(nodes.max(0) - nodes.min(0)))
        factor = (args.exaggerate if args.exaggerate
                  else TARGET_SWING * diag / max(mag.max(), 1e-12))

        npe = NPE[etyp]
        cells = np.hstack([np.full((len(elements), 1), npe), elements]).ravel()
        ctypes = np.full(len(elements), VTK_CELL[etyp], dtype=np.uint8)
        grid = pv.UnstructuredGrid(cells, ctypes, nodes.astype(float))
        grid.point_data["u"] = u
        grid.point_data["|u| [mm]"] = mag

        view = CASE_VIEW.get(case, dict(view="iso", azimuth=0.0,
                                        elevation=0.0))
        # this figure draws the aorta whole, unlike the direction panels
        plane = None if args.no_clip or case == "aorta" else (
            clip_plane(case, grid, extra))

        warped = grid.warp_by_vector("u", factor=factor)
        shown, ghost = warped, grid
        if plane is not None:
            shown = warped.clip(normal=plane[1], origin=plane[0])
            ghost = grid.clip(normal=plane[1], origin=plane[0])

        pl = pv.Plotter(off_screen=True, window_size=(1400, 1100))
        pl.set_background("white")
        # the imaged geometry, for the eye to measure the motion against
        pl.add_mesh(ghost, color="lightgray", opacity=0.15, show_edges=False,
                    lighting=False)
        # a single hot spot sets the max and leaves the rest black, so the
        # range stops at the 99th percentile and the peak saturates
        clim = (0.0, float(np.percentile(mag, 99)))
        pl.add_mesh(shown, scalars="|u| [mm]", cmap="magma", clim=clim,
                    show_edges=False, above_color="white",
                    scalar_bar_args=dict(title=f"|u| [mm]  (x{factor:.0f})",
                                         vertical=True, position_x=0.86,
                                         position_y=0.25, height=0.5,
                                         width=0.05, title_font_size=18,
                                         label_font_size=15, color="black",
                                         n_labels=5, fmt="%.2e"))
        if plane is not None:
            # look straight down the cut, otherwise the clip is hidden behind
            # the half of the model nearest the camera
            o, n = plane
            focus = np.asarray(shown.center, float)
            pl.camera.position = tuple(focus + np.asarray(n) * diag * 1.8)
            pl.camera.focal_point = tuple(focus)
            pl.camera.up = (0.0, 0.0, 1.0)
        else:
            _camera(pl, view["view"], view.get("azimuth", 0.0),
                    view.get("elevation", 0.0))
        pl.reset_camera()
        pl.zoom_camera(1.0)
        tag = (f"aim3d_{args.aim_run}" if args.aim_run
               else f"equilibrated3d_{case}")
        out = Path(args.outdir) / f"{tag}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        pl.screenshot(str(out))
        pl.close()
        print(f"{case:9s} max |u| {mag.max():.4e} mm  median "
              f"{np.median(mag):.4e}  diagonal {diag:.1f} mm  "
              f"warp x{factor:.0f}  -> {out}")


if __name__ == "__main__":
    main()
