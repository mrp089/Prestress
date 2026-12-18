#!/usr/bin/env python3
"""Render the prestressed state: elastin strain, principal directions, histograms.

The manuscript's figures plot the AIM *residual* on the geometry, which is a
convergence diagnostic rather than a result -- once the algorithm has
converged it is, by construction, noise at the solver tolerance.  What the
reader wants is the prestress itself:

  (a) how far elastin is stretched, as Ibar_1^e - 3: the isochoric first
      invariant of C^e = G^eT G^e, the one strain measure elastin's energy
      (Eq. 11) depends on, minus its value for unstretched elastin
      (Fig. 4, the ``_invariant`` panel).  The displacement from the
      stress-free configuration to the imaged one is drawn too
      (``_displacement``); it measures how far the geometry moved, not how
      much elastin is stretched;
  (b) one panel per principal direction, drawn as a sparse field of thick
      lines on a regular spatial grid, so the orientation is readable rather
      than a thicket of overlapping triads;
  (c) histograms of the three principal stretches over the whole mesh.

Elements that carry no prestretch at all are excluded from (b) and (c).  They
are not a result: on the heart the great vessels carry no pressure and are
pinned by stiff springs, so 4.4 % of the mesh sits at F = I exactly and puts a
delta spike at lambda = 1 in every histogram.  Their principal directions are
degenerate and meaningless.  In (a) the whole of the great vessels is grey:
they are held by stiff springs, so their stretch is the springs' doing and
not a prestretch to report, and the archive marks them in the ``support``
array.

    python scripts/visualize_prestress.py --case aorta
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from prestress.elements import element_for
from prestress.kinematics import deformation_gradients, principal_stretches

STRETCH_COLORS = ("#d62728", "#2ca02c", "#1f77b4")      # lam1, lam2, lam3
STRETCH_LABELS = (r"$\lambda_1$", r"$\lambda_2$", r"$\lambda_3$")

# The camera for --no-clip, one per geometry.  By default every case is drawn
# the same way instead: cut in half parallel to the image (clip_plane and
# cut_depth), the near half removed, the far half semi-transparent, and the
# camera looking straight down the normal.  Only where the cut sits differs.
CASE_VIEW = {
    "cylinder": dict(view="iso", azimuth=0.0, elevation=0.0),
    "aorta": dict(view="xz", azimuth=90.0, elevation=0.0),
    "heart": dict(view="xz", azimuth=0.0, elevation=0.0),
}

# How each case shows the elastin invariant (Fig. 4).  It varies most
# through the wall, so the outer surface alone hides it where it matters.
#   cut        draw only the half behind the clip plane, as Fig. 5 does,
#              rather than the whole outer surface
#   elevation  tilt the camera up from the clip plane's normal, in degrees
#   scale      height of the model as a fraction of the panel's model block
# The cylinder is seen from above, uncut: the outside is the adventitia and
# the inside the lumen, so the gradient through the wall reads at a glance
# without cutting it.  It is a 1 mm segment of a mouse aorta, so it is drawn
# smaller than the human aorta and heart beside it instead of filling its
# panel.  The heart is cut on the four-chamber plane, which opens all four
# walls, so the field through them shows and not only on the epicardium.
INVARIANT_VIEW = {
    "cylinder": dict(cut=False, elevation=30.0, scale=0.55),
    "aorta": dict(cut=False, elevation=0.0, scale=1.0),
    "heart": dict(cut=True, elevation=0.0, scale=1.0),
}

# elements with no computed elastin prestretch to report, in Fig. 4
SUPPORT_GREY = "#c8c8c8"
# the invariant as drawn, grey where imposed; a rendering aid, not archived
DRAWN = "_I1bar_e-3 drawn"

VTK_TYPE = {"hex8": 12, "penta6": 13, "tet10": 24}
NODES_PER_ELEMENT = {"hex8": 8, "penta6": 6, "tet10": 10}

# below this an element has no prestretch at all: six orders under the
# physical signal (lambda_1 - 1 ~ 2e-2), so nothing real is ever caught
FLAT_TOL = 1e-6


def load_case(case: str, npz: Path | None, iterate: int | None = None):
    """Return (nodes, elements, elem_type, X_unloaded, title, extra)."""
    if case == "cylinder" and npz is not None and Path(npz).is_dir():
        # Latorre's vessel: a mouse_dta.py --recover --store-all folder
        from mouse_dta import load_run
        X, x, el, et, k = load_run(npz, iterate)
        print(f"  {npz}: iterate {k}")
        return x, el, et, X, "Latorre's vessel", {}
    if case == "cylinder":
        from prestress.mesh import build_cylinder_mesh
        d = np.load(npz or "output/cylinder/aim_paper.npz")
        mesh = build_cylinder_mesh()
        return mesh.nodes, mesh.hexes, "hex8", d["X"], "idealised cylinder", {}
    if case == "aorta":
        from prestress.febio import wall_model
        from run_aorta import SRC, build_wall
        # the lumen surface (radius.npz for the older runs) is stored beside
        # the AIM result, so the wall is always the one of *this* run
        npz = Path(npz or "output/p97/aim_nodal.npz")
        _, mesh, *_ = build_wall(npz.parent / "radius.npz", SRC, 0.10)
        m = wall_model(mesh)
        d = np.load(npz)
        return (mesh.nodes, m.elements, m.elem_type, d["X"],
                "VMR 0012_H_AO_H aorta", {})
    if case == "heart":
        from prestress.heart import CHAMBERS, heart_model, load_heart
        h = load_heart("eva.vtu", surfaces={**CHAMBERS, "vessels": "dsurf20",
                                            "epi": "dsurf8", "base": "dsurf19"})
        m, _ = heart_model(h)
        d = np.load(npz or "output/heart/aim_heart.npz")
        cen = np.array([h.nodes[np.unique(h.surfaces[c])].mean(axis=0)
                        for c in ("LV", "RV", "LA", "RA")])
        extra = {"chambers": cen}
        if h.material is not None:
            # the great vessels, held by stiff springs: their stretch is
            # what the springs impose, not a prestretch the AIM found
            # (HeartMesh.GREAT_VESSELS says why these are materials 3, 4)
            extra["support"] = np.isin(h.material, h.GREAT_VESSELS)
        return (h.nodes, m.elements, m.elem_type, d["X"],
                "Pfaller19 four-chamber heart", extra)
    raise SystemExit(f"unknown case {case!r}")


def sparse_grid_pick(pts: np.ndarray, n_target: int) -> np.ndarray:
    """One representative point per occupied cell of a regular grid.

    Picking at random clusters the glyphs wherever the mesh happens to be
    fine, which is a picture of the mesh rather than of the field.  A grid
    gives even spatial coverage, so the direction field stays readable at a
    few hundred glyphs instead of needing tens of thousands.
    """
    lo = pts.min(axis=0)
    ext = float((pts.max(axis=0) - lo).max())
    if ext <= 0:
        return np.arange(min(len(pts), n_target))

    best = None
    n_lo, n_hi = 2, 512
    while n_lo <= n_hi:                       # bisect the cells-per-axis
        n = (n_lo + n_hi) // 2
        h = ext / n
        idx = np.floor((pts - lo) / h).astype(np.int64)
        keys, inv = np.unique(idx, axis=0, return_inverse=True)
        if best is None or abs(len(keys) - n_target) < abs(best[0] - n_target):
            best = (len(keys), keys, inv, h)
        if len(keys) < n_target:
            n_lo = n + 1
        else:
            n_hi = n - 1

    _, keys, inv, h = best
    inv = inv.ravel()
    centre = lo + (keys + 0.5) * h
    d = np.linalg.norm(pts - centre[inv], axis=1)
    order = np.lexsort((d, inv))              # nearest the cell centre first
    first = np.ones(len(order), bool)
    first[1:] = inv[order[1:]] != inv[order[:-1]]
    return order[first]


def clip_plane(case: str, grid, extra: dict):
    """(origin, normal) of the cut that halves this geometry.

    The normal points at the reader: the positive side is cut away and the
    negative side is kept.

    The aorta is seen down x: the arch lies in the y-z plane to within
    1.5 deg (least-squares plane of the wall).  The plane passes through the
    centroid of the wall, but ``cut_depth`` bends the cut away from it.

    The heart is cut on the **four-chamber plane**: the least-squares plane
    through the four chamber centroids, which is what opens LV, RV, LA and RA
    at once.  A coordinate midplane cuts two of them and misses the others.
    """
    if case == "heart" and "chambers" in extra:
        P = np.asarray(extra["chambers"], float)
        origin = P.mean(axis=0)
        # smallest singular direction of the centred centroids is the normal
        normal = np.linalg.svd(P - origin)[2][2]
        return origin, normal / np.linalg.norm(normal)
    if case == "cylinder":
        b = np.asarray(grid.bounds).reshape(3, 2)
        return np.array([0.0, 0.5 * (b[1, 0] + b[1, 1]), 0.0]), \
            np.array([0.0, 1.0, 0.0])
    if case == "aorta":
        return grid.cell_centers().points.mean(axis=0).astype(float), \
            np.array([1.0, 0.0, 0.0])
    return None


# smoothing of the aorta's mid-surface, in mm: well under the median vessel
# radius of 7.2 mm, so neighbouring branches keep their own depth
MID_SMOOTH = 3.0


def cut_depth(case: str, grid, plane):
    """Function giving how far points sit in front of the cut, toward the eye.

    Positive is cut away, negative is kept.  For the cylinder and the heart
    this is the distance to the plane.

    The aorta is not planar.  Its supra-aortic branches leave the plane of the
    arch by up to 17 mm either way, so a flat cut removes one of them whole,
    which reads as a piece missing from the model, and leaves the other two
    closed.  No tilted plane does better without closing the arch.  The cut
    therefore keeps facing the image but follows the vessel in depth: at each
    point of the image it sits at the mean depth of the wall around it, which
    for a tube is the depth of its centreline.
    """
    origin, normal = plane
    if case != "aorta":
        return lambda p: (p - origin) @ normal

    from scipy.ndimage import gaussian_filter, map_coordinates

    e1 = np.cross([0.0, 0.0, 1.0], normal)
    e1 /= np.linalg.norm(e1)
    axes = np.column_stack([e1, np.cross(normal, e1)])      # image x, y
    c = grid.cell_centers().points - origin
    w = np.abs(grid.compute_cell_sizes()["Volume"])
    px, reach = 0.5, 8.0 * MID_SMOOTH
    uv = c @ axes
    lo = uv.min(axis=0) - reach
    shape = np.ceil((uv.max(axis=0) + reach - lo) / px).astype(int) + 1
    ij = tuple(np.round((uv - lo) / px).astype(int).T)
    num, den = np.zeros(shape), np.zeros(shape)
    np.add.at(num, ij, w * (c @ normal))
    np.add.at(den, ij, w)
    num, den = (gaussian_filter(a, MID_SMOOTH / px, truncate=8.0)
                for a in (num, den))

    def depth(p):
        q = p - origin
        at = ((q @ axes - lo) / px).T
        mid = (map_coordinates(num, at, order=1)
               / map_coordinates(den, at, order=1))
        return q @ normal - mid

    return depth


def behind_cut(centres, directions, lengths, depth) -> np.ndarray:
    """Which glyphs lie *entirely* on the kept side of the cut.

    Testing the element centre alone is not enough.  The lines are longer
    than the wall is thick, so one centred just behind the cut and pointing
    across it sticks out into the half that was removed, and reads as a
    direction belonging to tissue that is not drawn.  Such a line is left
    out rather than trimmed, because its length carries the stretch.
    """
    half = 0.5 * lengths[:, None] * directions
    return np.max([depth(centres), depth(centres - half),
                   depth(centres + half)], axis=0) <= 0.0


def four_chamber_frame(plane, extra):
    """Orient the heart's cut the way a cardiac MRI four-chamber view is read.

    ``clip_plane`` fixes *which* plane to cut; this fixes how it is shown,
    and both come from the chamber centroids (LV, RV, LA, RA, in that
    order), so neither depends on the mesh's own axes.

      view-up   from the ventricles toward the atria, projected into the
                plane: the long axis stands upright and the apex points
                down the page.
      which     face the reader sees.  The camera sits on the positive side
                of the normal and the clip keeps the negative side, so the
                cut face is what you look at; flipping the normal therefore
                swaps left and right *and* keeps the section facing you.
                VTK's camera is right handed with z from the focus toward
                the eye, so screen-right is ``up x normal``, and the sign is
                chosen to put the LV on it.

    Returns ``(plane, up)``; ``up`` is None when this is not the heart, and
    the caller then keeps its generic camera.
    """
    if plane is None or "chambers" not in extra:
        return plane, None
    origin, normal = np.asarray(plane[0], float), np.asarray(plane[1], float)
    P = np.asarray(extra["chambers"], float)
    lv, ven, atr = P[0], P[:2].mean(0), P[2:].mean(0)
    axis = atr - ven
    axis = axis - np.dot(axis, normal) * normal
    if np.linalg.norm(axis) < 1e-9:
        return (origin, normal), None
    up = axis / np.linalg.norm(axis)
    if np.dot(lv - origin, np.cross(up, normal)) < 0:
        normal = -normal
    return (origin, normal), up


def _crop_png(path, margin: int = 6) -> None:
    """Trim the white border pyvista leaves, in place.

    pyvista fits the model into a fixed window, so most of a direction
    figure is background.  Cropping to the ink is what "minimal whitespace"
    means here: it also raises the effective resolution of the part anyone
    looks at, since the model then fills the file.
    """
    import matplotlib.pyplot as _plt
    im = _plt.imread(path)
    ink = (im[..., :3] < 0.985).any(axis=2)
    if not ink.any():
        return
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    r0, r1 = max(rows[0] - margin, 0), min(rows[-1] + margin + 1, im.shape[0])
    c0, c1 = max(cols[0] - margin, 0), min(cols[-1] + margin + 1, im.shape[1])
    _plt.imsave(path, im[r0:r1, c0:c1])


def _rotate(pl, name: str, angle: float) -> None:
    """Swing the camera about the focal point by `angle` degrees.

    pyvista exposes azimuth/elevation as properties on some versions and as
    methods on others; both rotate the camera about the focal point.
    """
    if not angle:
        return
    attr = getattr(pl.camera, name)
    if callable(attr):
        attr(angle)
    else:
        setattr(pl.camera, name, attr + angle)
    pl.camera.OrthogonalizeViewUp()


def _camera(pl, view: str, azimuth: float = 0.0, elevation: float = 0.0):
    {"iso": pl.view_isometric, "xy": pl.view_xy,
     "xz": pl.view_xz, "yz": pl.view_yz}[view]()
    for name, angle in (("azimuth", azimuth), ("elevation", elevation)):
        _rotate(pl, name, angle)
    pl.camera.zoom(1.3)


def to_cells(values_gp: np.ndarray) -> np.ndarray:
    """Average a Gauss-point field over each element."""
    return values_gp.mean(axis=1)


def grid_elements(grid) -> tuple[np.ndarray, str]:
    """Connectivity and element type of an archived grid of one cell type."""
    types = np.unique(np.asarray(grid.celltypes))
    by_vtk = {v: k for k, v in VTK_TYPE.items()}
    if len(types) != 1 or int(types[0]) not in by_vtk:
        raise SystemExit(f"expected one of {sorted(VTK_TYPE)} cells, "
                         f"got VTK types {types.tolist()}")
    etype = by_vtk[int(types[0])]
    npe = NODES_PER_ELEMENT[etype]
    return np.asarray(grid.cells).reshape(-1, npe + 1)[:, 1:], etype


def elastin_invariant(F: np.ndarray) -> np.ndarray:
    """``Ibar_1^e - 3`` at every integration point, from ``G^e = dx/dX^e``.

    Ibar_1^e = (J^e)^(-2/3) tr(C^e) is the only strain measure in elastin's
    energy, phi^e c^e (Ibar_1^e - 3) + K/2 (ln J^e)^2 (Eq. 11), so it is
    zero where elastin is free of stress and phi^e c^e times it is the
    energy the prestretch stores in elastin.  It is invariant, so unlike a
    principal stretch it needs no direction and no ordering.
    """
    J = np.linalg.det(F)
    return J ** (-2.0 / 3.0) * np.einsum("...ij,...ij->...", F, F) - 3.0


def scale_exponent(top: float) -> int:
    """Power of ten that brings a colour bar ending at `top` to 1..10.

    A scale from 0 to 0.002 in steps of 0.0005 is four zeros a label; the
    same scale read as 0 to 2 times 10^-3 is one digit.  Bars that already
    end above 0.1 are left alone.
    """
    if not np.isfinite(top) or top <= 0 or top >= 0.1:
        return 0
    return int(np.floor(np.log10(top)))



def nice_ticks(vmax: float, n: int = 4):
    """A round top and an even ladder of ticks for a 0..vmax colour bar.

    The 99th percentile of a displacement field is a number like
    0.0974 mm, and a bar labelled 0.0974 says nothing a reader can hold on
    to.  Round the top up to the next 1/2/2.5/5 step so the labels come out
    as 0, 0.025, 0.05, 0.075, 0.1 -- the top of the scale moves by at most
    one step, which is a change in the clip level, not in the data.
    """
    import math
    if not np.isfinite(vmax) or vmax <= 0:
        return 1.0, np.array([0.0, 1.0])
    mag = 10.0 ** math.floor(math.log10(vmax / max(n, 1)))
    best = None
    for decade in (mag, mag * 10.0):
        for m in (1.0, 2.0, 2.5, 5.0):
            step = m * decade
            k = int(math.ceil(vmax / step - 1e-12))
            if not 3 <= k <= n + 2:
                continue
            top = k * step
            # smallest top wins, so the scale is clipped as little as the
            # ladder allows; between equal tops, the fewer labels
            if best is None or (top, k) < best[:2]:
                best = (top, k, step)
    if best is None:                       # nothing on the ladder fitted
        step = mag
        k = int(math.ceil(vmax / step))
        best = (k * step, k, step)
    top, _, step = best
    return top, np.arange(0.0, top + 0.5 * step, step)


def compose_bar(png: Path, out_pdf: Path, cmap: str, vmax: float,
                ticks, label: str, height_in: float = 2.5,
                min_width: float = 2.0, extend: str = "max",
                model_scale: float = 1.0) -> None:
    """Put the rendered model over a horizontal colour bar, in LaTeX type.

    VTK draws its scalar bar into the raster, in its own font, at whatever
    pixel size the off-screen window happened to be.  On a page beside a
    LaTeX caption that reads as a screenshot.  Here the model stays a
    raster -- it is a rendering, and nothing is gained by vectorising a
    shaded surface -- and everything with a letter or a digit in it is
    redrawn by matplotlib under the manuscript's own preamble, so the bar's
    numerals are the caption's numerals.  The figure is written at its
    printed size, so 9 pt here is 9 pt on the page.

    `model_scale` shrinks the model within the block above the bar and
    centres it there, so a small object need not fill its panel as if it
    were as large as its neighbours.
    """
    from prestress.plotstyle import use

    use(quiet=True)
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors

    im = plt.imread(png)
    h, w = im.shape[:2]
    bar_block = 0.21                      # of the printed height, for the bar
    img_h = (1.0 - bar_block) * model_scale          # of the printed height
    img_w = height_in * img_h * (w / h)
    # A tall narrow model (the aorta) would otherwise leave a colour bar an
    # inch wide with five numbers on it.  The bar sets a floor on the panel
    # width and the model is centred over it.
    fig_w = max(img_w, min_width)
    fig = plt.figure(figsize=(fig_w, height_in))
    ax = fig.add_axes(((1.0 - img_w / fig_w) / 2.0,
                       bar_block + 0.5 * (1.0 - bar_block - img_h),
                       img_w / fig_w, img_h))
    ax.imshow(im, interpolation="antialiased")
    ax.set_axis_off()

    cax = fig.add_axes((0.10, 0.135, 0.80, 0.050))
    cb = fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(0.0, vmax),
                                        cmap=cmap),
                      cax=cax, orientation="horizontal", ticks=ticks,
                      extend=extend)
    cb.set_label(label, labelpad=1.0)
    cb.outline.set_linewidth(0.6)
    cax.tick_params(length=2.0, width=0.6, pad=1.5)
    # written at exactly `height_in`, with no tight bounding box: the whole
    # point is that \includegraphics[height=2.5in] scales it by one, so the
    # 9 pt set here is 9 pt on the page.  bbox_inches=None alone is not
    # enough, because it falls back on plotstyle's savefig.bbox = "tight",
    # which cropped these panels to 2.41 in and would crop away the margin
    # that keeps a model drawn at model_scale < 1 small.
    out_pdf = Path(out_pdf).with_suffix(".pdf")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(out_pdf, bbox_inches=None, pad_inches=0.0)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", choices=["cylinder", "aorta", "heart"],
                    help="required unless --from-vtu is given")
    ap.add_argument("--from-vtu", type=Path, default=None,
                    help="replay the figures from an archived .vtu: it carries "
                         "the mesh, the displacement, the principal stretches "
                         "and their directions, so neither the source geometry "
                         "nor FEBio is needed")
    ap.add_argument("--npz", type=Path, default=None,
                    help="the AIM result; for the cylinder also the folder "
                         "of a mouse_dta.py --recover --store-all run")
    ap.add_argument("--iterate", type=int, default=None,
                    help="with a run folder: the iterate, counted from 1 "
                         "(default: where the floor criterion stops)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--glyphs", type=int, default=260,
                    help="target number of direction lines per panel")
    # 1.4: the glyphs read as direction, not as a scatter of dots, and
    # at a few hundred of them there is room for the extra length
    ap.add_argument("--glyph-scale", type=float, default=1.4)
    ap.add_argument("--glyph-color", default="black",
                    help="one colour for every glyph: lambda_i is in "
                         "the length, so colour would say it twice")
    ap.add_argument("--render-scale", type=float, default=2.0,
                    help="multiplies the off-screen window, so the "
                         "direction figures come out at print "
                         "resolution rather than screen resolution")
    ap.add_argument("--bar-scale", type=float, default=1.0,
                    help="enlarge the displacement panel's scalar-bar "
                         "text by this factor, on top of --render-scale. "
                         "A panel printed two inches wide needs labels "
                         "several times the screen default to stay "
                         "legible.")
    ap.add_argument("--bar-below", dest="bar_below", action="store_true",
                    default=True,
                    help="draw the colour bar under the model in matplotlib, "
                         "in the manuscript's own font, and write the panel "
                         "as a PDF (default)")
    ap.add_argument("--bar-right", dest="bar_below", action="store_false",
                    help="keep VTK's vertical bar inside the render instead")
    ap.add_argument("--bar-ticks", type=int, default=4,
                    help="number of steps on the colour bar; the top is "
                         "rounded up to a round number of them")
    ap.add_argument("--panel-min-width", type=float, default=2.0,
                    help="floor on the composed panel's printed width, in "
                         "inches, so a tall model still gets a readable bar")
    ap.add_argument("--model-scale", type=float, default=None,
                    help="height of the model in the invariant panel, as a "
                         "fraction of the block above its bar (default: "
                         "per case, INVARIANT_VIEW)")
    ap.add_argument("--panel-height", type=float, default=2.5,
                    help="printed height of the composed panel, in inches, "
                         "so its type comes out at the manuscript's size")
    ap.add_argument("--margin", type=int, default=6,
                    help="white pixels kept around the cropped model")
    ap.add_argument("--line-width", type=float, default=7.0)
    ap.add_argument("--amplify", type=float, default=None,
                    help="length amplification about lambda = 1; the default "
                         "fits the 1-99 %% spread and is printed on the figure")
    ap.add_argument("--no-clip", dest="clip", action="store_false",
                    help="draw the whole geometry with the CASE_VIEW camera; "
                         "by default every case is cut in half parallel to "
                         "the image, and --view/--azimuth/--elevation are unused")
    ap.add_argument("--view", default=None,
                    choices=["iso", "xy", "xz", "yz"])
    ap.add_argument("--azimuth", type=float, default=None)
    ap.add_argument("--elevation", type=float, default=None)
    ap.add_argument("--opacity", type=float, default=0.28)
    ap.add_argument("--with-j", action="store_true",
                    help="add the J histogram (off: J is a material check, "
                         "not a prestress result)")
    args = ap.parse_args()

    if not args.case and not args.from_vtu:
        raise SystemExit("give --case, or --from-vtu to replay an archive")

    import pyvista as _pv
    if args.from_vtu and not args.case:
        # the case name travels with the archive so the camera comes out right
        args.case = str(_pv.read(args.from_vtu).field_data["case"][0])

    preset = CASE_VIEW[args.case]
    view = args.view or preset["view"]
    azim = preset["azimuth"] if args.azimuth is None else args.azimuth
    elev = preset["elevation"] if args.elevation is None else args.elevation
    clip = args.clip

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyvista as pv
    pv.OFF_SCREEN = True

    out = Path(args.out or f"output/{args.case}/fig_prestress_{args.case}")
    out.parent.mkdir(parents=True, exist_ok=True)

    extra: dict = {}
    if args.from_vtu:
        grid = pv.read(args.from_vtu)
        lam = np.column_stack([grid.cell_data[f"lambda{i + 1}"]
                               for i in range(3)])
        dirs = np.stack([np.asarray(grid.cell_data[f"dir{i + 1}"])
                         for i in range(3)], axis=2)
        u = np.asarray(grid.point_data["displacement"])
        umag = np.asarray(grid.point_data["|u| [mm]"])
        J = np.asarray(grid.cell_data["J"])
        live = np.asarray(grid.cell_data["prestressed"]).astype(bool)
        flat = ~live
        # the mesh and the displacement are the whole kinematics, so G^e at
        # the integration points comes back exactly, not from the averaged
        # stretches (an element's mean lambda is not its mean invariant)
        elements, etype = grid_elements(grid)
        x = np.asarray(grid.points, float)
        F = deformation_gradients(x - u, x, elements, etype)
        support = (np.asarray(grid.cell_data["support"]).astype(bool)
                   if "support" in grid.cell_data
                   else np.zeros(grid.n_cells, bool))
        if args.case == "heart" and not support.any():
            print("  WARNING: this archive does not mark the great vessels "
                  "(no 'support' array), so the invariant panel colours "
                  "them as if they held elastin prestress")
        title = str(grid.field_data["title"][0])
        if "chambers" in grid.field_data:
            # the four-chamber camera is fixed from these, so they have to
            # travel with the archive or a replay loses the orientation
            extra["chambers"] = np.asarray(
                grid.field_data["chambers"], float).reshape(4, 3)
        if "clip_normal" in grid.field_data:
            plane = (np.asarray(grid.field_data["clip_origin"], float),
                     np.asarray(grid.field_data["clip_normal"], float))
        else:
            # an aorta archived before it had a cut: the mesh is enough
            plane = clip_plane(args.case, grid, extra)
        plane, view_up = four_chamber_frame(plane, extra)
        print(f"  replaying {args.from_vtu} ({grid.n_cells} cells)")
        if flat.any():
            print(f"  {flat.sum()} excluded elements carried in the archive")
    else:
        x, elements, etype, X, title, extra = load_case(args.case, args.npz,
                                                        args.iterate)
        support = np.asarray(extra.pop("support", np.zeros(len(elements),
                                                           bool)), bool)

        # --- kinematics ---------------------------------------------------------
        diag_hint = float(np.linalg.norm(x.max(axis=0) - x.min(axis=0)))
        F = deformation_gradients(X, x, elements, etype)          # X -> in vivo
        lam_gp, dirs_gp = principal_stretches(F)
        lam = to_cells(lam_gp)                                    # (n_elem, 3)
        J = to_cells(np.linalg.det(F))
        u = x - X
        umag = np.linalg.norm(u, axis=1)

        # principal_stretches returns directions in the REFERENCE configuration
        # (eigenvectors of C).  The glyphs are drawn on the in-vivo mesh, so push
        # them forward: n_i = F v_i / |F v_i|.
        F0, V0 = F[:, 0], dirs_gp[:, 0]
        dirs = np.einsum("eij,ejk->eik", F0, V0)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

        # Two populations are excluded from the glyphs and the histograms, both
        # for the same reason: their stretch is imposed, not computed.
        #   1. elements at F = I, which carry no prestretch at all;
        #   2. elements with a node that never moved, i.e. sitting on the rigidly
        #      held boundary -- one clamped face fixes two of the three principal
        #      stretches at exactly 1 and piles those elements against the
        #      lambda_1 >= 1 >= lambda_3 bound as a spike.
        at_identity = (np.abs(lam - 1.0) < FLAT_TOL).all(axis=1)
        held = (np.linalg.norm(u, axis=1) < FLAT_TOL * diag_hint)[elements].any(axis=1)
        flat = at_identity | held
        live = ~flat
        if flat.any():
            print(f"  excluding {flat.sum()} of {len(lam)} elements "
                  f"({100 * flat.mean():.2f} %) from glyphs and histograms: "
                  f"{at_identity.sum()} at F = I, "
                  f"{(held & ~at_identity).sum()} on the held boundary")

        # --- grid ---------------------------------------------------------------
        vtk_type = VTK_TYPE[etype]
        npe = elements.shape[1]
        cells = np.c_[np.full(len(elements), npe), elements].ravel()
        grid = pv.UnstructuredGrid(cells, np.full(len(elements), vtk_type, np.uint8), x)
        grid.point_data["displacement"] = u
        grid.point_data["|u| [mm]"] = umag
        for i in range(3):
            grid.cell_data[f"lambda{i + 1}"] = lam[:, i]
            grid.cell_data[f"dir{i + 1}"] = dirs[:, :, i]
        grid.cell_data["J"] = J
        grid.cell_data["prestressed"] = live.astype(np.uint8)
        # make the archive self-describing, so --from-vtu needs nothing else
        grid.field_data["case"] = np.array([args.case])
        grid.field_data["title"] = np.array([title])
        plane = clip_plane(args.case, grid, extra)
        # before the normal is archived, so a replay inherits the same view
        plane, view_up = four_chamber_frame(plane, extra)
        if "chambers" in extra:
            grid.field_data["chambers"] = np.asarray(
                extra["chambers"], float).ravel()

    if clip and plane is None:
        raise SystemExit(f"no cut plane for {args.case}; pass --no-clip to "
                         f"draw it whole")
    if plane is not None:
        grid.field_data["clip_origin"] = np.asarray(plane[0], float)
        grid.field_data["clip_normal"] = np.asarray(plane[1], float)

    # --- the elastin invariant ----------------------------------------------
    # Elements that are a support rather than tissue (the heart's great
    # vessels, held by stiff springs) have no elastin prestretch of the
    # AIM's to report: they are archived as such.  The panel greys them
    # and, as Fig. 5 leaves them out, the elements on a clamped boundary,
    # whose stretch is imposed rather than computed: the heart's clamped
    # base would otherwise set its colour scale.
    grid.cell_data["support"] = support.astype(np.uint8)
    tissue = ~support
    i1_gp = elastin_invariant(F)
    i1 = to_cells(i1_gp)
    grid.cell_data["I1bar_e-3"] = np.where(tissue, i1, np.nan)
    drawn = tissue & live
    grid.cell_data[DRAWN] = np.where(drawn, i1, np.nan)    # not archived
    del F

    surf = grid.extract_surface()
    centres = grid.cell_centers().points

    b = np.asarray(grid.bounds).reshape(3, 2)
    diag = float(np.linalg.norm(b[:, 1] - b[:, 0]))
    base_len = 0.030 * diag * args.glyph_scale

    if clip:
        depth = cut_depth(args.case, grid, plane)
        cut = grid.copy(deep=False)           # keep "depth" out of the archive
        cut.point_data["depth"] = depth(np.asarray(grid.points, float))
        shown = cut.clip_scalar(scalars="depth", value=0.0,
                                invert=True).extract_surface()
        kept = depth(centres) <= 0.0
        vol = np.abs(grid.compute_cell_sizes()["Volume"])
        print(f"  cut parallel to the image: {100 * vol[kept].sum() / vol.sum():.0f}"
              f" % of the wall volume kept")
    else:
        shown = surf

    def set_cam(pl, elevation: float = 0.0) -> None:
        """Camera for every panel of this case.

        With a cut, look straight down its normal: a four-chamber section is
        only worth cutting if the section itself faces the reader.
        `elevation` then tilts the camera up from that normal.
        """
        if clip:
            origin, normal = plane
            b = np.asarray(grid.bounds).reshape(3, 2)
            diag = float(np.linalg.norm(b[:, 1] - b[:, 0]))
            focus = 0.5 * (b[:, 0] + b[:, 1])
            # the heart's view-up comes from four_chamber_frame, which
            # also fixed the normal's sign; everything else falls back to
            # world up, swung into the plane
            up = view_up
            if up is None:
                up = np.array([0.0, 0.0, 1.0])
                if abs(np.dot(up, normal)) > 0.9:   # normal nearly vertical
                    up = np.array([0.0, 1.0, 0.0])
                up = up - np.dot(up, normal) * normal
                up = up / np.linalg.norm(up)
            pl.camera_position = [tuple(focus + normal * diag * 1.6),
                                  tuple(focus), tuple(up / np.linalg.norm(up))]
            _rotate(pl, "elevation", elevation)
            pl.reset_camera()        # fit the whole cut model in the frame
            pl.camera.zoom(1.0)
        else:
            _camera(pl, view, azim, elev + elevation)

    win = (int(900 * args.render_scale), int(1100 * args.render_scale))

    # --- panel 1: displacement ---------------------------------------------
    p99 = float(np.percentile(umag, 99))
    top, ticks = nice_ticks(p99, args.bar_ticks)
    clim = (0.0, top if args.bar_below else p99)
    pl = pv.Plotter(off_screen=True, window_size=win)
    # The scalar bar's font is set in pixels, so it shrinks against the render
    # as `--render-scale` grows and again when the figure is placed at a few
    # inches on a page.  Tie it to both: `--bar-scale` is how many times
    # larger than the screen default the printed labels have to be.  With
    # `--bar-below` the bar is not VTK's at all, so none of this applies.
    bar_f = args.render_scale * args.bar_scale
    bar_kw = {} if args.bar_below else dict(
        scalar_bar_args=dict(title="|u|  [mm]", vertical=True,
                             position_x=0.84, position_y=0.25,
                             height=0.5, width=0.06,
                             title_font_size=int(18 * bar_f),
                             label_font_size=int(15 * bar_f)))
    pl.add_mesh(surf, scalars="|u| [mm]", cmap="viridis", clim=clim,
                above_color="#fde725", smooth_shading=True,
                show_scalar_bar=not args.bar_below, **bar_kw)
    pl.add_mesh(surf.copy(), color="k", style="wireframe", opacity=0.06)
    pl.background_color = "white"
    set_cam(pl)
    png_u = out.with_name(out.name + "_displacement.png")
    pl.screenshot(str(png_u))
    pl.close()
    pdf_u = None
    if args.bar_below:
        # with VTK's bar gone the render is model and nothing else, so it
        # crops like the direction panels do
        _crop_png(png_u, margin=args.margin)
        pdf_u = png_u.with_suffix(".pdf")
        compose_bar(png_u, pdf_u, "viridis", top, ticks,
                    r"$\left\|\tens{u}\right\|$" + "  " + r"$[\mathrm{mm}]$",
                    height_in=args.panel_height,
                    min_width=args.panel_min_width,
                    extend="max" if umag.max() > top * (1 + 1e-9) else "neither")
        print(f"  colour bar: 0 to {top:g} mm in {len(ticks) - 1} steps "
              f"(99th percentile {p99:.4g}, max {umag.max():.4g})")

    # --- panel 1b: the elastin invariant (Fig. 4) ---------------------------
    # Its own scale per case, like the displacement: the mouse aorta's
    # elastin is stretched by a factor of two, the heart's by a few percent,
    # and Ibar_1 - 3 grows with the square of the strain, so one scale
    # would leave two of the three panels a single colour.
    iv = INVARIANT_VIEW[args.case]
    i1_drawn = i1[drawn]
    p99_i = float(np.percentile(i1_drawn, 99))
    top_i, ticks_i = nice_ticks(p99_i, args.bar_ticks)
    e10 = scale_exponent(top_i)
    pl = pv.Plotter(off_screen=True, window_size=win)
    lab_i = r"\overline{I}_{1}^{\,e} - 3"
    bar_kw_i = {} if args.bar_below else dict(
        scalar_bar_args=dict(title="I1bar_e - 3", vertical=True,
                             position_x=0.84, position_y=0.25,
                             height=0.5, width=0.06,
                             title_font_size=int(18 * bar_f),
                             label_font_size=int(15 * bar_f)))
    # A colour map is read off the colour, so the lighting is kept soft:
    # full diffuse shading turns the lumen of the cylinder, lit from
    # behind, two shades darker than the same value on the outside.
    pl.add_mesh(shown if (clip and iv["cut"]) else surf,
                scalars=DRAWN, preference="cell", cmap="viridis",
                clim=(0.0, top_i if args.bar_below else p99_i),
                above_color="#fde725", nan_color=SUPPORT_GREY,
                ambient=0.6, diffuse=0.4, specular=0.0,
                show_scalar_bar=not args.bar_below, **bar_kw_i)
    pl.background_color = "white"
    set_cam(pl, iv["elevation"])
    png_i = out.with_name(out.name + "_invariant.png")
    pl.screenshot(str(png_i))
    pl.close()
    pdf_i = None
    if args.bar_below:
        _crop_png(png_i, margin=args.margin)
        pdf_i = png_i.with_suffix(".pdf")
        f10 = 10.0 ** e10
        compose_bar(png_i, pdf_i, "viridis", top_i / f10,
                    np.round(ticks_i / f10, 10),
                    rf"$10^{{{-e10}}}\,({lab_i})$" if e10 else f"${lab_i}$",
                    height_in=args.panel_height,
                    min_width=args.panel_min_width,
                    extend="max" if i1_drawn.max() > top_i * (1 + 1e-9)
                    else "neither",
                    model_scale=(iv["scale"] if args.model_scale is None
                                 else args.model_scale))
        print(f"  invariant colour bar: 0 to {top_i:g} in "
              f"{len(ticks_i) - 1} steps (99th percentile {p99_i:.4g}, "
              f"max {i1_drawn.max():.4g})"
              + (f", labelled in units of 1e{e10}" if e10 else ""))

    # --- panels 2-4: one per principal direction ----------------------------
    # length is amplified about lambda = 1, because the stretches live within
    # a few percent of unity and an honest length is a constant length.  The
    # factor is printed on every panel.
    spread = max(float(np.abs(np.percentile(lam[live] - 1.0, [1, 99])).max()),
                 1e-9)
    amp = args.amplify if args.amplify is not None else 0.55 / spread

    line = pv.Line((-0.5, 0.0, 0.0), (0.5, 0.0, 0.0))
    dir_pngs, n_lines = [], []
    for i in range(3):
        v = lam[:, i]
        # One figure per direction, and nothing in it but the model and the
        # glyphs.  The colour bar and the corner text are gone because the
        # glyphs are one colour now: lambda_i is carried by glyph LENGTH,
        # amplified about 1, and the caption is where the index and the
        # amplification belong.  Colouring by lambda as well was saying the
        # same thing twice, and saying it badly -- the field sits within a
        # few percent of unity, so the map ran out of contrast.
        pl = pv.Plotter(off_screen=True, window_size=win)
        pl.add_mesh(shown, color="#d9d9d9", opacity=args.opacity,
                    smooth_shading=True, show_scalar_bar=False)

        # which elements may seed a glyph: prestressed, and with the whole
        # line in the half that is drawn
        length = base_len * np.clip(1.0 + amp * (v - 1.0), 0.15, 4.0)
        seedable = live.copy()
        if clip:
            seedable &= behind_cut(centres, dirs[:, :, i], length, depth)
        seed_idx = np.flatnonzero(seedable)
        pick = seed_idx[sparse_grid_pick(centres[seed_idx], args.glyphs)]
        n_lines.append(len(pick))

        pts = pv.PolyData(centres[pick])
        pts["dir"] = dirs[pick, :, i]
        pts["len"] = length[pick]
        g = pts.glyph(orient="dir", scale="len", factor=1.0, geom=line)
        # line_width is in PIXELS, so it has to follow the render scale or
        # the tubes thin out as the resolution goes up
        pl.add_mesh(g, color=args.glyph_color,
                    line_width=args.line_width * args.render_scale,
                    render_lines_as_tubes=True, show_scalar_bar=False)
        pl.background_color = "white"
        set_cam(pl)
        p = out.with_name(out.name + f"_lambda{i + 1}.png")
        pl.screenshot(str(p))
        pl.close()
        _crop_png(p, margin=args.margin)
        dir_pngs.append(p)
    print(f"  directions: {len(dir_pngs)} figures, "
          f"{'/'.join(map(str, n_lines))} lines on a sparse grid, "
          f"{win[0]}x{win[1]} px, glyph length x{amp:.0f} about 1, "
          f"medians " + "  ".join(f"lambda{i+1} {np.median(lam[live, i]):.4f}"
                                  for i in range(3)))

    # --- panel 5: histograms -------------------------------------------------
    n_panel = 4 if args.with_j else 3
    fig, axes = plt.subplots(1, n_panel, figsize=(3.9 * n_panel, 3.4))
    axes = np.atleast_1d(axes)

    def _frame(axn, v, c, lab):
        lo, hi = np.percentile(v, [0.1, 99.9])
        if hi - lo < 1e-12:
            lo, hi = v.min() - 1e-6, v.max() + 1e-6
        pad = 0.08 * (hi - lo)
        axn.hist(v, bins=np.linspace(lo - pad, hi + pad, 81), color=c,
                 alpha=0.85)
        axn.set_xlim(lo - pad, hi + pad)
        inside = lo - pad <= 1.0 <= hi + pad
        if inside:
            axn.axvline(1.0, color="0.3", lw=1.0, ls="--")
        axn.axvline(np.median(v), color="k", lw=1.2)
        axn.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        axn.tick_params(axis="x", labelsize=8)
        return lab if inside else f"{lab}   (1.0 off scale)"

    for i, (axn, c, lab) in enumerate(zip(axes[:3], STRETCH_COLORS,
                                          STRETCH_LABELS)):
        v = lam[live, i]
        axn.set_xlabel(_frame(axn, v, c, lab))
        axn.set_title(f"{lab}   median {np.median(v):.4f}\n"
                      f"[{np.percentile(v, 1):.3f}, "
                      f"{np.percentile(v, 99):.3f}] (1-99 %)", fontsize=9)
        axn.set_yticks([])
        axn.grid(alpha=0.2, lw=0.5)
    axes[0].set_ylabel("elements")
    if args.with_j:
        axes[3].set_xlabel(_frame(axes[3], J[live], "#7f7f7f", "$J$"))
        axes[3].set_title(f"$J$   median {np.median(J[live]):.6f}\n"
                          f"max |J-1| = {np.abs(J[live] - 1).max():.2e}",
                          fontsize=9)
        axes[3].set_yticks([])
        axes[3].grid(alpha=0.2, lw=0.5)

    sub = (f"   ({flat.sum()} unprestressed elements excluded)"
           if flat.any() else "")
    fig.suptitle(f"prestretch from the stress-free elastin configuration "
                 f"to the imaged one  -  {title}{sub}", fontsize=11)
    fig.tight_layout()
    png_h = out.with_name(out.name + "_histograms.png")
    fig.savefig(png_h, dpi=170)
    fig.savefig(png_h.with_suffix(".pdf"))
    plt.close(fig)

    grid.cell_data.pop(DRAWN)
    grid.save(str(out.with_suffix(".vtu")), binary=True)
    print(f"wrote {pdf_i or png_i}  (Fig. 4)")
    print(f"      {pdf_u or png_u}")
    for p in dir_pngs:
        print(f"      {p}")
    print(f"      {png_h}  (+ .pdf)")
    print(f"      {out.with_suffix('.vtu')}  (for ParaView)")
    print(f"  |u|      median {np.median(umag):.4f}  max {umag.max():.4f} mm")
    for i in range(3):
        v = lam[live, i]
        print(f"  lambda{i + 1}  median {np.median(v):.5f}  "
              f"[{v.min():.5f}, {v.max():.5f}]")
    print(f"  J        median {np.median(J[live]):.6f}  "
          f"max |J-1| {np.abs(J[live] - 1).max():.3e}")
    v = i1_gp[tissue].ravel()
    q = np.percentile(v, [1, 50, 99])
    print(f"  Ibar1e-3 at {v.size} integration points"
          + (f" ({support.sum()} support elements left out)"
             if support.any() else "")
          + f": median {q[1]:.4g}  [{q[0]:.4g}, {q[2]:.4g}] (1-99 %)  "
          f"[{v.min():.4g}, {v.max():.4g}]")


if __name__ == "__main__":
    main()
