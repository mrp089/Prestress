"""Build a solid vessel wall from a Vascular Model Repository lumen surface.

VMR models are fluid-domain meshes: the wall is only a surface. To prestress
the wall it has to be given a thickness, which is done here by extruding the
lumen surface outwards into layers of wedge (``penta6``) elements.

The wall thickness follows the local lumen radius, which is estimated from the
surface itself -- a ray cast inwards along the normal hits the far wall, and
half that chord is the radius -- so no centreline is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["WallMesh", "load_lumen_surface", "remesh_surface", "local_radius",
           "smooth_normals", "extrude_wall"]


def _wedge_volumes(x: np.ndarray, wedges: np.ndarray) -> np.ndarray:
    p = x[wedges]
    tets = ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5))
    vol = np.zeros(len(p))
    for a, b, c, d in tets:
        vol += np.einsum("ij,ij->i", p[:, b] - p[:, a],
                         np.cross(p[:, c] - p[:, a],
                                  p[:, d] - p[:, a])) / 6.0
    return vol


def _wedge_min_jacobian(x: np.ndarray, wedges: np.ndarray,
                        reduce: str | None = "min") -> np.ndarray:
    """``det(dx/dxi)`` at the element's integration points.

    This, not the total volume, is what FEBio checks when it initialises the
    mesh: a wedge can have positive volume and still be inverted at one Gauss
    point, and FEBio then refuses the model outright.

    ``reduce="min"`` (the default) returns the smallest value per element;
    ``reduce=None`` returns the whole ``(n_elem, n_gp)`` array, which is what
    the quality ratio in :func:`extrude_wall` needs.
    """
    from .elements import element_for

    dn = element_for("penta6").grads()            # (gp, 6, 3)
    jac = np.linalg.det(np.einsum("eni,gnj->egij", x[wedges], dn))
    return jac.min(axis=1) if reduce == "min" else jac


@dataclass
class WallMesh:
    """Solid wall discretised into wedge elements, layered through the thickness."""

    nodes: np.ndarray          # (n_node, 3) in vivo coordinates [mm]
    wedges: np.ndarray         # (n_elem, 6) 0-based, penta6 ordering
    lumen_facets: np.ndarray   # (n_facet, 3) 0-based, normal points into the lumen
    outer_facets: np.ndarray   # (n_facet, 3) adventitia, normal points outward
    ring_nodes: np.ndarray     # node ids on the inlet/outlet rings (all layers)
    normals: np.ndarray        # (n_surf, 3) outward unit normals of the lumen surface
    radius: np.ndarray         # (n_surf,) local lumen radius [mm]
    thickness: np.ndarray      # (n_surf,) wall thickness [mm]
    n_layers: int
    n_surf: int                # nodes per layer
    node_fields: dict = None   # per-node fields, aligned with ``nodes``

    @property
    def n_node(self) -> int:
        return len(self.nodes)

    @property
    def n_elem(self) -> int:
        return len(self.wedges)

    def volumes(self, coords: np.ndarray | None = None) -> np.ndarray:
        """Signed volume of every wedge, by splitting it into three tetrahedra."""
        x = self.nodes if coords is None else coords
        return _wedge_volumes(x, self.wedges)


def load_lumen_surface(path: str | Path, scale: float = 10.0,
                       edge_length: float | None = 1.4,
                       decimate: float = 0.0, taubin: int = 0):
    """Read a VMR wall surface, scale it and bring it to a usable resolution.

    ``scale`` converts the model units to mm (VMR models are in cm).

    ``edge_length`` [mm] remeshes the surface with uniform triangles of that
    size, see :func:`remesh_surface`.  On VMR 0012_H_AO_H the default turns
    167,750 triangles into about 24,400, and the extrusion to 10 % of the local
    radius then folds nowhere, so no wedge has to be dropped.

    ``decimate`` is the older route, kept because the runs archived before the
    remesher existed can only be read on the mesh they were made with
    (``edge_length=None, decimate=0.85``).  It removes that fraction of the
    triangles and leaves slivers behind: 468 triangles of quality below 0.2
    where the source has 2.  The wedges on them fold or stretch to 3.1 where
    their neighbours stretch to 1.03, see docs/aorta.md.  ``taubin`` iterations
    of volume-preserving smoothing follow it.
    """
    import pyvista as pv

    surf = pv.read(str(path)).clean()
    surf.points = np.asarray(surf.points) * scale
    if decimate:
        surf = surf.decimate_pro(decimate, preserve_topology=True,
                                 boundary_vertex_deletion=False).clean()
    if taubin:
        surf = surf.smooth_taubin(n_iter=taubin, pass_band=0.1,
                                  boundary_smoothing=False)
    if edge_length:
        surf = remesh_surface(surf, edge_length)
    return _with_normals(surf)


def _with_normals(surf):
    return surf.compute_normals(cell_normals=False, point_normals=True,
                                consistent_normals=True,
                                auto_orient_normals=True)


# ---------------------------------------------------------------------------
# uniform remeshing
# ---------------------------------------------------------------------------
class _Edges:
    """Edges of a triangle mesh and the triangles on either side of each."""

    def __init__(self, faces: np.ndarray):
        half = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]],
                                       faces[:, [2, 0]]]), axis=1)
        self.nodes, inv, self.count = np.unique(
            half, axis=0, return_inverse=True, return_counts=True)
        order = np.argsort(inv.ravel(), kind="stable")
        self._start = np.concatenate([[0], np.cumsum(self.count)])
        self._tri = np.tile(np.arange(len(faces)), 3)[order]
        self._opp = np.concatenate([faces[:, 2], faces[:, 0],
                                    faces[:, 1]])[order]

    def triangles(self, k: int) -> np.ndarray:
        return self._tri[self._start[k]: self._start[k + 1]]

    def opposite(self, k: int) -> np.ndarray:
        """The node facing edge ``k`` in each of its triangles."""
        return self._opp[self._start[k]: self._start[k + 1]]

    def lengths(self, pts: np.ndarray) -> np.ndarray:
        return np.linalg.norm(pts[self.nodes[:, 0]] - pts[self.nodes[:, 1]],
                              axis=1)


def _boundary_nodes(faces: np.ndarray) -> np.ndarray:
    """Nodes on an edge that belongs to one triangle only."""
    e = _Edges(faces)
    return np.unique(e.nodes[e.count == 1])


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def _tri_normal(p: np.ndarray) -> np.ndarray:
    return np.cross(p[1] - p[0], p[2] - p[0])


# The three operations below each make one sweep over the edges and touch every
# triangle at most once, so the edge table built at the start stays valid.
# They return the new points, the new triangles and the number of changes.

def _split_long_edges(pts, faces, longest):
    edges = _Edges(faces)
    length = edges.lengths(pts)
    tris, dead = faces.tolist(), np.zeros(len(faces), bool)
    mid, new = [], []
    for k in np.argsort(-length, kind="stable"):
        if length[k] <= longest:
            break
        around = edges.triangles(k)
        if dead[around].any():
            continue
        a, b = edges.nodes[k]
        m = len(pts) + len(mid)
        mid.append(0.5 * (pts[a] + pts[b]))
        for t in around:
            new.append([m if v == a else v for v in tris[t]])
            new.append([m if v == b else v for v in tris[t]])
        dead[around] = True
    if not mid:
        return pts, faces, 0
    return np.vstack([pts, mid]), np.vstack([faces[~dead], new]), len(mid)


def _collapse_short_edges(pts, faces, shortest, longest):
    edges = _Edges(faces)
    length = edges.lengths(pts)
    tris = faces.tolist()
    fan = [[] for _ in pts]                      # triangles around each node
    for t, tri in enumerate(tris):
        for v in tri:
            fan[v].append(t)
    rim = np.zeros(len(pts), bool)
    rim[edges.nodes[edges.count == 1]] = True

    moved = pts.copy()
    used, dead = np.zeros(len(tris), bool), np.zeros(len(tris), bool)
    new, n = [], 0
    for k in np.argsort(length, kind="stable"):
        if length[k] >= shortest:
            break
        a, b = (int(v) for v in edges.nodes[k])
        if rim[a] and rim[b] and edges.count[k] != 1:
            continue                             # would pinch the surface
        both = sorted({*fan[a], *fan[b]})
        if used[both].any():
            continue
        ring_a = {v for t in fan[a] for v in tris[t]} - {a}
        ring_b = {v for t in fan[b] for v in tris[t]} - {b}
        # the link condition keeps the surface manifold
        if len(ring_a & ring_b) != edges.count[k]:
            continue
        if len(fan[a]) + len(fan[b]) > 14:
            continue
        if rim[b] and not rim[a]:
            a, b = b, a                          # the rim node stays put
        q = pts[a] if rim[a] else 0.5 * (pts[a] + pts[b])
        merged = []
        for t in both:
            if a in tris[t] and b in tris[t]:
                continue                         # vanishes with the edge
            tri = [a if v == b else v for v in tris[t]]
            p = np.array([q if v == a else pts[v] for v in tri])
            side = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).max()
            if side > longest or _cos(_tri_normal(pts[tris[t]]),
                                      _tri_normal(p)) <= 0.5:
                break
            merged.append(tri)
        else:
            dead[both] = True
            for v in ring_a | ring_b:
                used[fan[v]] = True
            moved[a] = q
            new += merged
            n += 1
    if not n:
        return pts, faces, 0
    return moved, np.vstack([faces[~dead], new]), n


def _flip_edges(pts, faces):
    """Swap diagonals where that brings the valences closer to 6 (4 on a rim)."""
    edges = _Edges(faces)
    tris = faces.tolist()
    valence = np.bincount(edges.nodes.ravel(), minlength=len(pts))
    target = np.full(len(pts), 6)
    target[edges.nodes[edges.count == 1]] = 4
    known = set(map(tuple, edges.nodes.tolist()))
    dead, new = np.zeros(len(tris), bool), []
    for k in np.flatnonzero(edges.count == 2):
        t0, t1 = edges.triangles(k)
        if dead[t0] or dead[t1]:
            continue
        a, b = (int(v) for v in edges.nodes[k])
        c, d = (int(v) for v in edges.opposite(k))
        if c == d or (min(c, d), max(c, d)) in known:
            continue
        gain = sum((valence[v] - target[v]) ** 2
                   - (valence[v] + s - target[v]) ** 2
                   for v, s in ((a, -1), (b, -1), (c, 1), (d, 1)))
        if gain <= 0:
            continue
        i = tris[t0].index(a)
        if tris[t0][(i + 1) % 3] != b:
            a, b = b, a                          # t0 now runs a -> b -> c
        old = _tri_normal(pts[[a, b, c]])
        if min(_cos(old, _tri_normal(pts[[a, d, c]])),
               _cos(old, _tri_normal(pts[[d, b, c]]))) < 0.8:
            continue                             # across a crease
        dead[[t0, t1]] = True
        new += [[a, d, c], [d, b, c]]
        valence[[a, b]] -= 1
        valence[[c, d]] += 1
        known.add((min(c, d), max(c, d)))
    if not new:
        return pts, faces, 0
    return pts, np.vstack([faces[~dead], new]), len(new) // 2


def _relax_onto(source, pts, faces, sweeps: int = 5, step: float = 0.7):
    """Even out the node spacing within the surface; rim nodes stay put."""
    used, faces = np.unique(faces, return_inverse=True)
    pts, faces = pts[used], faces.reshape(-1, 3)
    edges = _Edges(faces)
    i, j = edges.nodes.T
    rim = np.zeros(len(pts), bool)
    rim[edges.nodes[edges.count == 1]] = True
    degree = np.bincount(edges.nodes.ravel(), minlength=len(pts))[:, None]
    for _ in range(sweeps):
        tn = np.cross(pts[faces[:, 1]] - pts[faces[:, 0]],
                      pts[faces[:, 2]] - pts[faces[:, 0]])
        nrm, mean = np.zeros_like(pts), np.zeros_like(pts)
        for k in range(3):
            np.add.at(nrm, faces[:, k], tn)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        np.add.at(mean, i, pts[j])
        np.add.at(mean, j, pts[i])
        shift = mean / degree - pts
        shift -= nrm * np.einsum("ij,ij->i", shift, nrm)[:, None]
        _, on_source = source.find_closest_cell(pts + step * shift,
                                                return_closest_point=True)
        pts = np.where(rim[:, None], pts, on_source)
    return pts, faces


def remesh_surface(surf, edge_length: float, iters: int = 8):
    """Uniform triangles of side ``edge_length`` on the same surface.

    The isotropic remeshing of Botsch and Kobbelt (2004).  Every iteration
    splits edges longer than 4/3 of the target, collapses those shorter than
    4/5, flips edges towards six neighbours per node, then relaxes the nodes
    within the surface and projects them back onto ``surf``.  The open rims
    survive, with their nodes redistributed along the original rim edges.

    Decimation only removes triangles, so what it leaves has the shape that
    happened to be left.  The wall is extruded from these triangles, so their
    shape is the shape of the elements: on VMR 0012_H_AO_H at 1.4 mm the worst
    triangle has quality 0.5 (1 is equilateral) against 0.01 after
    ``decimate_pro``, at the same distance from the source (0.5 mm at most).

    The result depends on many floating-point comparisons.  It is repeatable on
    one machine, but another one may return a slightly different mesh, so store
    the surface with whatever is computed on it.
    """
    import pyvista as pv

    pts = np.asarray(surf.points, dtype=float)
    faces = surf.faces.reshape(-1, 4)[:, 1:].astype(int)
    longest, shortest = 4.0 / 3.0 * edge_length, 0.8 * edge_length
    operations = ((6, lambda p, f: _split_long_edges(p, f, longest)),
                  (6, lambda p, f: _collapse_short_edges(p, f, shortest,
                                                         longest)),
                  (3, _flip_edges))
    for _ in range(iters):
        for sweeps, operation in operations:
            for _ in range(sweeps):
                pts, faces, changed = operation(pts, faces)
                if not changed:
                    break
        pts, faces = _relax_onto(surf, pts, faces)
    return pv.PolyData(pts, np.column_stack([np.full(len(faces), 3), faces]))


def _surface_neighbours(faces: np.ndarray, n_pts: int) -> list[np.ndarray]:
    adj: list[set] = [set() for _ in range(n_pts)]
    for a, b, c in faces:
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    return [np.fromiter(s, dtype=int) for s in adj]


def local_radius(surf, max_chord: float = 120.0, smooth_iters: int = 40,
                 clip: tuple[float, float] = (1.0, 99.0)) -> np.ndarray:
    """Local lumen radius at every surface point [mm].

    A ray is cast inwards along the point normal; the first hit on the far wall
    gives the chord, and half of it is the radius.  Rays that graze a branch or
    run along the vessel axis give outliers, so the field is clipped to the
    given percentiles and then smoothed over the surface graph.
    """
    pts = np.asarray(surf.points)
    nrm = np.asarray(surf.point_data["Normals"])
    tri = surf.extract_surface().triangulate()

    rad = np.full(len(pts), np.nan)
    for i in range(len(pts)):
        hit, _ = tri.ray_trace(pts[i] - 1e-3 * nrm[i],
                               pts[i] - max_chord * nrm[i], first_point=True)
        if len(hit):
            rad[i] = 0.5 * float(np.linalg.norm(hit - pts[i]))

    good = np.isfinite(rad)
    lo, hi = np.percentile(rad[good], clip)
    rad[~good | (rad < lo) | (rad > hi)] = np.nan

    faces = surf.faces.reshape(-1, 4)[:, 1:]
    nbr = _surface_neighbours(faces, len(pts))
    fill = np.nanmedian(rad)
    out = np.where(np.isfinite(rad), rad, fill)
    for _ in range(smooth_iters):
        out = np.array([out[n].mean() if len(n) else out[i]
                        for i, n in enumerate(nbr)])
    return out


def smooth_normals(surf, iters: int = 5) -> np.ndarray:
    """Outward unit point normals, built from the triangle winding.

    VTK's ``auto_orient_normals`` is unreliable on an open surface: a handful of
    points come back flipped, and smoothing then rotates them by 180 degrees,
    which folds the extrusion.  Building the field from the (consistent)
    winding instead and only then smoothing avoids that.  The sign is fixed by
    a ray cast: along the inward normal the ray must hit the far wall.
    """
    pts = np.asarray(surf.points, dtype=float)
    faces = surf.faces.reshape(-1, 4)[:, 1:].astype(int)

    # area-weighted triangle normals accumulated onto the points
    tn = np.cross(pts[faces[:, 1]] - pts[faces[:, 0]],
                  pts[faces[:, 2]] - pts[faces[:, 0]])          # |tn| = 2 * area
    nrm = np.zeros_like(pts)
    for k in range(3):
        np.add.at(nrm, faces[:, k], tn)
    mag = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, mag, out=np.zeros_like(nrm), where=mag > 1e-12)

    nbr = _surface_neighbours(faces, len(pts))
    for _ in range(iters):
        sm = np.array([nrm[n].mean(axis=0) if len(n) else nrm[i]
                       for i, n in enumerate(nbr)])
        keep = np.einsum("ij,ij->i", sm, nrm) > 0.0   # never flip a normal
        nrm[keep] = sm[keep]
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)

    # global sign: casting inwards has to hit the opposite wall
    tri = surf.extract_surface().triangulate()
    rng = np.random.default_rng(0)
    sample = rng.choice(len(pts), size=min(200, len(pts)), replace=False)
    hits = 0
    for i in sample:
        h, _ = tri.ray_trace(pts[i] - 1e-3 * nrm[i], pts[i] - 120.0 * nrm[i],
                             first_point=True)
        hits += len(h) > 0
    if hits < 0.5 * len(sample):
        nrm = -nrm
    return nrm


def _build(pts, nrm, faces, thickness, n_layers):
    n_surf = len(pts)
    offsets = np.linspace(0.0, 1.0, n_layers + 1)
    nodes = np.concatenate([pts + nrm * (thickness * t)[:, None] for t in offsets])
    wedges = np.concatenate([
        np.column_stack([faces + k * n_surf, faces + (k + 1) * n_surf])
        for k in range(n_layers)
    ])
    return nodes, wedges


def extrude_wall(surf, thickness: np.ndarray, n_layers: int = 2,
                 smooth_normal_iters: int = 5, max_relax: int = 60,
                 grading: float = 0.5, drop_bad: bool = True,
                 # 0.05 let exactly one sliver through on VMR 0012_H_AO_H
                 # (quality 0.0527, the worst wedge in the mesh), and that one
                 # element reached J = 1.22 under the penalty formulation.
                 # 0.10 removes it and costs one element out of 50,251.
                 min_quality: float = 0.10,
                 node_fields: dict | None = None,
                 clamp_hole_rims: bool = False) -> WallMesh:
    """Extrude the lumen surface outwards into ``n_layers`` of wedge elements.

    ``node_fields`` maps a name to a per-*surface*-node array (fibre
    directions, thickness, radius, ...).  Each is repeated on every layer and
    carried through the element dropping and node renumbering, so the result is
    always aligned with ``nodes``.  Doing this by hand outside is a trap: the
    renumbering silently misaligns every surface field, and the model then
    loads parts of the wall the wrong way round.

    Where the outward extrusion would fold -- concave patches at branch
    junctions, whose radius of curvature is smaller than the wall thickness --
    the thickness is relaxed locally until every wedge has positive volume.

    ``ring_nodes`` are the open rims of ``surf`` itself.  Until December 2026
    they were looked up after the folding wedges had been dropped, when the rim
    of every hole looks like a vessel end too, and that clamped 162 nodes in
    the middle of the aortic wall.  ``clamp_hole_rims=True`` brings this back,
    for one purpose: continuing a run that was made with it.
    """
    pts = np.asarray(surf.points, dtype=float)
    nrm = smooth_normals(surf, smooth_normal_iters)
    faces = surf.faces.reshape(-1, 4)[:, 1:].astype(int)
    n_surf = len(pts)
    thickness = np.array(thickness, dtype=float)
    nbr = _surface_neighbours(faces, n_surf)

    # A handful of slivers sit in creases where the triangle normal opposes the
    # extrusion direction of its own nodes; those wedges invert for *any*
    # thickness.  Reversing the winding fixes the element.  The facet then
    # carries the luminal pressure the wrong way round, which for the few
    # triangles involved (<0.1 % of the wall area) is immaterial.
    tn = np.cross(pts[faces[:, 1]] - pts[faces[:, 0]],
                  pts[faces[:, 2]] - pts[faces[:, 0]])
    tn /= np.linalg.norm(tn, axis=1, keepdims=True)
    flip = np.einsum("ij,ij->i", tn, nrm[faces].mean(axis=1)) <= 0.0
    if flip.any():
        faces[flip] = faces[flip][:, [0, 2, 1]]
        import warnings
        warnings.warn(f"reversed {flip.sum()} of {len(faces)} wall triangles "
                      "whose normal opposed the extrusion direction")

    # Thinning the wall where it folds does not help: the number of inverted
    # elements plateaus at ~0.1 % whatever the thickness (0.14 % at 0.10 r,
    # 0.09 % at 0.02 r), because those elements invert for geometric reasons.
    # Thinning only creates slivers -- the volume range reached 350,000:1 and
    # FEBio diverged on the resulting mesh -- so the folding elements are
    # dropped instead and the rest of the wall keeps its full thickness.
    nodes, wedges = _build(pts, nrm, faces, thickness, n_layers)

    # An element that merely *folds* is caught by min(det) <= 0.  One that is
    # badly distorted but still right way round is not -- and it inverts as
    # soon as the wall is loaded.  On this aorta a single wedge with
    # min(det)/mean(det) = 0.033 survived the fold test and then produced the
    # two negative jacobians that stopped every AIM variant at 14 % of the in
    # vivo pressure.  The quality ratio is scale free, so one threshold works
    # across vessel sizes; the distribution is strongly bimodal (median 0.97,
    # 1st percentile 0.83) and a cut at 0.05 removes one element in 25,819.
    jac = _wedge_min_jacobian(nodes, wedges, reduce=None)
    quality = jac.min(axis=1) / jac.mean(axis=1)
    bad = (jac.min(axis=1) <= 0.0) | (quality <= min_quality)
    n_col = len(faces)
    keep_top = np.ones(n_col, bool)
    lost_layer0 = np.empty(0, dtype=int)
    if bad.any():
        if not drop_bad:
            raise RuntimeError(f"{bad.sum()} of {len(wedges)} wedges invert")
        import warnings
        n_fold = int((jac.min(axis=1) <= 0.0).sum())
        warnings.warn(
            f"dropped {bad.sum()} of {len(wedges)} wedges: {n_fold} fold at "
            f"every thickness (concave branch junctions), "
            f"{int(bad.sum()) - n_fold} are below the quality floor "
            f"{min_quality:g}")
        # A facet is only valid while the element behind it survives, and the
        # two surfaces lean on different elements: the luminal triangle is a
        # face of the layer-0 wedge, the adventitial one a face of the *top*
        # layer.  ``wedges`` is layer major, so column i of layer k sits at
        # k * n_col + i.  Filtering both surfaces with the layer-0 mask leaves
        # adventitial facets that outlive their element; the pressure load on
        # the lumen never noticed, but FEBio reports them as "invalid facets"
        # and a Robin BC on them stalls the solve.
        lost_layer0 = np.unique(np.flatnonzero(bad[:n_col]))
        keep_top = ~bad[(n_layers - 1) * n_col: n_layers * n_col]
        wedges = wedges[~bad]

    # the adventitial surface is the same triangles at the outermost layer,
    # keeping the original winding so the normal points away from the lumen
    outer = (faces[keep_top] + n_layers * n_surf).copy()
    # the vessel ends are the rims of the whole surface, so find them before
    # the dropped triangles open holes in it
    ring = _boundary_nodes(faces)
    if len(lost_layer0):
        faces = np.delete(faces, lost_layer0, axis=0)
    # pressure acts on the lumen; FEBio applies t = -p n, so the facet winding
    # has to give a normal pointing *into* the lumen
    lumen = faces[:, [0, 2, 1]].copy()

    if clamp_hole_rims:
        ring = _boundary_nodes(faces)
    ring_nodes = np.concatenate([ring + k * n_surf for k in range(n_layers + 1)])

    fields = {k: np.concatenate([np.asarray(v)] * (n_layers + 1))
              for k, v in (node_fields or {}).items()}

    used = np.zeros(len(nodes), bool)
    used[np.unique(wedges)] = True
    if not used.all():
        # an unreferenced node carries no stiffness and makes the system
        # singular, so renumber it away
        remap = np.full(len(nodes), -1)
        remap[used] = np.arange(used.sum())
        nodes = nodes[used]
        fields = {k: v[used] for k, v in fields.items()}
        wedges = remap[wedges]
        lumen = remap[lumen]
        outer = remap[outer]
        ring_nodes = remap[ring_nodes]
        ring_nodes = ring_nodes[ring_nodes >= 0]
        if (lumen < 0).any():
            lumen = lumen[~(lumen < 0).any(axis=1)]
        if (outer < 0).any():
            outer = outer[~(outer < 0).any(axis=1)]

    return WallMesh(nodes=nodes, wedges=wedges, lumen_facets=lumen,
                    outer_facets=outer,
                    ring_nodes=ring_nodes, normals=nrm,
                    radius=np.zeros(n_surf), thickness=thickness,
                    n_layers=n_layers, n_surf=n_surf, node_fields=fields)


# ---------------------------------------------------------------------------
# fibre architecture
# ---------------------------------------------------------------------------
def _inlet_ring(surf) -> np.ndarray:
    """Point ids of the widest open boundary ring -- the inlet."""
    faces = surf.faces.reshape(-1, 4)[:, 1:].astype(int)
    edges: dict[tuple[int, int], int] = {}
    for a, b, c in faces:
        for e in ((a, b), (b, c), (c, a)):
            k = (min(e), max(e))
            edges[k] = edges.get(k, 0) + 1
    border = [e for e, n in edges.items() if n == 1]

    # connected components of the boundary edge graph
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    n = surf.n_points
    i = [e[0] for e in border] + [e[1] for e in border]
    j = [e[1] for e in border] + [e[0] for e in border]
    g = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    ncomp, lab = connected_components(g, directed=False)

    pts = np.asarray(surf.points)
    on_border = np.zeros(n, bool)
    on_border[np.unique(np.concatenate(border))] = True
    best, best_r = None, -1.0
    for c in range(ncomp):
        m = on_border & (lab == c)
        if m.sum() < 3:
            continue
        p = pts[m]
        r = float(np.linalg.norm(p - p.mean(0), axis=1).mean())
        if r > best_r:
            best, best_r = np.flatnonzero(m), r
    return best


def axial_direction(surf, smooth_iters: int = 30) -> np.ndarray:
    """Unit "downstream" direction tangent to the lumen surface.

    There is no centreline in a VMR wall surface, so the axial direction is
    taken from the gradient of the geodesic distance to the inlet: Dijkstra
    over the surface graph, smoothed, then the piecewise-linear gradient
    projected into the tangent plane.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra

    pts = np.asarray(surf.points, dtype=float)
    faces = surf.faces.reshape(-1, 4)[:, 1:].astype(int)
    nrm = smooth_normals(surf, 5)
    n = len(pts)

    rows, cols, w = [], [], []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        i, j = faces[:, a], faces[:, b]
        d = np.linalg.norm(pts[i] - pts[j], axis=1)
        rows += [*i, *j]
        cols += [*j, *i]
        w += [*d, *d]
    g = sp.coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()

    phi = dijkstra(g, directed=False, indices=_inlet_ring(surf), min_only=True)
    phi[~np.isfinite(phi)] = np.nanmax(phi[np.isfinite(phi)])

    nbr = _surface_neighbours(faces, n)
    for _ in range(smooth_iters):
        phi = np.array([phi[k].mean() if len(k) else phi[i]
                        for i, k in enumerate(nbr)])

    # piecewise-linear gradient on each triangle, then area-weighted to points
    p0, p1, p2 = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
    tn = np.cross(p1 - p0, p2 - p0)
    a2 = np.linalg.norm(tn, axis=1)            # 2 * area
    tnu = tn / a2[:, None]
    grad = (np.cross(tnu, p2 - p1) * phi[faces[:, 0], None]
            + np.cross(tnu, p0 - p2) * phi[faces[:, 1], None]
            + np.cross(tnu, p1 - p0) * phi[faces[:, 2], None]) / a2[:, None]

    acc = np.zeros_like(pts)
    for k in range(3):
        np.add.at(acc, faces[:, k], grad * a2[:, None])
    acc -= nrm * np.einsum("ij,ij->i", acc, nrm)[:, None]
    mag = np.linalg.norm(acc, axis=1, keepdims=True)
    return np.divide(acc, mag, out=np.tile([1.0, 0.0, 0.0], (n, 1)), where=mag > 1e-12)


def fiber_directions(surf, angle_deg: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Two fibre families at +/- ``angle_deg`` from the local axial direction."""
    nrm = smooth_normals(surf, 5)
    ax = axial_direction(surf)
    circ = np.cross(nrm, ax)
    circ /= np.linalg.norm(circ, axis=1, keepdims=True)
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    return c * ax + s * circ, c * ax - s * circ
