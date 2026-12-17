"""The extruded vessel wall: uniform remeshing, vessel ends, stored surfaces.

The first three run on synthetic tubes and need pyvista only.  The last one
needs the VMR aorta, which is not in the repository, and passes without it.
"""

from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

AORTA = ROOT / ("0012_H_AO_H/Simulations/0095_0001/mesh-complete/"
                "walls_combined.vtp")


def _tube(n_theta: int, n_z: int, radius: float = 10.0, length: float = 40.0):
    """Open tube along z, normals pointing outwards."""
    import pyvista as pv

    th = 2.0 * np.pi * np.arange(n_theta) / n_theta
    z = np.linspace(0.0, length, n_z + 1)
    pts = np.column_stack([np.tile(radius * np.cos(th), n_z + 1),
                           np.tile(radius * np.sin(th), n_z + 1),
                           np.repeat(z, n_theta)])
    i = np.arange(n_theta)
    j = (i + 1) % n_theta
    tri = np.concatenate([
        np.concatenate([np.column_stack([i, j, j + n_theta]),
                        np.column_stack([i, j + n_theta, i + n_theta])])
        + k * n_theta for k in range(n_z)])
    return pv.PolyData(pts, np.column_stack([np.full(len(tri), 3), tri]))


def _triangles(surf):
    return np.asarray(surf.points), surf.faces.reshape(-1, 4)[:, 1:]


def _quality(surf) -> np.ndarray:
    """4 sqrt(3) area / sum of squared sides: 1 equilateral, 0 degenerate."""
    p, t = _triangles(surf)
    a, b, c = (p[t[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return 4.0 * np.sqrt(3.0) * area / sum(
        ((u - v) ** 2).sum(axis=1) for u, v in ((a, b), (b, c), (c, a)))


def test_only_the_vessel_ends_are_clamped():
    """A hole left by a dropped wedge is not a vessel end.

    A pit in the surface folds the extrusion, so wedges are dropped there and
    leave a hole.  Its rim used to be clamped together with the two ends.
    """
    from prestress.wall import extrude_wall

    surf = _tube(60, 40)
    pts = np.asarray(surf.points).copy()
    pit = (np.arange(18, 23)[:, None] * 60 + np.arange(28, 33)).ravel()
    pts[pit] *= [0.2, 0.2, 1.0]                         # half way along
    surf.points = pts
    thickness = np.full(surf.n_points, 3.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mesh = extrude_wall(surf, thickness)
        old = extrude_wall(surf, thickness, clamp_hole_rims=True)
    n_tri = surf.n_cells
    assert mesh.n_elem < 2 * n_tri, "nothing was dropped, so nothing is tested"

    z = mesh.nodes[mesh.ring_nodes, 2]
    assert np.all(np.minimum(z, 40.0 - z) < 0.5)
    assert len(mesh.ring_nodes) == 2 * 60 * 3           # two ends, three layers

    z = old.nodes[old.ring_nodes, 2]
    assert (np.minimum(z, 40.0 - z) > 10.0).any(), "the old rule clamps the rim"


def test_remeshing_makes_uniform_triangles_on_the_same_surface():
    from prestress.wall import _Edges, extrude_wall, remesh_surface

    source = _tube(200, 10)                             # 0.3 x 4 mm slivers
    assert np.median(_quality(source)) < 0.2
    surf = remesh_surface(source, 1.4)
    p, t = _triangles(surf)
    edges = _Edges(t)

    # The worst triangle hangs on rounding, because a regular tube has many
    # edges of equal length: 0.38 to 0.63 under 1e-6 mm of jitter, 0.37 on the
    # x86 cluster.  The bulk of them does not.
    quality = _quality(surf)
    assert quality.min() > 0.25 and np.percentile(quality, 1) > 0.6
    assert abs(np.median(edges.lengths(p)) - 1.4) < 0.15
    # still an open tube: no edge with three triangles, both ends in place
    assert edges.count.max() == 2
    rim = np.unique(edges.nodes[edges.count == 1])
    assert set(np.round(p[rim, 2], 6)) == {0.0, 40.0}
    assert p.shape[0] - len(edges.nodes) + len(t) == 0  # Euler, a tube
    # on the source, and wound the same way round
    r = np.hypot(p[:, 0], p[:, 1])
    assert r.max() < 10.0 + 1e-6 and r.min() > 9.95
    assert abs(surf.area / source.area - 1.0) < 0.01
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    c = p[t].mean(axis=1) * [1.0, 1.0, 0.0]
    assert np.all(np.einsum("ij,ij->i", n, c) > 0.0)

    mesh = extrude_wall(surf, np.full(surf.n_points, 1.0))
    assert mesh.n_elem == 2 * len(t)


def test_a_run_is_read_back_on_its_own_mesh():
    """New runs store their surface; older ones still get the decimated wall."""
    from run_aorta import SURFACE, build_wall

    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tmp = Path(tmp)
        src, cache = str(tmp / "walls.vtp"), tmp / "cache/radius.npz"
        tube = _tube(120, 80)
        tube.points *= 0.1                              # VMR models are in cm
        tube.save(src)

        old, new = tmp / "old", tmp / "new"
        old.mkdir()
        _, before, r_old, *_ = build_wall(cache, src, 0.1, run=old)
        np.savez(old / "aim_nodal.npz", X=before.nodes)
        assert not (old / SURFACE).exists()

        _, made, r_new, *_ = build_wall(cache, src, 0.1, run=new, new=True)
        _, read, *_ = build_wall(cache, src, 0.1, run=new)
        assert (new / SURFACE).is_file()
        assert np.array_equal(made.nodes, read.nodes)
        assert np.array_equal(made.wedges, read.wedges)
        assert np.array_equal(made.ring_nodes, read.ring_nodes)
        assert len(made.nodes) != len(before.nodes)
        # the cached radius is carried over, so the wall keeps its thickness
        assert abs(np.median(r_new) - np.median(r_old)) < 0.05

        _, again, *_ = build_wall(cache, src, 0.1, run=old)
        assert np.array_equal(again.nodes, before.nodes)
        try:
            build_wall(cache, src, 0.1, run=old, new=True)
        except SystemExit:
            pass
        else:
            raise AssertionError("a new run overwrote results on the old mesh")


def test_the_aorta_wall_folds_nowhere():
    if not AORTA.exists():      # the aorta mesh is not in the repository
        return
    from prestress.wall import (_boundary_nodes, _wedge_min_jacobian,
                                extrude_wall, load_lumen_surface, local_radius)

    surf = load_lumen_surface(str(AORTA))
    _, t = _triangles(surf)
    assert _quality(surf).min() > 0.4
    mesh = extrude_wall(surf, np.clip(0.1 * local_radius(surf), 0.2, 2.0))
    assert mesh.n_elem == 2 * len(t)
    assert len(mesh.ring_nodes) == 3 * len(_boundary_nodes(t))
    jac = _wedge_min_jacobian(mesh.nodes, mesh.wedges, reduce=None)
    assert (jac.min(axis=1) / jac.mean(axis=1)).min() > 0.4


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
