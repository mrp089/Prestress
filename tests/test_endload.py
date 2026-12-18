"""The cylinder's axial tether: a resultant that does not move with the mesh.

    python tests/test_endload.py

A follower traction on the end annulus delivers ``sigma * A_deformed``, and
the end bulges under it, so the wall ends up carrying more axial force than
it was given -- 0.32 per cent at ``n_r = 8``, which ``lam_z`` answers about
one and a half for one.  These check that the nodal form carries exactly
what it is handed, whatever the mesh or the deformation does.
"""

import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prestress.febio import cylinder_model, end_nodal_forces
from prestress.mesh import build_cylinder_mesh
from prestress.params import CylinderGeometry

A_O, H_O = 0.647, 0.04              # Latorre's mouse DTA, mm
SIGMA = 249.74536                   # the closure's axial Cauchy stress, kPa
EXACT = np.pi * ((A_O + H_O) ** 2 - A_O ** 2)     # mm^2


def _mesh(n_theta=64, n_r=4, n_z=8):
    return build_cylinder_mesh(CylinderGeometry(
        r_inner=A_O, thickness=H_O, length=1.0,
        n_theta=n_theta, n_r=n_r, n_z=n_z))


def test_the_resultant_is_the_one_asked_for():
    """To machine precision, not to quadrature.

    The thick-wall inverse imposes ``sigma * pi((a+h)^2 - a^2)``; anything
    that does not land on that number is comparing two different problems.
    """
    f = end_nodal_forces(_mesh(), SIGMA)
    assert abs(f[:, 2].sum() / (SIGMA * EXACT) - 1.0) < 1e-14


def test_the_resultant_does_not_depend_on_the_mesh():
    """Including the chord error a pressure form cannot avoid.

    Integrating a traction over the meshed annulus gives the inscribed
    polygon's area, short of the circle's by 1 - (n/2pi) sin(2pi/n): 0.64
    per cent at n_theta = 32, still 0.040 at 128.  The nodal form carries
    the resultant, so refinement moves nothing.
    """
    totals = [end_nodal_forces(_mesh(n_theta=n), SIGMA)[:, 2].sum()
              for n in (32, 64, 128)]
    assert max(totals) - min(totals) < 1e-12 * abs(totals[0])

    # and the polygon deficit the pressure form would have had is real
    poly = (32 / (2 * np.pi)) * np.sin(2 * np.pi / 32)
    assert 0.0064 < 1.0 - poly < 0.0065


def test_only_the_end_ring_is_pulled_and_only_along_the_axis():
    mesh = _mesh(n_theta=64, n_r=4, n_z=8)
    f = end_nodal_forces(mesh, SIGMA)

    assert np.all(f[:, :2] == 0.0)
    assert np.all(f[:, 2] >= 0.0)

    loaded = np.flatnonzero(f[:, 2] > 0.0)
    assert len(loaded) == 64 * (4 + 1)
    assert np.allclose(mesh.nodes[loaded, 2], mesh.geo.length)


def test_the_share_each_node_takes_follows_the_annulus():
    """Mid-wall nodes sit on two facets, the edges on one, so the edges get
    about half -- a quarter of a facet each way.  A node's share also grows
    with radius, because the facets do."""
    mesh = _mesh(n_theta=64, n_r=4, n_z=8)
    f = end_nodal_forces(mesh, SIGMA)[:, 2]
    loaded = np.flatnonzero(f > 0.0)
    r = np.linalg.norm(mesh.nodes[loaded, :2], axis=1)

    inner, outer = r.min(), r.max()
    edge = f[loaded][np.isclose(r, inner)].mean()
    mid = f[loaded][(r > inner + 1e-9) & (r < outer - 1e-9)].mean()
    assert 0.4 < edge / mid < 0.6


def test_pressure_is_still_available_for_the_runs_that_used_it():
    mesh = _mesh()
    m = cylinder_model(mesh, axial_stress=SIGMA, end_load="pressure")
    assert m.nodal_loads is None
    assert m.pressures == (("end", -SIGMA),)

    m = cylinder_model(mesh, axial_stress=SIGMA)          # planar by default
    assert m.pressures == () and m.surfaces == {}
    assert m.nodal_loads is not None and m.ties


def test_no_axial_stress_means_no_end_load_either_way():
    for how in ("nodal", "pressure"):
        m = cylinder_model(_mesh(), axial_stress=0.0, end_load=how)
        assert m.nodal_loads is None and m.pressures == ()


def test_an_unknown_end_load_is_refused():
    try:
        cylinder_model(_mesh(), axial_stress=SIGMA, end_load="follower")
    except ValueError as e:
        assert "follower" in str(e)
    else:
        raise AssertionError("a misspelled end_load went through silently")


def test_the_written_file_carries_the_whole_resultant():
    """Through the writer, not just the array: the map and the load that
    reads it have to agree on a name, and the node set has to be declared or
    FEBio rejects the file outright."""
    from prestress.febio import write_elastin_feb
    from prestress.params import MaterialParams

    mesh = _mesh(n_theta=32, n_r=2, n_z=4)
    model = cylinder_model(mesh, axial_stress=SIGMA)
    with tempfile.TemporaryDirectory() as d:
        path = write_elastin_feb(Path(d) / "e.feb", model,
                                 MaterialParams(name="t"), 13.9134)
        xml = path.read_text()

    assert '<nodal_load name="end_force" type="nodal_force"' in xml
    assert '<value lc="1" type="map">end_force</value>' in xml
    assert '<NodeSet name="all">' in xml

    block = xml.split('<NodeData name="end_force"')[1].split("</NodeData>")[0]
    rows = re.findall(r'<node lid="\d+">([^<]+)</node>', block)
    fz = np.array([float(r.split(",")[2]) for r in rows])
    assert len(fz) == model.n_node
    assert abs(fz.sum() / (SIGMA * EXACT) - 1.0) < 1e-12


def test_a_planar_end_ties_every_end_node_and_keeps_the_resultant():
    """The leader carries the whole force: FEBio drops a nodal load on a
    tied dof, which first left the end with nothing and shortened the
    cylinder from 1.0 to 0.59 mm on the AIM's first iterate."""
    from prestress.febio import _fixed_dofs, _fmt_bcs

    mesh = _mesh(n_theta=32, n_r=2, n_z=4)
    m = cylinder_model(mesh, axial_stress=SIGMA, end_load="planar")
    z = mesh.nodes[:, 2]
    end = set(np.flatnonzero(np.isclose(z, z.max())).tolist())

    leaders = {lead for _, lead, _ in m.ties}
    followers = {f for f, _, _ in m.ties}
    assert len(leaders) == 1 and {a for _, _, a in m.ties} == {2}
    assert followers | leaders == end and not followers & leaders

    (lead,) = leaders
    fz = m.nodal_loads[:, 2]
    assert abs(fz.sum() / (SIGMA * EXACT) - 1.0) < 1e-12
    assert abs(fz[lead] - fz.sum()) < 1e-12 * abs(fz.sum())
    assert not fz[sorted(followers)].any()
    assert not m.nodal_loads[:, :2].any()

    # written as exact constraints, and left to equilibrium by a hold
    xml = _fmt_bcs(m.bcs, m.ties)
    assert xml.count('type="linear constraint"') == len(followers)
    assert f"<child_dof><node>{lead + 1}</node><dof>z</dof>" in xml
    assert end <= _fixed_dofs(m)[2]

    # the other end loads are untouched
    assert cylinder_model(mesh, axial_stress=SIGMA, end_load="nodal").ties == ()


def test_a_planar_end_without_axial_stress_is_still_planar():
    m = cylinder_model(_mesh(), axial_stress=0.0, end_load="planar")
    assert m.nodal_loads is None and m.ties


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
