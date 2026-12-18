"""Write, run and read FEBio 4 models of the prestressed cylinder.

Two material models are used:

``Mooney-Rivlin``
    FEBio's built-in uncoupled solid with ``c2 = 0``, i.e. exactly Eq. 11 of the
    manuscript.  Used for the black-box AIM solves.

``prestress_cmm``
    The plugin in ``febio_plugin/``: the same elastin model plus one family of
    embedded fibres that can turn over.  Used for the growth study, and, with
    ``phi_c = 0``, as a drop-in replacement for the elastin-only model so that
    both stages of the study use an identical discretisation.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import subprocess
from pathlib import Path

import numpy as np

from dataclasses import dataclass, field

from .mesh import CylinderMesh
from .params import MaterialParams

__all__ = [
    "FEModel",
    "cylinder_model",
    "end_nodal_forces",
    "wall_model",
    "febio_executable",
    "plugin_path",
    "write_elastin_feb",
    "write_cmm_feb",
    "run_febio",
    "read_node_log",
    "read_node_log_all",
]

@dataclass
class FEModel:
    """What the writer needs to know about a mesh, whatever its shape.

    Keeps the input writer independent of the cylinder: the aorta wall is
    wedges with triangular luminal facets and a single clamped ring node set,
    the cylinder is hexahedra with quadrilateral facets and three symmetry
    sets, and both go through the same code.
    """

    nodes: np.ndarray                      # (n_node, 3)
    elements: np.ndarray                   # (n_elem, nodes-per-element)
    facets: np.ndarray                     # pressure surface, 0-based
    elem_type: str = "hex8"                # FEBio element name
    facet_type: str = "quad4"
    nodesets: dict = field(default_factory=dict)      # name -> node ids
    bcs: tuple = ()                        # (name, nodeset, (x, y, z)) triples
    # Beyond the single pressurised surface above: the heart has four
    # endocardial surfaces at different end-diastolic pressures and two
    # elastically supported ones (pericardium, great vessels).
    surfaces: dict = field(default_factory=dict)      # name -> facets
    pressures: tuple = ()                  # (surface, value [kPa]) pairs
    robin: tuple = ()                      # (name, surface, k_n, k_t) tuples
    # A follower pressure's resultant is the traction times the *deformed*
    # area, so an end that bulges under load carries more force than it was
    # given.  Nodal forces carry exactly what they are handed, whatever the
    # mesh does, which is what a comparison against an imposed resultant
    # needs.
    nodal_loads: np.ndarray | None = None  # (n_node, 3) dead forces [mN]
    # Exact linear constraints u_follower = u_leader in one axis, written as
    # FEBio 4 "linear constraint" BCs and imposed by elimination.  FEBio
    # drops a nodal load on an eliminated dof, so a follower carries none.
    ties: tuple = ()                       # (follower, leader, axis) triples

    @property
    def n_node(self) -> int:
        return len(self.nodes)

    @property
    def n_elem(self) -> int:
        return len(self.elements)


def cylinder_top_facets(mesh: CylinderMesh) -> np.ndarray:
    """The free end's annulus, oriented so its normal points out of the wall.

    Built from the node numbering rather than stored on the mesh, so nothing
    that already unpacks a ``CylinderMesh`` has to change; the orientation is
    settled by computing one facet normal instead of by reasoning about the
    winding, because getting that backwards turns a tether into a squeeze.
    """
    geo = mesh.geo
    nt, nr, nz = geo.n_theta, geo.n_r, geo.n_z

    def nid(it, ir):
        return ((nz * (nr + 1)) + ir) * nt + (it % nt)

    f = np.array([[nid(it, ir), nid(it + 1, ir),
                   nid(it + 1, ir + 1), nid(it, ir + 1)]
                  for ir in range(nr) for it in range(nt)], dtype=int)
    q = mesh.nodes[f[0]]
    if np.cross(q[1] - q[0], q[3] - q[0])[2] < 0.0:
        f = f[:, ::-1]
    return f


def end_nodal_forces(mesh: CylinderMesh, axial_stress: float) -> np.ndarray:
    """The end load as dead nodal forces totalling ``axial_stress * A``.

    ``A`` is the exact in vivo annulus, ``pi((a+h)^2 - a^2)``, not the meshed
    polygon.  The analytic thick-wall inverse this is measured against
    imposes that resultant, and an ``n_theta``-gon falls short of it by
    ``1 - (n/2pi) sin(2pi/n)`` -- 0.040 per cent at ``n_theta = 128``.

    The share each node takes is the facets' own, a quarter of every facet it
    belongs to; only the shape of that distribution matters, because the sum
    is renormalised to the resultant afterwards.
    """
    a, h = mesh.geo.r_inner, mesh.geo.thickness
    total = float(axial_stress) * np.pi * ((a + h) ** 2 - a ** 2)

    quads = cylinder_top_facets(mesh)
    q = mesh.nodes[quads]
    area = 0.5 * np.linalg.norm(
        np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1)

    w = np.zeros(len(mesh.nodes))
    np.add.at(w, quads, 0.25 * area[:, None])

    f = np.zeros((len(mesh.nodes), 3))
    f[:, 2] = total * w / w.sum()
    return f


def cylinder_model(mesh: CylinderMesh, axial_stress: float = 0.0,
                   end_load: str = "planar") -> FEModel:
    """The idealised vessel: hexahedra, axis-aligned symmetry constraints.

    ``axial_stress`` is the mean axial Cauchy stress carried by the wall at
    the open end, in kPa.  Zero, the default, is the manuscript's cylinder:
    one end on an axial symmetry plane and the other carrying nothing at all,
    so the wall is free to shorten under pressure and the axial prestretch
    comes out below one.  A real vessel is held in tension by what it is
    attached to, and that tether is the one thing that fixes the axial
    prestretch -- without it the longitudinal component of ``G_e`` is not a
    prediction of the algorithm but of the boundary condition.

    ``end_load`` decides how that tether is applied.

    ``nodal`` hands the end ring dead forces summing to
    ``axial_stress`` times the exact annulus.  ``pressure`` is what this did
    first: a follower traction on the end facets, written as a negative
    pressure because FEBio's pressure acts along the inward normal, so a
    tensile end load is a suction on an outward-oriented surface.

    The follower form is wrong for this comparison, and measurably so.  A
    uniform end traction cannot reproduce the thick wall's ``sigma_zz(r)``,
    so it raises a self-equilibrated end disturbance; the end bulges, and
    because the traction then acts on a larger deformed annulus the
    *resultant* grows with it.  At ``n_r = 8`` the end annulus came out 0.32
    per cent large, the wall carried 41.999 mN instead of 41.866, and
    ``lam_z`` -- which answers an end load about one and a half for one --
    sat 0.39 per cent high.  Lengthening the segment does not help: the bulge
    is local but the force error it causes is a resultant and does not decay.
    A dead load carries what it is given however the end deforms.

    Note that FEBio's ``linear`` flag is not this fix.  It integrates the
    pressure over the *reference* surface, which here is the AIM iterate, and
    that annulus is larger than the imaged one by ``1/(G_theta G_r)`` -- a
    factor of about 1.6, not a correction of a third of a per cent.

    ``planar``, the default since 2026-12-18, is ``nodal`` with the loaded
    end kept plane: every end node
    moves axially with one leader node, through exact linear constraints,
    and the whole end force acts on the leader (FEBio drops a nodal load on
    a constrained dof).  Radial and circumferential motion stay free.  This
    is the plane-sections condition of the thin- and thick-wall solutions,
    so the FE state no longer varies along the axis.  With the free end the
    dead forces cannot match the thick wall's ``sigma_zz(r)`` either, and
    the end disturbance they cause reaches the symmetry plane on Latorre's
    cylinder (``lam_theta`` off by 2e-2 at the end, 4e-3 at mid-length,
    1e-4 at ``z = 0``).  Under every family at ``sigma_h`` that free edge is
    also where the G&R test finds a second, wrinkled equilibrium, and it
    slows the AIM about 3x per iterate (docs/cylinder_vs_heart.md).
    """
    if end_load not in ("nodal", "pressure", "planar"):
        raise ValueError(f"end_load must be 'nodal', 'pressure' or "
                         f"'planar', not {end_load!r}")
    surfaces, pressures, nodal, ties = {}, (), None, ()
    if axial_stress:
        if end_load == "pressure":
            surfaces = {"end": cylinder_top_facets(mesh)}
            pressures = (("end", -float(axial_stress)),)
        else:
            nodal = end_nodal_forces(mesh, axial_stress)
    if end_load == "planar":
        z = np.asarray(mesh.nodes)[:, 2]
        end = np.flatnonzero(np.isclose(z, z.max(), rtol=0.0, atol=1e-9))
        leader = int(end[0])
        ties = tuple((int(i), leader, 2) for i in end[1:])
        if nodal is not None:
            followers = end[1:]
            nodal[leader, 2] += nodal[followers, 2].sum()
            nodal[followers, 2] = 0.0
    return FEModel(
        nodes=mesh.nodes, elements=mesh.hexes, facets=mesh.inner_facets,
        elem_type="hex8", facet_type="quad4",
        nodesets={"fix_x": mesh.fix_x, "fix_y": mesh.fix_y, "fix_z": mesh.fix_z},
        bcs=(("bcx", "fix_x", (1, 0, 0)),
             ("bcy", "fix_y", (0, 1, 0)),
             ("bcz", "fix_z", (0, 0, 1))),
        surfaces=surfaces, pressures=pressures, nodal_loads=nodal,
        ties=ties,
    )


def wall_model(mesh, k_outer: float = 0.0,
               k_outer_tangential: float = 0.0) -> FEModel:
    """A vessel wall extruded from a lumen surface: wedges, clamped rings.

    ``k_outer`` adds external tissue support on the adventitia as a Robin
    boundary condition, ``t = -k u`` along the surface normal -- the same
    device the heart uses for the pericardium, and what Moireau et al. and
    Baumler et al. use on the outer aortic wall.  Their values, converted to
    kPa/mm: Moireau et al. (2012) 0.01 opposite the spine, 0.1 in its
    vicinity and 100 against it (1e3/1e4/1e7 dyn/cm3, cgs, Tables 3 and 4);
    Baumler et al. (2020) a uniform 10 (1e7 N/m3).  Without it the only thing
    holding the wall is the clamp at each opening, so a long unsupported
    span such as the descending aorta is free in its soft bending modes.

    Zero, the default, is the traction-free adventitia the manuscript uses,
    so existing results are unchanged unless support is asked for.
    """
    surfaces, robin = {}, ()
    if k_outer:
        surfaces = {"adventitia": mesh.outer_facets}
        robin = (("tissue", "adventitia", float(k_outer),
                  float(k_outer_tangential)),)
    return FEModel(
        nodes=mesh.nodes, elements=mesh.wedges, facets=mesh.lumen_facets,
        elem_type="penta6", facet_type="tri3",
        nodesets={"rings": mesh.ring_nodes},
        bcs=(("clamp", "rings", (1, 1, 1)),),
        surfaces=surfaces, robin=robin,
    )


_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_FEBIO = _ROOT / "external/FEBio/cbuild/bin/febio4"
_PLUGIN = _ROOT / "febio_plugin/prestress_cmm.dylib"
_PLUGIN_SO = _ROOT / "febio_plugin/prestress_cmm.so"


def febio_executable() -> str:
    """Locate the FEBio executable (``FEBIO_EXE`` overrides)."""
    exe = os.environ.get("FEBIO_EXE")
    if exe:
        return exe
    if _DEFAULT_FEBIO.is_file():
        return str(_DEFAULT_FEBIO)
    found = shutil.which("febio4") or shutil.which("febio3")
    if found:
        return found
    raise FileNotFoundError(
        "FEBio not found; build it under external/FEBio or set FEBIO_EXE"
    )


def plugin_path() -> str:
    """Locate the compiled ``prestress_cmm`` plugin (``FEBIO_PLUGIN`` overrides)."""
    p = os.environ.get("FEBIO_PLUGIN")
    if p:
        return p
    # Prefer this platform's extension.  Taking whichever file happens to
    # exist picks up a macOS .dylib rsynced onto a Linux cluster, and FEBio
    # then fails with nothing but "Starting without configuration file".
    native, other = ((_PLUGIN, _PLUGIN_SO) if sys.platform == "darwin"
                     else (_PLUGIN_SO, _PLUGIN))
    if native.is_file():
        return str(native)
    if other.is_file():
        raise FileNotFoundError(
            f"found {other.name}, which is not loadable on "
            f"{sys.platform}; run febio_plugin/build.sh here to build "
            f"{native.name}"
        )
    raise FileNotFoundError(
        "prestress_cmm plugin not found; run febio_plugin/build.sh"
    )


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------
_SOLVER = """\
    <solver>
      <symmetric_stiffness>0</symmetric_stiffness>
      <dtol>0</dtol>
      <etol>{etol}</etol>
      <rtol>{rtol}</rtol>
      <lstol>0.9</lstol>
      <min_residual>{min_residual}</min_residual>
      <max_refs>{max_refs}</max_refs>
      <qn_method type="BFGS">
        <max_ups>{max_ups}</max_ups>
      </qn_method>
      <reform_each_time_step>1</reform_each_time_step>
      <diverge_reform>1</diverge_reform>
    </solver>
"""


def _fmt_nodes(nodes):
    return "\n".join(
        f'      <node id="{i + 1}">{x:.16e},{y:.16e},{z:.16e}</node>'
        for i, (x, y, z) in enumerate(nodes)
    )


def _fmt_elems(elems):
    return "\n".join(
        f'      <elem id="{i + 1}">' + ",".join(str(n + 1) for n in e) + "</elem>"
        for i, e in enumerate(elems)
    )


def _fmt_facets(facets, kind):
    return "\n".join(
        f'      <{kind} id="{i + 1}">' + ",".join(str(n + 1) for n in f)
        + f"</{kind}>"
        for i, f in enumerate(facets)
    )


def _fmt_nodeset(ids):
    return "      " + ",".join(str(i) for i in np.unique(ids) + 1)


def _fmt_nodesets(sets: dict) -> str:
    return "\n".join(
        f'    <NodeSet name="{name}">\n{_fmt_nodeset(ids)}\n    </NodeSet>'
        for name, ids in sets.items()
    )


def _fmt_bcs(bcs, ties=()) -> str:
    out = [
        f'    <bc name="{name}" type="zero displacement" node_set="{nset}">\n'
        f"      <x_dof>{x}</x_dof><y_dof>{y}</y_dof><z_dof>{z}</z_dof>\n"
        "    </bc>"
        for name, nset, (x, y, z) in bcs
    ]
    # FEBio 4: <node>/<dof> is the eliminated dof, set to the sum of
    # value * child dof.
    out += [
        f'    <bc name="tie{f + 1}" type="linear constraint">\n'
        f"      <node>{f + 1}</node>\n"
        f"      <dof>{'xyz'[a]}</dof>\n"
        f"      <child_dof><node>{lead + 1}</node><dof>{'xyz'[a]}</dof>"
        "<value>1</value></child_dof>\n"
        "    </bc>"
        for f, lead, a in ties
    ]
    return "\n".join(out)


def _fmt_node_map(name: str, values: np.ndarray) -> str:
    """Per-node vec3d map, ``values`` of shape (n_node, 3)."""
    rows = "\n".join(
        f'      <node lid="{i + 1}">' + ",".join(f"{v:.17g}" for v in row) + "</node>"
        for i, row in enumerate(values)
    )
    return (
        f'    <NodeData name="{name}" data_type="vec3" node_set="all">\n'
        f"{rows}\n    </NodeData>"
    )


def _fmt_all_nodeset(model: FEModel) -> str:
    """The node set every ``_fmt_node_map`` block is written against.

    ``NodeData`` carries a ``node_set`` attribute and FEBio rejects the file
    outright if that set was never declared, so a writer that emits a nodal
    map has to emit this too.
    """
    return ('    <NodeSet name="all">\n      '
            + ",".join(str(i + 1) for i in range(model.n_node))
            + "\n    </NodeSet>\n")


def _fmt_mp_map(name: str, values: np.ndarray) -> str:
    """Per-integration-point scalar map, ``values`` of shape (n_elem, n_gp)."""
    rows = "\n".join(
        f'      <e lid="{i + 1}">' + ",".join(f"{v:.17g}" for v in row) + "</e>"
        for i, row in enumerate(values)
    )
    return (
        f'    <ElementData name="{name}" data_type="scalar" '
        f'format="MAT_POINTS" elem_set="wall">\n{rows}\n    </ElementData>'
    )


def _gp_directions(model: FEModel, dirs: np.ndarray) -> np.ndarray:
    """A nodal direction field at the integration points, renormalised.

    The same interpolation :func:`prestress.kinematics.fiber_stress_tensors`
    does, carried out here so that the material is handed the directions
    rather than the nodal field.  FEBio's own evaluation of a ``NodeData``
    vec3 map at an integration point is not this interpolation: on the
    axisymmetric cylinder it breaks the symmetry, and the mixture then rests
    2e-3 mm off the imaged geometry with a hoop component that has nowhere
    physical to come from.
    """
    from .elements import element_for

    d = np.asarray(dirs, dtype=float)
    if d.ndim == 3:
        # already at the integration points, e.g. an analytic generator a
        # nodal field could only approximate
        m = d
    else:
        N = element_for(model.elem_type).values()
        m = np.einsum("gn,eni->egi", N, d[model.elements])
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


#: must match MBE_MAX_FAMILIES in febio_plugin/FEPrestressMBE.h
MBE_MAX_FAMILIES = 6


# ---------------------------------------------------------------------------
# model writers
# ---------------------------------------------------------------------------
def _fmt_surfaces(model: FEModel) -> str:
    """The named surfaces beyond the primary pressurised one."""
    return "".join(
        f'    <Surface name="{name}">\n'
        + _fmt_facets(facets, model.facet_type) + "\n"
        + "    </Surface>\n"
        for name, facets in model.surfaces.items()
        if len(facets)            # FEBio fails initialisation on an empty surface
    )


def _fmt_pressures(model: FEModel) -> str:
    """Follower pressures on the extra surfaces, ramped by the same curve."""
    return "".join(
        f'    <surface_load name="p_{surf}" type="pressure" surface="{surf}">\n'
        f'      <pressure lc="1">{value:.16g}</pressure>\n'
        "      <linear>0</linear>\n"
        "      <symmetric_stiffness>0</symmetric_stiffness>\n"
        "    </surface_load>\n"
        for surf, value in model.pressures
        if len(model.surfaces.get(surf, ()))
    )


def _fmt_robin(model: FEModel) -> str:
    """Elastic support (FEBio ``Robin BC``, i.e. BACI's ROBIN SPRING DASHPOT).

    ``k_t = 0`` gives a spring that acts along the surface normal only, which
    is how the pericardial constraint of Pfaller et al. (2019) is posed;
    ``k_t = k_n`` is an isotropic spring to ground, used at the great vessels.
    """
    return "".join(
        f'    <surface_load name="{name}" type="Robin BC" surface="{surf}">\n'
        f'      <normal_stiffness lc="1">{kn:.16g}</normal_stiffness>\n'
        f'      <tangential_stiffness lc="1">{kt:.16g}</tangential_stiffness>\n'
        "    </surface_load>\n"
        for name, surf, kn, kt in model.robin
        if len(model.surfaces.get(surf, ()))
    )


def _assemble(
    path: Path,
    model: FEModel,
    coords: np.ndarray,
    material: str,
    pressure: float,
    control: str,
    load_points: str,
    meshdata: str = "",
    extra_nodesets: str = "",
    extra_loads: str = "",
    plot: bool = False,
    plot_vars: str = "",
    domain: str | None = None,
    domain_params: dict | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dom_tag = '<SolidDomain name="wall" mat="wall_material"'
    if domain:
        dom_tag += f' type="{domain}"'
    if domain_params:
        dom_tag += ">\n" + "".join(
            f"      <{k}>{v}</{k}>\n" for k, v in domain_params.items()
        ) + "    </SolidDomain>"
    else:
        dom_tag += "/>"
    if model.nodal_loads is not None:
        meshdata = ((meshdata + "\n") if meshdata else "") + _fmt_node_map(
            "end_force", model.nodal_loads)
        # one declaration only: write_shim_feb may already have emitted it
        if '<NodeSet name="all">' not in extra_nodesets:
            extra_nodesets += _fmt_all_nodeset(model)
        extra_loads += (
            '    <nodal_load name="end_force" type="nodal_force" '
            'node_set="all">\n'
            '      <value lc="1" type="map">end_force</value>\n'
            "    </nodal_load>\n"
        )
    plotfile = (
        f'    <plotfile type="vtk">\n{plot_vars}    </plotfile>\n' if plot else ""
    )
    meshdata_block = f"  <MeshData>\n{meshdata}\n  </MeshData>\n" if meshdata else ""

    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<febio_spec version="4.0">
  <Module type="solid"/>
  <Control>
{control}\
  </Control>
  <Material>
{material}\
  </Material>
  <Mesh>
    <Nodes name="vessel">
{_fmt_nodes(coords)}
    </Nodes>
    <Elements type="{model.elem_type}" name="wall">
{_fmt_elems(model.elements)}
    </Elements>
    <Surface name="lumen">
{_fmt_facets(model.facets, model.facet_type)}
    </Surface>
{_fmt_surfaces(model)}\
{_fmt_nodesets(model.nodesets)}
{extra_nodesets}\
  </Mesh>
  <MeshDomains>
    {dom_tag}
  </MeshDomains>
{meshdata_block}\
  <Boundary>
{_fmt_bcs(model.bcs, getattr(model, "ties", ()))}
  </Boundary>
  <Loads>
    <surface_load name="luminal_pressure" type="pressure" surface="lumen">
      <pressure lc="1">{pressure:.16g}</pressure>
      <linear>0</linear>
      <symmetric_stiffness>0</symmetric_stiffness>
    </surface_load>
{_fmt_pressures(model)}\
{_fmt_robin(model)}\
{extra_loads}\
  </Loads>
  <LoadData>
    <load_controller id="1" name="ramp" type="loadcurve">
      <interpolate>LINEAR</interpolate>
      <points>
{load_points}
      </points>
    </load_controller>
  </LoadData>
  <Output>
{plotfile}\
    <logfile>
      <node_data data="x;y;z" file="{path.stem}_pos.txt"/>
    </logfile>
  </Output>
</febio_spec>
"""
    path.write_text(xml)
    return path


def _as_model(mesh) -> FEModel:
    """Accept an FEModel, a CylinderMesh or a WallMesh."""
    if isinstance(mesh, FEModel):
        return mesh
    if hasattr(mesh, "hexes"):
        # no end load on this path; keep the end as free as it always was
        return cylinder_model(mesh, end_load="nodal")
    if hasattr(mesh, "wedges"):
        return wall_model(mesh)
    raise TypeError(f"cannot build an FEModel from {type(mesh).__name__}")


def write_elastin_feb(
    path, mesh, p: MaterialParams, pressure: float, coords=None,
    nodal_forces: np.ndarray | None = None,
    n_steps: int = 5, etol: float = 1e-16, rtol: float = 1e-16,
    min_residual: float = 1e-16, max_refs: int = 200, plot: bool = False,
    auto_step: bool = False, max_ups: int = 0, opt_iter: int = 10,
) -> Path:
    """Elastin-only model used inside the AIM (FEBio's built-in Mooney-Rivlin).

    ``nodal_forces`` optionally adds the (n_node, 3) force vector that
    represents the embedded fibre stress exactly, see
    ``kinematics.fiber_nodal_forces``.  The solver is still a black box: it
    only ever sees an isotropic material, a pressure and nodal loads.

    ``max_ups`` is the number of BFGS updates between stiffness reformations.
    Zero is full Newton, which is what the cylinder uses: it is small enough
    that a reformation is nearly free and the quadratic convergence is worth
    having.  On a 100k-dof wall a reformation dominates the cost, so BFGS
    updates pay for themselves.  ``opt_iter`` is the iteration count the auto
    stepper aims at; set it below what the problem actually needs and the
    stepper keeps halving ``dt`` for a solve that was converging perfectly
    well.

    ``auto_step`` turns on FEBio's auto time stepper.  A structured cylinder
    reaches the in vivo state in five equal load steps, but a patient-specific
    wall does not: branch junctions pass through configurations that a fixed
    40 % load increment cannot resolve, and the step fails with negative
    jacobians.  Sub-stepping changes only the path, not the converged state,
    so it costs nothing but time.
    """
    path = Path(path)
    model = _as_model(mesh)
    control = (
        "    <analysis>STATIC</analysis>\n"
        f"    <time_steps>{n_steps}</time_steps>\n"
        f"    <step_size>{1.0 / n_steps}</step_size>\n"
        "    <plot_level>PLOT_MAJOR_ITRS</plot_level>\n"
        "    <output_level>OUTPUT_FINAL</output_level>\n"
        + (
            '    <time_stepper type="default">\n'
            f"      <dtmin>{1.0 / n_steps * 1e-4:.12g}</dtmin>\n"
            f"      <dtmax>{1.0 / n_steps:.12g}</dtmax>\n"
            "      <max_retries>15</max_retries>\n"
            f"      <opt_iter>{opt_iter}</opt_iter>\n"
            "    </time_stepper>\n"
            if auto_step else ""
        )
        + _SOLVER.format(etol=etol, rtol=rtol, min_residual=min_residual,
                         max_refs=max_refs, max_ups=max_ups)
    )
    material = (
        '    <material id="1" name="wall_material" type="Mooney-Rivlin">\n'
        "      <density>1.0</density>\n"
        f"      <c1>{p.phi_e * p.c_e:.12g}</c1>\n"
        f"      <c2>{p.mr_c2:.12g}</c2>\n"
        f"      <k>{p.K:.12g}</k>\n"
        "    </material>\n"
    )
    nodesets, loads = "", ""
    if nodal_forces is not None:
        nodesets = _fmt_all_nodeset(model)
        loads = (
            '    <nodal_load name="fiber_forces" type="nodal_force" '
            'node_set="all">\n'
            '      <value lc="1" type="map">fiber_force</value>\n'
            "    </nodal_load>\n"
        )
    meshdata = _fmt_node_map("fiber_force", nodal_forces) if nodal_forces is not None else ""
    return _assemble(
        path, model, model.nodes if coords is None else coords, material, pressure,
        control, "        <point>0,0</point>\n        <point>1,1</point>",
        meshdata=meshdata,
        extra_nodesets=nodesets, extra_loads=loads,
        plot=plot, plot_vars='      <var type="displacement"/>\n'
                             '      <var type="stress"/>\n',
    )


def _full_tangent_domain(model, on: bool) -> dict:
    """The domain that assembles prestress_mbe's tangent unsymmetrised.

    Hexahedra and wedges get FEBio's three-field domain by default, and the
    plugin's ``prestress-mbe-solid`` is that domain with the material part of
    the stiffness taken from the full tangent.  Tetrahedra get FEBio's plain
    ``elastic-solid`` domain, whose ``secant_tangent`` switch already does the
    same: a forward-difference tangent of the whole stress, unsymmetrised.
    Either way the formulation each element type had stays what it was.
    """
    if not on:
        return {}
    if str(model.elem_type).startswith(("hex", "penta")):
        return dict(domain="prestress-mbe-solid")
    return dict(domain_params={"secant_tangent": 1})


def write_mbe_feb(
    path, mesh, p: MaterialParams, pressure: float, coords,
    J_ref: np.ndarray, lam_o, fibers,
    families=None,
    growth: bool = True,
    mass_balance: bool = True,
    n_steps: int = 10,
    etol: float = 1e-8, rtol: float = 1e-6, min_residual: float = 1e-10,
    max_refs: int = 200, max_ups: int = 0, opt_iter: int = 30,
    adaptive: bool = True, plot: bool = False,
    auto_step: bool | None = None,
    start_at: np.ndarray | None = None, hold_steps: int = 4,
    release_forces: np.ndarray | None = None, release_steps: int = 10,
    hold_only: bool = False, release_min_residual: float | None = None,
    full_tangent: bool = False,
) -> Path:
    """Constrained mixture for all three geometries (``prestress_mbe``).

    ``full_tangent`` puts the wall in the plugin's ``prestress-mbe-solid``
    domain, which assembles the material tangent unsymmetrised.  FEBio's own
    three-field domain keeps only its symmetric part, which is the whole of
    it wherever the stress has a potential but not for families at sigma_h
    whose mass follows the volume (``growth`` with ``mass_balance``); there
    Newton converges linearly, and on Latorre's cylinder not at all.  The
    stress, and so the converged state, is the same either way.

    ``start_at`` replaces the pressure ramp by two steps.  The first ramps
    the load while every node is carried to ``start_at`` by a prescribed
    displacement; the second removes those displacements at full load, so
    the solve starts from ``start_at`` and Newton settles on the nearest
    equilibrium.  A ramp can only follow the loading path, and when the
    state sought lies past a limit load -- Latorre's vessel with every
    family held at sigma_h -- the ramp ends somewhere else.  Where the ramp
    does reach that state, both starts give the same answer.

    Letting go at once takes one Newton step from ``start_at``, which
    overshoots when the start is far from equilibrium.  ``release_forces``
    lets go gradually instead: the nodal forces that held the nodes (read
    from a ``hold_only`` run, which stops after the first step and logs the
    reactions) are applied when the prescribed displacements go and fade to
    zero over ``release_steps``, so the solve follows the equilibrium path.

    ``max_ups`` is 0, full Newton: the true tangent is rebuilt every
    iteration rather than BFGS running on secant updates.  It was 10,
    which made this the only writer here not already using full Newton,
    and measurement says the 10 was costing us on every axis -- five to
    six times slower on solves that pass, and refusing solves that full
    Newton carries to the end of the load ramp.  :func:`run_febio`
    carries the table.  Pass ``max_ups=10`` to reproduce a run made
    before this changed, which includes the manuscript's figures.

    One monotone pressure ramp on ``coords``, the AIM iterate.  ``growth``
    picks which mixture: off, every family is carried constitutively and the
    solve rests at the equilibrated state; on, every family sits at its
    deposition stretch carrying sigma_h, which is mechanobiological
    equilibrium, and ``mass_balance`` then decides whether mass may follow the
    volume change.  The distance between the two ``growth`` runs is how much a
    G&R simulation started from ``coords`` would grow.

    ``J_ref`` is ``det(F_o)`` and ``lam_o`` a sequence of ``|F_o M_f|``, both
    of shape ``(n_elem, n_gp)``, where ``F_o`` maps the AIM iterate onto the
    imaged geometry.  They are what tells the material where the homeostatic
    state sits; :func:`prestress.growth.mbe_reference_maps` builds them.

    ``families`` is a sequence of dicts with keys ``c2``, ``lam_dep``, ``phi``
    and either ``c1`` or ``sigma_h``; without it one family is taken from
    ``p``.  The mass fractions have to close with ``phi_e``, because a mixture
    that is not space-filling grows however good the prestress is.
    """
    path = Path(path)
    model = _as_model(mesh)
    # write_elastin_feb calls this auto_step, and the ladder scripts build one
    # feb_kw for whichever writer they end up using
    if auto_step is not None:
        adaptive = auto_step
    if families is None:
        families = [dict(c1=p.c1, c2=p.c2, lam_dep=p.lam_dep,
                         phi=p.phi_per_family)
                    for _ in range(p.n_families)]
    n_fam = len(families)
    if not 1 <= n_fam <= MBE_MAX_FAMILIES:
        raise ValueError(f"prestress_mbe carries 1 to {MBE_MAX_FAMILIES} "
                         f"families, got {n_fam}")
    if len(fibers) != n_fam or len(lam_o) != n_fam:
        raise ValueError(
            f"{n_fam} families but {len(fibers)} direction fields and "
            f"{len(lam_o)} lam_o maps")
    phi_c = sum(f["phi"] for f in families)
    if abs(p.phi_e + phi_c - 1.0) > 1e-8:
        raise ValueError(
            f"phi_e {p.phi_e:g} + sum(phi_f) {phi_c:g} = {p.phi_e + phi_c:g}, "
            "not 1; the constituents would not be space-filling")

    # A family may give its homeostatic stress directly instead of a Fung
    # c1.  The heart's constituents come from Gebauer et al. (2023, Table 1)
    # as stresses, not as our fibre law, so c1 is chosen to make the law pass
    # through (lam_dep, sigma_h); with growth on the law is never evaluated.
    families = [dict(f) for f in families]
    for f in families:
        if f.get("sigma_h") is None:
            continue
        G, c2 = f["lam_dep"], f["c2"]
        i4 = G * G
        if i4 <= 1.0:
            raise ValueError("a family given sigma_h needs lam_dep > 1")
        denom = f["phi"] * i4 * (i4 - 1.0) * np.exp(c2 * (i4 - 1.0) ** 2)
        f["c1"] = f["sigma_h"] / denom

    dt = 1.0 / n_steps
    stepper = (
        '    <time_stepper type="default">\n'
        f"      <dtmin>{dt * 1e-3:.12g}</dtmin>\n"
        f"      <dtmax>{dt:.12g}</dtmax>\n"
        "      <max_retries>6</max_retries>\n"
        f"      <opt_iter>{opt_iter}</opt_iter>\n"
        "      <aggressiveness>0</aggressiveness>\n"
        "    </time_stepper>\n"
        if adaptive else ""
    )
    control = (
        "    <analysis>STATIC</analysis>\n"
        f"    <time_steps>{n_steps}</time_steps>\n"
        f"    <step_size>{dt:.12g}</step_size>\n"
        "    <plot_level>PLOT_MAJOR_ITRS</plot_level>\n"
        "    <output_level>OUTPUT_MAJOR_ITRS</output_level>\n"
        + stepper
        + _SOLVER.format(etol=etol, rtol=rtol, min_residual=min_residual,
                         max_refs=max_refs, max_ups=max_ups)
    )

    def _pad(key, default):
        vals = [f.get(key, default) for f in families]
        return ",".join(f"{v:.12g}"
                        for v in vals + [default] * (MBE_MAX_FAMILIES - n_fam))

    material = (
        '    <material id="1" name="wall_material" type="prestress_mbe">\n'
        "      <density>1.0</density>\n"
        f"      <c_e>{p.c_e:.12g}</c_e>\n"
        f"      <phi_e>{p.phi_e:.12g}</phi_e>\n"
        f"      <mr_c2>{p.mr_c2:.12g}</mr_c2>\n"
        f"      <k>{p.K:.12g}</k>\n"
        f"      <n_families>{n_fam}</n_families>\n"
        f"      <c1>{_pad('c1', 1.0)}</c1>\n"
        f"      <c2>{_pad('c2', 1.0)}</c2>\n"
        f"      <lam_dep>{_pad('lam_dep', 1.0)}</lam_dep>\n"
        f"      <phi_f>{_pad('phi', 0.0)}</phi_f>\n"
        '      <J_ref type="map">J_ref</J_ref>\n'
        + "".join(f'      <lam_o{i + 1} type="map">lam_o{i + 1}</lam_o{i + 1}>\n'
                  for i in range(n_fam))
        + "".join(f'      <fiber{i + 1}_{a} type="map">fiber{i + 1}_{a}'
                  f'</fiber{i + 1}_{a}>\n'
                  for i in range(n_fam) for a in "xyz")
        + f"      <growth>{1 if growth else 0}</growth>\n"
        + f"      <mass_balance>{1 if mass_balance else 0}</mass_balance>\n"
        # the fibres come up with the pressure, as the nodal-force
        # route's loads do: both ride load curve 1
        + '      <scale lc="1">1.0</scale>\n'
        + "    </material>\n"
    )

    blocks = [_fmt_mp_map("J_ref", J_ref)]
    for i, (lo, fb) in enumerate(zip(lam_o, fibers), start=1):
        blocks.append(_fmt_mp_map(f"lam_o{i}", lo))
        m = _gp_directions(model, fb)
        for a, comp in enumerate("xyz"):
            blocks.append(_fmt_mp_map(f"fiber{i}_{comp}", m[:, :, a]))

    curve = "        <point>0,0</point>\n        <point>1,1</point>"
    if start_at is not None:
        # the load stays at full value through the second step
        curve += "\n        <point>2,1</point>"
    out = _assemble(
        path, model, coords, material, pressure, control, curve,
        meshdata="\n".join(blocks),
        plot=plot,
        plot_vars='      <var type="displacement"/>\n'
                  '      <var type="stress"/>\n'
                  '      <var type="relative volume"/>\n'
                  '      <var type="velocity"/>\n',
        **_full_tangent_domain(model, full_tangent),
    )
    if start_at is None:
        return out
    hold = max(int(hold_steps), 1)
    solver = _SOLVER.format(etol=etol, rtol=rtol, min_residual=min_residual,
                            max_refs=max_refs, max_ups=max_ups)
    c_hold = ("        <analysis>STATIC</analysis>\n"
              f"        <time_steps>{hold}</time_steps>\n"
              f"        <step_size>{1.0 / hold:.12g}</step_size>\n"
              "        <plot_level>PLOT_MAJOR_ITRS</plot_level>\n"
              "        <output_level>OUTPUT_MAJOR_ITRS</output_level>\n"
              + _indent(solver, 4))
    # A release starts close to equilibrium, from a residual many orders
    # below a load step's, and FEBio measures rtol against it.  On the aorta
    # the residual then stops at round-off (1e-11) far above rtol * that
    # start, and the step never converges; an absolute floor of its own
    # lets it accept round-off without loosening the load steps.
    if release_min_residual is not None:
        solver_free = _SOLVER.format(etol=etol, rtol=rtol,
                                     min_residual=release_min_residual,
                                     max_refs=max_refs, max_ups=max_ups)
    else:
        solver_free = solver
    n_rel = 1 if release_forces is None else max(int(release_steps), 1)
    c_free = ("        <analysis>STATIC</analysis>\n"
              f"        <time_steps>{n_rel}</time_steps>\n"
              f"        <step_size>{1.0 / n_rel:.12g}</step_size>\n"
              "        <plot_level>PLOT_MAJOR_ITRS</plot_level>\n"
              "        <output_level>OUTPUT_MAJOR_ITRS</output_level>\n"
              + (""
                 if release_forces is None else
                 '        <time_stepper type="default">\n'
                 f"          <dtmin>{1e-4 / n_rel:.12g}</dtmin>\n"
                 f"          <dtmax>{1.0 / n_rel:.12g}</dtmax>\n"
                 "          <max_retries>8</max_retries>\n"
                 f"          <opt_iter>{opt_iter}</opt_iter>\n"
                 "          <aggressiveness>0</aggressiveness>\n"
                 "        </time_stepper>\n")
              + _indent(solver_free, 4))
    _carry_to(out, model, np.asarray(coords, float),
              np.asarray(start_at, float), c_hold, c_free,
              release_forces=release_forces, hold_only=hold_only)
    return out


def holding_forces(react: np.ndarray, model) -> np.ndarray:
    """Nodal forces that replace the prescribed displacements of a hold.

    FEBio's reaction leaves the model's own nodal loads out, so they are
    taken off here; dofs the model itself fixes keep no force.  Neither
    does the node the hold leaves free (``_lone_node``): nothing holds it,
    yet FEBio logs a "reaction" there too (3.7e-2 on the 6-layer cylinder,
    which pushed that node 8.3e-6 mm off and made the release diverge).
    """
    R = -np.asarray(react, float)
    if getattr(model, "nodal_loads", None) is not None:
        R = R - model.nodal_loads
    for a, ids in enumerate(_fixed_dofs(model)):
        R[list(ids), a] = 0.0
    R[_lone_node(model, len(R))] = 0.0
    return R


def _lone_node(model, n_node: int) -> int:
    """The node a hold leaves unprescribed (see ``_carry_to``).

    FEBio needs one free equation, so one node finds its own equilibrium
    among held neighbours.  It is taken inside the wall, among the free
    nodes shared by the most elements, where no load acts on it.  The
    middle free node by number sat on the cylinder's pressurised lumen,
    and on that unstable sigma_h problem it was enough to change the
    answer: iterate 4's mass-balance release settled at 2.04e-2 mm from
    the image with it and at 9.63e-3 mm with an interior node, the value
    a start from the fixed-mass equilibrium also reaches.
    """
    pinned = set().union(*_fixed_dofs(model))
    free = [i for i in range(n_node) if i not in pinned]
    if not free:
        raise ValueError("every node is fixed; nothing to carry")
    count = np.bincount(np.asarray(model.elements).ravel(), minlength=n_node)
    most = max(count[i] for i in free)
    inner = [i for i in free if count[i] == most]
    return inner[len(inner) // 2]


def _indent(block: str, n: int) -> str:
    pad = " " * n
    return "".join(pad + ln if ln.strip() else ln
                   for ln in block.splitlines(keepends=True))


def _fixed_dofs(model) -> list[set[int]]:
    """0-based node ids whose x, y and z the model's own BCs constrain.

    Held fixed, or tied by a linear constraint.  A hold leaves both alone:
    a tied end is set by the dead load and its held neighbours, so it needs
    no holding force.
    """
    sets = (model.nodesets if isinstance(model.nodesets, dict)
            else dict(model.nodesets))
    fixed: list[set[int]] = [set(), set(), set()]
    for _, nset, dofs in model.bcs:
        ids = {int(i) for i in np.asarray(sets[nset]).ravel()}
        for a in range(3):
            if dofs[a]:
                fixed[a] |= ids
    for follower, leader, a in getattr(model, "ties", ()):
        fixed[a] |= {int(follower), int(leader)}
    return fixed


def _carry_to(path: Path, model, coords: np.ndarray, x_start: np.ndarray,
              c_hold: str, c_free: str, release_forces=None,
              hold_only: bool = False) -> None:
    """Turn a one-step ramp into: carry every node to ``x_start``, let go.

    One node is left unprescribed, because FEBio refuses a step with no
    equations: the middle one of the free nodes, by index.  Held on every
    side, it ends the first step where its neighbours put it.
    """
    import re

    text = path.read_text()
    m = re.search(r"  <Control>\n.*?  </Control>\n", text, re.S)
    if m is None:
        raise ValueError(f"{path}: no <Control> block to replace")
    text = text[:m.start()] + text[m.end():]

    fixed = _fixed_dofs(model)
    lone = _lone_node(model, len(coords))
    u = x_start - coords
    sets, maps, bcs = "", "", ""
    for a, n in enumerate("xyz"):
        ids = [i for i in range(len(coords)) if i not in fixed[a] and i != lone]
        sets += (f'    <NodeSet name="carry_{n}">\n      '
                 + ",".join(str(i + 1) for i in ids) + "\n    </NodeSet>\n")
        maps += (f'    <NodeData name="carry_{n}" data_type="scalar" '
                 f'node_set="carry_{n}">\n'
                 + "\n".join(f'      <node lid="{k + 1}">{u[i, a]:.17g}</node>'
                              for k, i in enumerate(ids))
                 + "\n    </NodeData>\n")
        bcs += (f'        <bc name="carry_{n}" type="prescribed displacement" '
                f'node_set="carry_{n}">\n'
                f"          <dof>{n}</dof>\n"
                f'          <value lc="2" type="map">carry_{n}</value>\n'
                "          <relative>0</relative>\n"
                "        </bc>\n")
    for tag, add in (("  </Mesh>\n", sets), ("  </MeshData>\n", maps)):
        if text.count(tag) != 1:
            raise ValueError(f"{path}: expected one {tag.strip()}")
        text = text.replace(tag, add + tag)
    text = text.replace(
        "  </LoadData>",
        '    <load_controller id="2" name="carry" type="loadcurve">\n'
        "      <interpolate>LINEAR</interpolate>\n"
        "      <points>\n        <point>0,0</point>\n        <point>1,1</point>\n"
        "        <point>2,1</point>\n      </points>\n"
        "    </load_controller>\n  </LoadData>", 1)
    if release_forces is not None:
        F = np.asarray(release_forces, float)
        # a set of its own: "all" exists only where the model has nodal loads
        text = text.replace(
            "  </Mesh>\n",
            '    <NodeSet name="hold_all">\n      '
            + ",".join(str(i + 1) for i in range(len(F)))
            + "\n    </NodeSet>\n  </Mesh>\n", 1)
        text = text.replace(
            "  </MeshData>\n",
            '    <NodeData name="hold_force" data_type="vec3" '
            'node_set="hold_all">\n'
            + "\n".join(f'      <node lid="{i + 1}">{v[0]:.17g},{v[1]:.17g},'
                         f"{v[2]:.17g}</node>" for i, v in enumerate(F))
            + "\n    </NodeData>\n  </MeshData>\n", 1)
        text = text.replace(
            "  </Loads>",
            '    <nodal_load name="hold_force" type="nodal_force" '
            'node_set="hold_all">\n'
            '      <value lc="3" type="map">hold_force</value>\n'
            "    </nodal_load>\n  </Loads>", 1)
        text = text.replace(
            "  </LoadData>",
            '    <load_controller id="3" name="fade" type="loadcurve">\n'
            "      <interpolate>LINEAR</interpolate>\n"
            "      <points>\n        <point>0,0</point>\n"
            "        <point>1,1</point>\n        <point>2,0</point>\n"
            "      </points>\n    </load_controller>\n  </LoadData>", 1)
    if hold_only:
        text = text.replace(
            "    </logfile>",
            f'      <node_data data="Rx;Ry;Rz" file="{path.stem}_react.txt"/>\n'
            "    </logfile>", 1)
    steps = ("  <Step>\n"
             '    <step id="1" name="carry">\n'
             f"      <Control>\n{c_hold}      </Control>\n"
             f"      <Boundary>\n{bcs}      </Boundary>\n"
             "    </step>\n"
             + (""
                if hold_only else
                '    <step id="2" name="release">\n'
                f"      <Control>\n{c_free}      </Control>\n"
                "    </step>\n")
             + "  </Step>\n")
    if text.count("  <Output>") != 1:
        raise ValueError(f"{path}: expected one <Output>")
    text = text.replace("  <Output>", steps + "  <Output>")
    path.write_text(text)


def write_cmm_feb(
    path, mesh, p: MaterialParams, pressure: float, coords,
    lam_ref: np.ndarray | None = None,
    J_ref: np.ndarray | None = None,
    phi_c: float = 0.0,
    k_d: float = 0.0,
    K_sigma: float = 1.0,
    t_gr: float = 1.0,
    n_steps: int = 5,
    t_end: float = 1.0,
    gr_step: float | None = None,
    etol: float = 1e-16, rtol: float = 1e-16, min_residual: float = 1e-16,
    max_refs: int = 200, plot: bool = False, adaptive: bool = True,
    max_ups: int = 0, opt_iter: int = 8,
    fiber: np.ndarray | None = None,
) -> Path:
    """Constrained mixture model (plugin), optionally with growth & remodelling.

    ``fiber`` is an optional (n_node, 3) field of fibre directions in the
    reference configuration.  Without it the plugin uses a cylindrical fibre
    about the z axis, which is right for the idealised vessel and meaningless
    anywhere else.

    ``lam_ref`` and ``J_ref`` are (n_elem, n_gp) arrays of ``|G_e M|`` and
    ``det(G_e)`` at the integration points; they map the stress-free elastin
    mesh ``coords`` back onto the in vivo configuration.  The pressure is ramped
    over ``t in [0, t_gr]`` in ``n_steps`` and then held constant until
    ``t_end`` in steps of ``gr_step``.
    """
    path = Path(path)
    model = _as_model(mesh)
    dt = t_gr / n_steps if gr_step is None else gr_step
    n_total = int(round(max(t_gr, t_end) / dt))

    stepper = (
        '    <time_stepper type="default">\n'
        f"      <dtmin>{dt * 1e-3:.12g}</dtmin>\n"
        f"      <dtmax>{dt:.12g}</dtmax>\n"
        "      <max_retries>6</max_retries>\n"
        f"      <opt_iter>{opt_iter}</opt_iter>\n"
        "      <aggressiveness>0</aggressiveness>\n"
        "    </time_stepper>\n"
        if adaptive else ""
    )
    control = (
        "    <analysis>STATIC</analysis>\n"
        f"    <time_steps>{n_total}</time_steps>\n"
        f"    <step_size>{dt:.12g}</step_size>\n"
        "    <plot_level>PLOT_MAJOR_ITRS</plot_level>\n"
        "    <output_level>OUTPUT_MAJOR_ITRS</output_level>\n"
        + stepper
        + _SOLVER.format(etol=etol, rtol=rtol, min_residual=min_residual,
                         max_refs=max_refs, max_ups=max_ups)
    )
    material = (
        '    <material id="1" name="wall_material" type="prestress_cmm">\n'
        "      <density>1.0</density>\n"
        f"      <c_e>{p.c_e:.12g}</c_e>\n"
        f"      <k>{p.K:.12g}</k>\n"
        f"      <phi_e>{p.phi_e:.12g}</phi_e>\n"
        f"      <c1>{p.c1:.12g}</c1>\n"
        f"      <c2>{p.c2:.12g}</c2>\n"
        f"      <lam_dep>{p.lam_dep:.12g}</lam_dep>\n"
        f"      <phi_c>{phi_c:.12g}</phi_c>\n"
        f"      <k_d>{k_d:.12g}</k_d>\n"
        f"      <K_sigma>{K_sigma:.12g}</K_sigma>\n"
        f"      <t_gr>{t_gr:.12g}</t_gr>\n"
        + ('      <lam_ref type="map">lam_ref</lam_ref>\n' if lam_ref is not None else "")
        + ('      <J_ref type="map">J_ref</J_ref>\n' if J_ref is not None else "")
        + ('      <fiber type="map">fiber_dir</fiber>\n' if fiber is not None else
           '      <fiber type="cylindrical">\n'
           "        <center>0,0,0</center>\n"
           "        <axis>0,0,1</axis>\n"
           "        <vector>0,1,0</vector>\n"
           "      </fiber>\n")
        + "    </material>\n"
    )
    blocks = []
    if fiber is not None:
        # FEBio cannot read a vec3 map at an integration point: a NodeData map
        # evaluated there indexes the nodal array by the Gauss point number,
        # so every element would silently get the directions stored at nodes
        # 1..ngauss.  prestress_mbe carries its directions as three scalar
        # MAT_POINTS maps for this reason; this material has only the
        # <fiber> generator, so an arbitrary field cannot be handed to it.
        raise NotImplementedError(
            "prestress_cmm takes its fibre direction from the <fiber> "
            "generator; pass fiber=None and use prestress_mbe for an "
            "arbitrary direction field")
    if lam_ref is not None:
        blocks.append(_fmt_mp_map("lam_ref", lam_ref))
    if J_ref is not None:
        blocks.append(_fmt_mp_map("J_ref", J_ref))

    nodesets = _fmt_all_nodeset(model) if fiber is not None else ""
    pts = [f"        <point>0,0</point>", f"        <point>{t_gr:.12g},1</point>"]
    if t_end > t_gr:
        pts.append(f"        <point>{t_end:.12g},1</point>")
    return _assemble(
        path, model, coords, material, pressure, control, "\n".join(pts),
        meshdata="\n".join(blocks), extra_nodesets=nodesets,
        plot=plot,
        plot_vars='      <var type="displacement"/>\n'
                  '      <var type="stress"/>\n'
                  '      <var type="relative volume"/>\n'
                  '      <var type="velocity"/>\n',
    )


# ---------------------------------------------------------------------------
# run / read
# ---------------------------------------------------------------------------
def run_febio(feb, quiet: bool = True, timeout: float = 7200,
              plugin: bool = False) -> Path:
    """Run FEBio on ``feb``; raise if the solver does not terminate normally.

    MEASURED, and not yet acted on.  Two things about this call are worth
    knowing before trusting a refusal, both from re-running inputs the
    archive had already refused.

    ``max_ups``, the BFGS secant updates taken before the true tangent is
    rebuilt, is the single biggest lever we have found, and it points the
    opposite way to intuition.  Setting it to 0 -- full Newton -- is both
    more robust and much faster:

        input                 control    max_ups 0
        jfnk/aim_001          25.2 s       4.5 s     both pass
        jfnk/aim_024          26.9 s       5.0 s     both pass
        jfnk/aim_036          30.5 s       5.4 s     both pass
        rec3/aim_012          fail         PASS      t 0.165 -> 1.0
        recover/aim_009       fail         fail      t 0.126 -> 0.948
        rec2/aim_009          fail         fail      t 0.167 -> 0.989

    Five to six times faster on solves that already pass, one refusal
    converted outright, and the other two carried from a sixth of the
    load ramp to within a few per cent of the end.  ``lstol`` does
    nothing at all: 0.9, 0.5 and 0.2 fail at the same load to three
    digits.

    Confirmed end to end on the 3D mouse aorta, depth-8 Anderson at
    beta -0.07, the best baseline we have:

                          final        min    last-10   backtracks   time
        BFGS            2.451e-04  1.956e-04  2.499e-04      1      ~13 min
        full Newton     2.243e-04  2.189e-04  2.409e-04      0        2 min

    Six times faster, no refused solves, and the residual essentially
    unchanged -- which is the right outcome rather than a letdown.  The
    ~2e-4 mm band is set by the conditioning of dS/dX, measured in
    scripts/robust_methods.py, so no inner-solver setting should move
    it.  Full Newton reaches the same floor far faster and without
    refusals; it does not raise the floor and nothing here claims to.

    ``write_mbe_feb`` now defaults to ``max_ups=0`` on the strength of
    this; pass 10 to reproduce a run made before that changed.

    FEBio is also not deterministic, which bears on how much any single
    refusal means.  ``output/mouse_dta_recover/aim/aim_008`` terminated
    normally on 10 December and, from a byte-identical file with the same
    binary and the same plugin, fails on every one of ten repeats now --
    and those repeats stop at loads from t = 0.131 to t = 0.279, so they
    are not even failing the same way.  Pinning threads does not fix it:
    at ``OMP_NUM_THREADS=1`` four repeats gave t = 0.13334, 0.13334,
    0.131688 and 1 -- the last one passed.  So the same file sometimes
    solves and sometimes does not, and the thread count is not the
    source.

    That has a cheap consequence worth taking: retrying a refused solve
    unchanged is a real strategy, not a superstition, and it is the one
    response to a refusal that matches what a refusal actually is.  The
    AIM's backtracking assumes a refusal means the configuration was too
    bold and halves the step; on this evidence it is mostly responding to
    noise.  Treat a lone refusal as weak evidence, and never as a
    property of the configuration.
    """
    feb = Path(feb)
    cmd = [febio_executable(), "-i", feb.name, "-nosplash"]
    if plugin:
        cmd += ["-import", plugin_path()]
    if quiet:
        cmd.append("-silent")
    res = subprocess.run(cmd, cwd=feb.parent, capture_output=True, text=True,
                         timeout=timeout)
    log = feb.with_suffix(".log")
    text = log.read_text() if log.is_file() else res.stdout
    if "N O R M A L   T E R M I N A T I O N" not in text:
        tail = "\n".join((text + "\n" + res.stdout).strip().splitlines()[-30:])
        raise RuntimeError(f"FEBio failed for {feb}:\n{tail}")
    return log


_STEP_RE = re.compile(r"^\*Step\s*=\s*(\d+)", re.M)


def read_node_log(path, n_node: int, n_col: int = 3, step: int = -1) -> np.ndarray:
    """Read one data block of a FEBio ``node_data`` log file -> (n_node, n_col)."""
    text = _read_log(path)
    blocks = _STEP_RE.split(text)[1:]          # [idx0, body0, idx1, body1, ...]
    bodies = blocks[1::2]
    body = bodies[step]
    data = np.zeros((n_node, n_col))
    seen = 0
    for line in body.splitlines():
        parts = line.split()
        if len(parts) != n_col + 1 or line.startswith("*"):
            continue
        data[int(parts[0]) - 1] = [float(v) for v in parts[1:]]
        seen += 1
    if seen != n_node:
        raise RuntimeError(f"expected {n_node} nodes in {path}, found {seen}")
    return data


_TIME_RE = re.compile(r"^\*Time\s*=\s*(\S+)", re.M)


def _read_log(path, attempts: int = 6, wait: float = 10.0) -> str:
    """The text of a FEBio log, read again while it holds NUL bytes.

    On the cluster's NFS scratch a log FEBio has just written can read back
    as NUL bytes where its data should be, until the client sees the data.
    The heart's same-settings AIM died on this on 2026-12-18, at iteration 25
    of 60.  A log that still holds them after a minute is reported as an
    OSError, not as a failed solve, so that run_aim does not take it for a
    step to halve.
    """
    import time
    for _ in range(attempts):
        text = Path(path).read_text()
        if "\x00" not in text:
            return text
        time.sleep(wait)
    raise OSError(f"{path} still holds NUL bytes after {attempts} reads")


def read_node_log_all(path, n_node: int, n_col: int = 3):
    """Read every data block -> (n_step, n_node, n_col) and the solution times."""
    text = _read_log(path)
    parts = _STEP_RE.split(text)[1:]
    out, times = [], []
    for body in parts[1::2]:
        data = np.zeros((n_node, n_col))
        for line in body.splitlines():
            q = line.split()
            if len(q) != n_col + 1 or line.startswith("*"):
                continue
            data[int(q[0]) - 1] = [float(v) for v in q[1:]]
        out.append(data)
        m = _TIME_RE.search(body)
        times.append(float(m.group(1)) if m else np.nan)
    return np.array(out), np.array(times)
