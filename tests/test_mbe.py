#!/usr/bin/env python3
"""Verification of the ``prestress_mbe`` FEBio material.

Six checks, cheapest first, each isolating one thing the material has to get
right.  They all run on the idealised cylinder, which is small enough that the
whole file is a couple of minutes, and they need the plugin
(``febio_plugin/build.sh``) and FEBio on PATH or in ``FEBIO_EXE``.

    python tests/test_mbe.py [-k name]
"""

from __future__ import annotations

import dataclasses
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prestress import PRESETS, CylinderGeometry
from prestress.aim import make_solver, run_aim
from prestress.febio import _as_model, read_node_log, run_febio, write_mbe_feb
from prestress.growth import (equilibrated_forces_residual, mbe_reference_maps,
                              mbe_residual)
from prestress.kinematics import deformation_gradients
from prestress.material import fiber_cauchy_stress
from prestress.mesh import build_cylinder_mesh

# small enough to solve in seconds, fine enough that the answer is not a
# quadrature artefact
GEO = CylinderGeometry(n_theta=8, n_r=2, n_z=2)


def _cylinder():
    mesh = build_cylinder_mesh(GEO)
    return mesh, _as_model(mesh)


def _fiber_field(model, mat):
    """One circumferential family, as a nodal direction field."""
    x, y = model.nodes[:, 0], model.nodes[:, 1]
    r = np.hypot(x, y)
    r[r == 0.0] = 1.0
    f = np.column_stack([-y / r, x / r, np.zeros_like(r)])
    return [f] * mat.n_families


# ---------------------------------------------------------------------------
def test_elastin_only_reproduces_mooney_rivlin():
    """With no fibres the mixture must be FEBio's own Mooney-Rivlin.

    The AIM solves an elastin-only model through ``write_elastin_feb``; if the
    ground substance of the new material disagreed with it, every comparison
    between the two would be measuring that disagreement instead of the
    prestress.
    """
    from prestress.febio import write_elastin_feb

    mesh, model = _cylinder()
    mat = dataclasses.replace(PRESETS["paper"], phi_ef=0.0, n_families=1)
    fibers = _fiber_field(model, mat)
    J_ref = np.ones((model.n_elem, 8))
    lam_o = [np.ones((model.n_elem, 8))]

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        feb = write_elastin_feb(d / "mr.feb", model, mat, mat.pressure,
                                n_steps=5)
        run_febio(feb)
        x_mr = read_node_log(d / "mr_pos.txt", model.n_node)

        feb = write_mbe_feb(d / "mbe.feb", model, mat, mat.pressure,
                            model.nodes, J_ref=J_ref, lam_o=lam_o,
                            fibers=fibers, growth=False, n_steps=5)
        run_febio(feb, plugin=True)
        x_mbe = read_node_log(d / "mbe_pos.txt", model.n_node)

    err = np.abs(x_mbe - x_mr).max()
    assert err < 1e-7, f"elastin path differs from Mooney-Rivlin by {err:.3e} mm"


# ---------------------------------------------------------------------------
def test_homeostatic_state_carries_sigma_h():
    """At the imaged geometry every family must sit at its deposition stretch.

    This is the claim the whole method rests on, and it is a property of the
    maps rather than of the solver: with ``F = F_o`` the elastic stretch is
    ``G |F M| / |F_o M|`` and has to be exactly ``G``, whatever the mesh does
    in between.
    """
    mesh, model = _cylinder()
    mat = PRESETS["paper"]
    fibers = _fiber_field(model, mat)

    # any invertible map will do; a uniform inflation plus a shear is a
    # harder test than a pure stretch because it rotates the fibre
    A = np.array([[1.12, 0.04, 0.0], [0.0, 1.07, 0.03], [0.0, 0.0, 0.93]])
    X = model.nodes @ np.linalg.inv(A).T

    J_ref, lam_o = mbe_reference_maps(model, X, model.nodes, fibers)
    F = deformation_gradients(X, model.nodes, model.elements, model.elem_type)

    assert np.allclose(J_ref, np.linalg.det(A)), "det(F_o) is not det(A)"

    # lam_e at the imaged geometry, computed exactly as the material does
    from prestress.elements import element_for
    N = element_for(model.elem_type).values()
    M = np.einsum("gn,eni->egi", N, fibers[0][model.elements])
    M /= np.linalg.norm(M, axis=-1, keepdims=True)
    lam = np.linalg.norm(np.einsum("egij,egj->egi", F, M), axis=-1)
    lam_e = mat.lam_dep * lam / lam_o[0]

    err = np.abs(lam_e - mat.lam_dep).max()
    assert err < 1e-12, f"elastic stretch is off the deposition stretch by {err:.3e}"


# ---------------------------------------------------------------------------
def test_matches_the_embedded_cmm_on_a_converged_iterate():
    """Two independent C++ mixtures, identical inputs, identical answer.

    ``prestress_cmm`` solves the same loading with a separate implementation,
    so handing both the same AIM iterate and the same fibre architecture has
    to land them on the same configuration.  That is what lets the cylinder's
    ladder move onto the new material without moving its numbers.

    The old material gets its direction from FEBio's ``<fiber
    type="cylindrical">`` generator, which it evaluates at each integration
    point of the reference mesh.  The new one is handed that same analytic
    direction, evaluated at those points here, rather than a nodal field: an
    interpolated nodal field is a different architecture on a coarse
    cylinder, and comparing the two would measure that difference instead of
    the materials.
    """
    from prestress.elements import element_for
    from prestress.febio import write_cmm_feb

    mesh, model = _cylinder()
    mat = PRESETS["paper"]

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        solve = make_solver(mesh, mat, mat.pressure, d / "aim", mode="nodal",
                            n_steps=5)
        aim = run_aim(mesh, solve, max_iter=12)
        X = aim.configs[-1]

        # the generator's own direction, at the integration points of the
        # reference mesh the model is built on
        N = element_for(model.elem_type).values()
        P = np.einsum("gn,eni->egi", N, X[model.elements])
        r = np.hypot(P[..., 0], P[..., 1])
        r[r == 0.0] = 1.0
        e_theta = np.stack([-P[..., 1] / r, P[..., 0] / r,
                            np.zeros_like(r)], axis=-1)
        fibers = [e_theta] * mat.n_families

        old = d / "old"; old.mkdir()
        J_ref, lam_o = mbe_reference_maps(model, X, model.nodes, fibers)
        feb = write_cmm_feb(old / "cmm.feb", mesh, mat, mat.pressure, X,
                            lam_ref=lam_o[0], J_ref=J_ref, phi_c=mat.phi_ef,
                            k_d=0.0, n_steps=5)
        run_febio(feb, plugin=True)
        x_old = read_node_log(old / "cmm_pos.txt", model.n_node)

        r_new, x_new, info = mbe_residual(
            model, mat, X, model.nodes, fibers, d / "new",
            growth=False, n_steps=5)

    gap = np.abs(x_new - x_old).max()
    assert gap < 1e-6, (
        f"prestress_mbe and prestress_cmm land {gap:.3e} mm apart on the "
        f"same inputs (new residual {r_new:.3e} mm)")


# ---------------------------------------------------------------------------
def test_growth_is_driven_by_prestress_error():
    """A good prestress must not grow, and a bad one must.

    This is the measurement the material exists to make.  Two runs of the
    same mechanobiologically equilibrated mixture, one holding the fibre mass
    fixed and one letting it follow the volume change: a configuration that
    was already homeostatic sits at J = J_o, where the two mass laws agree
    exactly, so they land in the same place, while one that was not opens a
    gap.
    """
    mesh, model = _cylinder()
    mat = PRESETS["paper"]
    fibers = _fiber_field(model, mat)

    def gap(X, d):
        """|x_grown - x_equilibrated| for one iterate."""
        _, x_eq, _ = mbe_residual(model, mat, X, model.nodes, fibers,
                                  d / "eq", growth=True, mass_balance=False,
                                  n_steps=5)
        _, x_gr, _ = mbe_residual(model, mat, X, model.nodes, fibers,
                                  d / "gr", growth=True, mass_balance=True,
                                  n_steps=5)
        return (float(np.abs(x_gr - x_eq).max()),
                float(np.abs(x_eq - model.nodes).max()))

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        solve = make_solver(mesh, mat, mat.pressure, d / "aim", mode="nodal",
                            n_steps=5)
        aim = run_aim(mesh, solve, max_iter=12)

        # iterate 1 is the unprestressed geometry, the worst the ladder holds
        bad_gap, bad_eq = gap(aim.configs[0], d / "bad")
        good_gap, good_eq = gap(aim.configs[-1], d / "good")

    assert good_gap < 1e-3, (
        f"a converged iterate grew {good_gap:.3e} mm when mass was freed; "
        f"its equilibrated error is {good_eq:.3e} mm")
    assert bad_gap > good_gap, (
        f"a worse prestress has to grow more, got {bad_gap:.3e} vs "
        f"{good_gap:.3e} mm")


# ---------------------------------------------------------------------------
def test_agrees_with_the_nodal_force_route():
    """The material and the fixed point must find the same equilibrium.

    ``equilibrated_forces_residual`` answers the same question without a
    plugin: it prescribes each family's homeostatic stress as nodal loads,
    recomputed on the current configuration and swept to a fixed point.  The
    two discretise the same equations, so on the same iterate they have to
    agree to solver tolerance.

    This is the check that catches a fibre field the material is not
    actually reading.  FEBio cannot evaluate a vec3 map at an integration
    point -- ``FEDomainMap::valueVec3d`` has no ``FMT_MATPOINTS`` branch and
    returns zero, and ``FENodeDataMap::valueVec3d`` indexes the nodal array
    by the Gauss point number -- so a material handed its directions that way
    silently uses nonsense, lands 2e-3 mm off, and still converges.  Nothing
    that compares one plugin material against another can see it, because
    both read the same nonsense.
    """
    mesh, model = _cylinder()
    mat = PRESETS["paper"]
    fibers = _fiber_field(model, mat)

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        solve = make_solver(mesh, mat, mat.pressure, d / "aim", mode="nodal",
                            n_steps=5)
        aim = run_aim(mesh, solve, max_iter=20, tol=1e-11)
        X = aim.configs[-1]

        r_f, x_f, _ = equilibrated_forces_residual(
            model, mat, X, model.nodes, fibers, d / "forces",
            n_steps=5, verbose=False)
        r_m, x_m, _ = mbe_residual(
            model, mat, X, model.nodes, fibers, d / "mbe",
            growth=True, mass_balance=False, n_steps=5)

    gap = float(np.abs(x_m - x_f).max())
    assert gap < 1e-7, (
        f"the material and the nodal-force route land {gap:.3e} mm apart "
        f"({r_m:.3e} vs {r_f:.3e} mm from the imaged geometry)")


# ---------------------------------------------------------------------------
def test_sigma_h_calibration_round_trips():
    """A family given sigma_h must carry exactly that at its deposition stretch.

    The heart's constituents come from Gebauer et al. (2023, Table 1) as
    homeostatic stresses rather than as our fibre law, so write_mbe_feb picks
    c1 to put the law through that point.  If the factor were wrong every
    heart number would be wrong by it, silently.
    """
    from prestress.febio import write_mbe_feb

    mesh, model = _cylinder()
    mat = dataclasses.replace(PRESETS["paper"], phi_ef=0.4, n_families=2)
    fibers = _fiber_field(model, mat)
    sig = [3.7, 1.9]
    families = [dict(c2=4.08, lam_dep=1.08, phi=0.2, sigma_h=v) for v in sig]

    with tempfile.TemporaryDirectory() as d:
        feb = write_mbe_feb(Path(d) / "m.feb", model, mat, mat.pressure,
                            model.nodes, J_ref=np.ones((model.n_elem, 8)),
                            lam_o=[np.ones((model.n_elem, 8))] * 2,
                            fibers=fibers, families=families, growth=False)
        text = feb.read_text()

    c1 = [float(v) for v in
          text.split("<c1>")[1].split("</c1>")[0].split(",")][:2]
    for s_want, c1_f, f in zip(sig, c1, families):
        i4 = f["lam_dep"] ** 2
        s_got = (f["phi"] * c1_f * i4 * (i4 - 1.0)
                 * np.exp(f["c2"] * (i4 - 1.0) ** 2))
        assert abs(s_got - s_want) < 1e-10 * s_want, (
            f"calibrated family carries {s_got:.6g} kPa, not {s_want:.6g}")


def test_the_mbe_solver_runs_full_newton():
    """max_ups 0, and overridable to reproduce the published runs.

    BFGS secant updates were measured to be five to six times slower on
    solves that pass and to refuse solves full Newton carries to the end
    of the load ramp (run_febio's docstring has the table).  The other
    two writers in febio.py already defaulted to full Newton; this one
    did not, which is how a 10 survived unexamined.  Pinned here because
    the cost of it silently going back is a week of confusing runs.
    """
    from prestress.febio import write_mbe_feb

    mesh, model = _cylinder()
    mat = dataclasses.replace(PRESETS["paper"], phi_ef=0.4, n_families=2)
    fibers = _fiber_field(model, mat)
    families = [dict(c2=4.08, lam_dep=1.08, phi=0.2, sigma_h=v)
                for v in (3.7, 1.9)]
    kw = dict(J_ref=np.ones((model.n_elem, 8)),
              lam_o=[np.ones((model.n_elem, 8))] * 2,
              fibers=fibers, families=families, growth=False)

    with tempfile.TemporaryDirectory() as d:
        feb = write_mbe_feb(Path(d) / "m.feb", model, mat, mat.pressure,
                            model.nodes, **kw)
        got = feb.read_text().split("<max_ups>")[1].split("</max_ups>")[0]
        assert got.strip() == "0", f"default is BFGS with max_ups {got}"

        feb = write_mbe_feb(Path(d) / "b.feb", model, mat, mat.pressure,
                            model.nodes, max_ups=10, **kw)
        got = feb.read_text().split("<max_ups>")[1].split("</max_ups>")[0]
        assert got.strip() == "10", "the pre-change behaviour is unreachable"


# --------------------------------------------------------------------------
if __name__ == "__main__":
    only = None
    if "-k" in sys.argv:
        only = sys.argv[sys.argv.index("-k") + 1]
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)
             and (only is None or only in n)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok  {name}")
        except Exception as exc:                       # noqa: BLE001
            failed += 1
            print(f"FAIL {name}\n     {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed} of {len(tests)} tests passed")
    sys.exit(1 if failed else 0)
