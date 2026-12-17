"""The L2 error norms of the cylinder study and the iterates they read."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("scipy")

from l2_convergence import exact, load, norms  # noqa: E402
from prestress.mesh import build_cylinder_mesh  # noqa: E402
from prestress.params import CylinderGeometry  # noqa: E402

A, H = 0.647, 0.040


@pytest.fixture(scope="module")
def ref():
    return exact(1000.0, n=801)


def _mesh(n):
    return build_cylinder_mesh(CylinderGeometry(
        r_inner=A, thickness=H, length=1.0, n_theta=16 * n, n_r=n, n_z=2 * n))


def _sampled(mesh, ref):
    """The exact positions at the nodes."""
    R, _, _, Gz = ref
    x = mesh.nodes
    r = np.hypot(x[:, 0], x[:, 1])
    s = (R(r) / r)[:, None]
    return np.column_stack([x[:, :2] * s, x[:, 2] / Gz])


def test_sampled_solution_converges_at_the_hex8_orders(ref):
    e = []
    for n in (2, 4, 8):
        m = _mesh(n)
        e.append(norms(_sampled(m, ref), m, ref, 2.0))
    for a, b in zip(e, e[1:]):
        assert np.log2(a["e_X"] / b["e_X"]) == pytest.approx(2.0, abs=0.1)
        assert np.log2(a["e_G"] / b["e_G"]) == pytest.approx(1.0, abs=0.1)


def test_rigid_shift_is_seen_in_positions_and_not_in_the_stretch(ref):
    m = _mesh(8)
    X = _sampled(m, ref)
    base = norms(X, m, ref, 2.0)
    shift = norms(X + np.array([0.0, 0.0, 1e-2]), m, ref, 2.0)
    assert shift["e_X_mm"] == pytest.approx(1e-2, rel=1e-2)
    assert shift["e_G"] == pytest.approx(base["e_G"], rel=1e-12)


def test_window_leaves_the_loaded_end_out(ref):
    m = _mesh(4)
    X = _sampled(m, ref)
    bad = X.copy()
    bad[m.nodes[:, 2] > 0.6] += 0.05
    assert norms(bad, m, ref, 0.25 + 1e-9) == norms(X, m, ref, 0.25 + 1e-9)


def test_iterates_round_trip_and_restart_takes_the_last(tmp_path):
    from mouse_dta import last_iterate, save_iterates

    cfg = [np.full((4, 3), float(k)) for k in range(1, 13)]
    save_iterates(tmp_path / "X_e.npz", dict(mesh=dict(n_r=4), profile=[1]), cfg)
    meta, its = load(tmp_path)
    assert meta == dict(mesh=dict(n_r=4))
    assert sorted(its) == [2, 7, 12]
    assert np.array_equal(last_iterate(tmp_path), cfg[-1])
    assert np.array_equal(last_iterate(tmp_path / "X_e.npz"), cfg[-1])
