#!/usr/bin/env python3
"""The fibre pull-back: does the solve realise the angle it was given?"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mouse_dta as m  # noqa: E402
from prestress.febio import _gp_directions  # noqa: E402
from prestress.aim import run_aim  # noqa: E402
from prestress.growth import (InvertedReference, mbe_reference_maps,  # noqa: E402
                              pull_back_directions)
from prestress.kinematics import deformation_gradients  # noqa: E402

PASSED, FAILED = [], []


def check(name):
    def deco(fn):
        try:
            fn()
            PASSED.append(name)
            print(f"ok  {name}")
        except Exception as exc:                       # noqa: BLE001
            FAILED.append((name, exc))
            print(f"FAIL {name}: {exc}")
    return deco


def _case(n_theta=16, n_r=3, n_z=4):
    geo, mat, mesh, model, fibers, fams, frame, c = m.build(
        "axial", n_theta, n_r, n_z, 1.0)
    x = mesh.nodes
    X = m.analytic_reference(geo, x, c["G_e"])
    return geo, model, mesh, fibers, frame, c, x, X


def _in_vivo_angles(model, frame, X, x, which=0):
    """The angle each integration point actually realises, in degrees."""
    circ, axial, _ = frame
    field = m.exact_fiber_field(model, x, frame, "axial")
    F = deformation_gradients(X, x, model.elements, model.elem_type)
    M = _gp_directions(model, field(X)[which])
    n = np.einsum("egij,egj->egi", F, M)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    c_gp = _gp_directions(model, circ)
    a_gp = _gp_directions(model, axial)
    return np.degrees(np.arctan2(np.abs((n * c_gp).sum(-1)),
                                 np.abs((n * a_gp).sum(-1))))


def _n_gp(model, frame, f):
    """The wanted in vivo direction at the integration points.

    Built the way :func:`mouse_dta.exact_fiber_field` builds it: from frame
    vectors normalised at the Gauss points, not from a nodal combination.
    """
    circ, axial, _ = frame
    d = (f["n_t"] * _gp_directions(model, circ)
         + f["n_z"] * _gp_directions(model, axial))
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def _diagonal_family():
    """A family with both components, so a direction can actually turn."""
    for i, f in enumerate(m.families_of("axial")):
        if f["n_t"] > 1e-9 and f["n_z"] > 1e-9:
            return i, f
    raise AssertionError("no diagonal family")


@check("test_the_pull_back_pushes_forward_to_what_was_asked")
def _():
    _, model, _, _, frame, _, x, X = _case()
    field = m.exact_fiber_field(model, x, frame, "axial")
    M = field(X)
    F = deformation_gradients(X, x, model.elements, model.elem_type)
    for k, f in enumerate(m.families_of("axial")):
        want = _n_gp(model, frame, f)
        got = np.einsum("egij,egj->egi", F, _gp_directions(model, M[k]))
        got /= np.linalg.norm(got, axis=-1, keepdims=True)
        assert np.abs(got - want).max() < 1e-12, (k, np.abs(got - want).max())


@check("test_it_realises_one_angle_across_the_whole_wall")
def _():
    # the point of the exercise: the diagonal family should sit at Table 1's
    # in vivo angle everywhere, not only at mid-wall
    _, model, _, _, frame, _, x, X = _case()
    fam = [i for i, f in enumerate(m.families_of("axial"))
           if f["n_t"] > 1e-9 and f["n_z"] > 1e-9]
    ang = _in_vivo_angles(model, frame, X, x, which=fam[0])
    want = np.degrees(np.arctan2(m.families_of("axial")[fam[0]]["n_t"],
                                 m.families_of("axial")[fam[0]]["n_z"]))
    assert np.abs(ang - want).max() < 1e-9, (ang.min(), ang.max(), want)


@check("test_the_homogenised_pull_back_misses_away_from_mid_wall")
def _():
    # the old behaviour, kept as the default: one pull-back for every
    # element, so the realised angle spreads across the wall
    geo, model, _, fibers, frame, c, x, X = _case()
    F = deformation_gradients(X, x, model.elements, model.elem_type)
    circ, axial, _ = frame
    fam = [i for i, f in enumerate(m.families_of("axial"))
           if f["n_t"] > 1e-9 and f["n_z"] > 1e-9][0]
    n = np.einsum("egij,egj->egi", F, _gp_directions(model, fibers[fam]))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    c_gp, a_gp = _gp_directions(model, circ), _gp_directions(model, axial)
    ang = np.degrees(np.arctan2(np.abs((n * c_gp).sum(-1)),
                                np.abs((n * a_gp).sum(-1))))
    assert ang.max() - ang.min() > 1.0, (ang.min(), ang.max())


@check("test_a_uniform_stretch_reproduces_the_homogenised_pull_back")
def _():
    # where the wall really does deform by one homogenised amount the two
    # agree, which is why the thin-wall cylinder never showed this
    _, model, mesh, _, frame, c, x, _ = _case()
    G_t, G_z, G_r = c["G_e"]
    r = np.hypot(x[:, 0], x[:, 1])
    sc = np.where(r == 0.0, 1.0, 1.0 / G_t)
    X = np.column_stack([x[:, 0] * sc, x[:, 1] * sc, x[:, 2] / G_z])
    circ, axial, _ = frame
    field = m.exact_fiber_field(model, x, frame, "axial")
    M = field(X)
    c_gp, a_gp = _gp_directions(model, circ), _gp_directions(model, axial)
    for k, f in enumerate(m.families_of("axial")):
        d = (f["n_t"] / G_t) * c_gp + (f["n_z"] / G_z) * a_gp
        want = d / np.linalg.norm(d, axis=-1, keepdims=True)
        got = _gp_directions(model, M[k])
        assert np.abs(np.abs((got * want).sum(-1)) - 1.0).max() < 1e-10, k


@check("test_the_field_moves_when_the_iterate_does")
def _():
    _, model, _, _, frame, _, x, X = _case()
    k, _ = _diagonal_family()
    field = m.exact_fiber_field(model, x, frame, "axial")
    a = field(X)[k]
    # a uniform scaling is a dilation and cannot turn a direction, so the
    # perturbation has to be anisotropic to say anything
    Y = X.copy()
    Y[:, 2] *= 0.98
    b = field(Y)[k]
    assert not np.allclose(a, b), "the pull-back ignored the iterate"


@check("test_an_inverted_estimate_halves_the_step_instead_of_ending_the_run")
def _():
    geo, model, mesh, fibers, frame, c, x, X = _case()
    n_bad = [0]

    def solve(Y, k):
        # the maps are what the real solve builds first; a mild contraction
        # towards X stands in for FEBio
        try:
            mbe_reference_maps(model, Y, x, fibers)
        except InvertedReference:
            n_bad[0] += 1
            raise
        return x + 0.5 * (Y - X)

    r = run_aim(mesh, solve, max_iter=40, tol=1e-9, X0=X.copy() * 1.02,
                beta0=150.0, verbose=False)
    assert n_bad[0] > 0, "the first step was meant to invert the mesh"
    assert r.residual[-1] < 1e-9, r.residual[-1]


if __name__ == "__main__":
    print()
    if FAILED:
        print(f"\n{len(FAILED)} of {len(PASSED) + len(FAILED)} tests failed")
        raise SystemExit(1)
    print(f"\n{len(PASSED)} tests passed")
