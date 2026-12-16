#!/usr/bin/env python3
"""The thick-wall inverse: does it solve what it claims to solve?"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from thickwall import (_dilatation, _volumetric, solve, state,  # noqa: E402
                       state_penalised, wall)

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


@check("test_the_inverse_carries_the_loads_it_was_given")
def _():
    w = wall("axial")
    st = solve(w)
    assert abs(st["p"] - w["P"]) < 1e-6 * w["P"], st["p"]
    assert abs(st["F"] - w["F"]) < 1e-6 * abs(w["F"]), st["F"]


@check("test_the_wall_volume_is_conserved")
def _():
    # incompressibility is imposed pointwise by the r(R) map; this checks
    # the map and the outer radius agree on it
    w = wall("axial")
    st = solve(w)
    ref = (st["R_o"] ** 2 - st["R"][0] ** 2)
    cur = (w["r_o"] ** 2 - w["r_i"] ** 2) * st["lam_z"]
    assert abs(ref - cur) < 1e-12 * ref, (ref, cur)


@check("test_the_circumferential_stretch_falls_outward")
def _():
    # a pressurised thick wall is stretched most at the lumen
    w = wall("axial")
    st = solve(w)
    lt = st["lam_t"]
    assert lt[0] > lt[-1], (lt[0], lt[-1])
    assert np.all(np.diff(lt) < 0.0), "lam_theta should fall monotonically"


@check("test_radial_equilibrium_holds_at_both_surfaces")
def _():
    w = wall("axial")
    st = solve(w)
    assert abs(st["s_rr"][0] + st["p"]) < 1e-8 * st["p"], st["s_rr"][0]
    assert abs(st["s_rr"][-1]) < 1e-8 * st["p"], st["s_rr"][-1]


@check("test_it_reduces_to_table_1_as_the_wall_is_thinned")
def _():
    # the point of the script: thin the wall at fixed mid-radius and the
    # thick-wall answer must walk back to the thin-wall one it generalises
    w0 = wall("axial")
    r_mid = 0.5 * (w0["r_i"] + w0["r_o"])
    out = []
    for f in (1.0, 0.2, 0.02):
        w = dict(w0)
        h = (w0["r_o"] - w0["r_i"]) * f
        w["r_i"], w["r_o"] = r_mid - 0.5 * h, r_mid + 0.5 * h
        w["P"], w["F"] = w0["P"] * f, w0["F"] * f
        out.append(float(np.median(solve(w)["lam_t"])))
    # monotone approach, and the thinnest wall is within a quarter percent
    assert out[0] < out[1] < out[2], out
    assert abs(out[-1] / w0["G_thin"][0] - 1.0) < 2.5e-3, out[-1]


@check("test_the_quadrature_is_converged_at_the_default_resolution")
def _():
    w = wall("axial")
    coarse = solve(w, n=501)
    fine = solve(w, n=8001)
    for key in ("p", "F", "lam_z"):
        a, b = coarse[key], fine[key]
        assert abs(a - b) < 1e-5 * max(abs(b), 1.0), (key, a, b)


@check("test_a_thicker_wall_departs_further_from_the_thin_answer")
def _():
    # guards the interpretation: the gap we attribute to thickness must
    # actually grow with thickness
    w0 = wall("axial")
    r_mid = 0.5 * (w0["r_i"] + w0["r_o"])
    gaps = []
    for f in (0.5, 1.0, 2.0):
        w = dict(w0)
        h = (w0["r_o"] - w0["r_i"]) * f
        w["r_i"], w["r_o"] = r_mid - 0.5 * h, r_mid + 0.5 * h
        w["P"], w["F"] = w0["P"] * f, w0["F"] * f
        st = solve(w)
        mid = float(np.interp(r_mid, st["r"], st["lam_t"]))
        gaps.append(abs(mid / w0["G_thin"][0] - 1.0))
    assert gaps[0] < gaps[1] < gaps[2], gaps


CE = 44.855      # Eq. 11's elastin constant on this wall, so K = ratio * CE


@check("test_a_stiff_enough_penalty_is_incompressibility")
def _():
    """The penalised wall has to contain the incompressible one as a limit.

    The tolerances are 1e-6, not machine zero, and both have a reason.  The
    dilatation cannot be nearer to one than the penalty allows -- J - 1 runs
    at 3.4e-3 for K/c_e = 10^3, so 3.4e-8 here, and asking for less would be
    asking the 1/K law to break.  lam_z is bounded by the fsolve both solves
    end at, whose own xtol is 1.5e-8.  Below either, the test measures
    something other than the formulation.
    """
    w = wall("axial")
    inc, pen = solve(w), solve(w, K=1e8 * CE)
    assert abs(pen["lam_z"] - inc["lam_z"]) < 1e-6, (pen["lam_z"], inc["lam_z"])
    assert np.max(np.abs(pen["J"] - 1.0)) < 1e-6, np.max(np.abs(pen["J"] - 1.0))
    q = np.interp(pen["r"], inc["r"], inc["lam_t"])
    assert np.max(np.abs(pen["lam_t"] - q)) < 1e-6, np.max(np.abs(pen["lam_t"] - q))


@check("test_the_penalty_error_falls_as_one_over_k")
def _():
    """A penalty formulation's distance from incompressibility is O(1/K).

    Anything else means the volumetric law is not being solved, which a
    single run cannot tell you: it is the ratio between runs that carries
    the information.
    """
    w = wall("axial")
    inc = solve(w)
    gaps = []
    for ratio in (1e3, 1e4, 1e5):
        st = solve(w, K=ratio * CE)
        q = np.interp(st["r"], inc["r"], inc["lam_t"])
        gaps.append(float(np.mean((st["lam_t"] - q) / q)))
    for a, b in zip(gaps, gaps[1:]):
        assert 9.0 < a / b < 11.0, gaps


@check("test_the_penalised_wall_dilates_rather_than_shrinks")
def _():
    """Sign matters more than size here.

    A wall that is allowed to change volume under a tensile axial load and
    an internal pressure gains it, so every stretch sits above the
    incompressible answer.  That is the whole claim about which way the
    FEM's offset should go, and it is cheap to get backwards.
    """
    w = wall("axial")
    inc, pen = solve(w), solve(w, K=1e3 * CE)
    assert np.all(pen["J"] > 1.0), pen["J"].min()
    q = np.interp(pen["r"], inc["r"], inc["lam_t"])
    assert np.all(pen["lam_t"] > q), float(np.min(pen["lam_t"] - q))
    assert pen["lam_z"] > inc["lam_z"], (pen["lam_z"], inc["lam_z"])


@check("test_the_dilatation_solves_its_own_equation")
def _():
    """_dilatation is a Newton loop with a numerical derivative; check the
    root it returns rather than trusting the loop."""
    w = wall("axial")
    fib_rr = -(w["fib_tt"] + w["fib_zz"]) / 3.0
    for lam_t, lam_z, s_rr in ((1.9, 1.62, -13.9), (1.7, 1.62, -5.0),
                               (2.2, 1.60, 0.0)):
        K = 1e3 * CE
        J = _dilatation(w, K, lam_t, lam_z, s_rr)
        lam_r = J / (lam_t * lam_z)
        I1 = lam_r ** 2 + lam_t ** 2 + lam_z ** 2
        dev_rr = w["mu"] * J ** (-5.0 / 3.0) * (lam_r ** 2 - I1 / 3.0)
        assert abs(_volumetric(K, J) + dev_rr + fib_rr - s_rr) < 1e-9 * K, J


@check("test_the_penalised_march_hits_both_boundary_conditions")
def _():
    """The inverse imposes the pressure at the lumen and solves for a
    traction-free outer wall; the march has to deliver both."""
    w = wall("axial")
    st = solve(w, K=1e3 * CE)
    assert abs(st["s_rr"][0] + w["P"]) < 1e-10, st["s_rr"][0]
    assert abs(st["s_rr"][-1]) < 1e-6 * w["P"], st["s_rr"][-1]
    assert abs(st["F"] - w["F"]) < 1e-6 * abs(w["F"]), st["F"]


if __name__ == "__main__":
    print()
    if FAILED:
        print(f"\n{len(FAILED)} of {len(PASSED) + len(FAILED)} tests failed")
        raise SystemExit(1)
    print(f"\n{len(PASSED)} tests passed")
