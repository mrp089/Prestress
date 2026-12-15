#!/usr/bin/env python3
"""The thick-wall inverse: does it solve what it claims to solve?"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from thickwall import solve, state, wall  # noqa: E402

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


if __name__ == "__main__":
    print()
    if FAILED:
        print(f"\n{len(FAILED)} of {len(PASSED) + len(FAILED)} tests failed")
        raise SystemExit(1)
    print(f"\n{len(PASSED)} tests passed")
