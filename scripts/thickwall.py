#!/usr/bin/env python3
"""Table 1's deposition stretch without the thin-wall approximation.

Table 1 of latorre20 is a thin-wall state: one circumferential stretch for
the whole wall, and a pressure from the Laplace law.  The 3D model is not
thin-walled -- ``h/a = 0.062`` -- so the two should not agree, and the 3D
runs duly come back about 1.7 per cent below ``G_e_theta = 1.90``.  That
number is uninterpretable on its own: it mixes the thick-wall correction,
which is physics, with whatever the mesh and the iteration contribute,
which is not.  This script computes the first so the rest can be seen.

WHAT IS AND IS NOT APPROXIMATED
-------------------------------
The wall is a thick incompressible cylinder under internal pressure and an
axial load.  Nothing is linearised and the wall is not assumed thin.  What
makes it analytic rather than a second finite element code is axisymmetry:
the state depends on ``r`` alone, so equilibrium is one ODE and the
pressure is one quadrature,

    d sigma_rr / dr = (sigma_tt - sigma_rr) / r
    p = int_{r_i}^{r_o} (sigma_tt - sigma_rr) dr / r .

THE ONE SIMPLIFICATION THE INVERSE PROBLEM HANDS US
---------------------------------------------------
Solved backwards the loaded configuration *is* the imaged one, so every
family sits at exactly its deposition stretch and carries exactly its
homeostatic Cauchy stress.  Eq. 3's prescribed ``sigma_h`` and the
constitutive Fung fibre therefore give the same stress here, which is the
same statement as ``make_mbe_solver``'s "the state the AIM converges to is
unchanged": at convergence ``|F M| = lam_o``.  So this script needs no
growth flag, and the fibre part of the stress is uniform through the wall.

Only elastin varies with radius, because only ``lam_theta(r)`` does.  That
gradient is the whole thick-wall effect.

    python scripts/thickwall.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def wall(angle_from: str = "axial") -> dict:
    """Table 1 as a thick-walled cylinder: geometry, elastin, fibre stress."""
    from mouse_dta import TABLE1, closure, families_of, fiber_stress

    t, c = TABLE1, closure(angle_from)
    g = t["geometry_mm"]
    fam = families_of(angle_from)

    # the families at their deposition stretch, in vivo directions.  Table 1
    # gives the angle in the imaged configuration, which is where these are
    # evaluated, so no pull-back enters.
    s_tt = sum(f["phi"] * fiber_stress(f["c1"], f["c2"], f["lam_dep"])
               * f["n_t"] ** 2 for f in fam)
    s_zz = sum(f["phi"] * fiber_stress(f["c1"], f["c2"], f["lam_dep"])
               * f["n_z"] ** 2 for f in fam)
    return dict(
        mu=t["mass_fractions"]["e"] * t["elastic"]["c_e"],
        fib_tt=s_tt, fib_zz=s_zz,
        r_i=g["a_o"], r_o=g["a_o"] + g["h_o"],
        P=c["pressure_kPa"],
        F=c["axial_stress_kPa"] * c["wall_area_mm2"],   # kPa mm^2 = mN
        G_thin=(c["G_e"][0], c["G_e"][1], c["G_e"][2]),
    )


def state(w: dict, R_i: float, lam_z: float, n: int = 2001) -> dict:
    """The through-thickness fields for a trial reference ``(R_i, lam_z)``.

    The deformed geometry is the imaged one and is fixed; ``R_i`` and
    ``lam_z`` place the stress-free configuration behind it.  Incompressi-
    bility then fixes everything else:

        r^2 = r_i^2 + (R^2 - R_i^2) / lam_z ,

    which at ``R = R_o`` is the statement that the wall volume is conserved.
    """
    r_i, r_o = w["r_i"], w["r_o"]
    R_o = np.sqrt(R_i ** 2 + (r_o ** 2 - r_i ** 2) * lam_z)
    R = np.linspace(R_i, R_o, n)
    r = np.sqrt(r_i ** 2 + (R ** 2 - R_i ** 2) / lam_z)

    lam_t = r / R
    lam_r = 1.0 / (lam_t * lam_z)

    # elastin is the only radius-dependent part; the families are at their
    # deposition stretch everywhere, see the module docstring
    d_tt = w["mu"] * (lam_t ** 2 - lam_r ** 2) + w["fib_tt"]
    d_zz = w["mu"] * (lam_z ** 2 - lam_r ** 2) + w["fib_zz"]

    # equilibrium: sigma_rr(r_i) = -p, sigma_rr(r_o) = 0
    p = float(np.trapezoid(d_tt / r, r))
    s_rr = -p + np.concatenate(([0.0], np.cumsum(
        0.5 * (d_tt[1:] / r[1:] + d_tt[:-1] / r[:-1]) * np.diff(r))))
    s_zz = s_rr + d_zz
    F = float(2.0 * np.pi * np.trapezoid(s_zz * r, r))

    return dict(R=R, r=r, R_o=R_o, lam_t=lam_t, lam_z=lam_z, lam_r=lam_r,
                p=p, F=F, s_rr=s_rr, s_tt=s_rr + d_tt, s_zz=s_zz)


def solve(w: dict, n: int = 2001) -> dict:
    """Find the reference ``(R_i, lam_z)`` that carries Table 1's loads."""
    from scipy.optimize import fsolve

    def residual(u):
        st = state(w, abs(u[0]), abs(u[1]), n)
        return [st["p"] - w["P"], st["F"] - w["F"]]

    # the thin-wall answer is the obvious starting point
    u0 = [w["r_i"] / w["G_thin"][0], 1.0 / w["G_thin"][1]]
    u, _, ok, msg = fsolve(residual, u0, full_output=True)[:4]
    if ok != 1:
        raise RuntimeError(f"thick-wall inverse did not converge: {msg}")
    st = state(w, abs(u[0]), abs(u[1]), n)
    st["converged"] = True
    return st


def report(angle_from: str = "axial") -> dict:
    w = wall(angle_from)
    st = solve(w)

    lam_t, r = st["lam_t"], st["r"]
    # the FEM reports the median over Gauss points, so take the same statistic
    mid = float(np.interp(0.5 * (w["r_i"] + w["r_o"]), r, lam_t))
    med = float(np.median(lam_t))
    G_thin = w["G_thin"]

    print(f"\nthick-wall inverse, h/a = "
          f"{(w['r_o'] - w['r_i']) / w['r_i']:.3f}")
    print(f"  target   p = {w['P']:.4f} kPa, F = {w['F']:.4f} mN")
    print(f"  reached  p = {st['p']:.4f} kPa, F = {st['F']:.4f} mN")
    print(f"\n  G_e_theta through the wall")
    print(f"    inner   {lam_t[0]:.4f}")
    print(f"    mid     {mid:.4f}")
    print(f"    outer   {lam_t[-1]:.4f}")
    print(f"    median  {med:.4f}")
    print(f"    spread  {100 * (lam_t[0] / lam_t[-1] - 1):.2f}% inner over outer")
    print(f"  G_e_z     {st['lam_z']:.4f}")
    print(f"\n  Table 1 (thin wall)  {G_thin[0]:.4f}  {G_thin[1]:.4f}")
    print(f"  thick-wall median    {med:.4f}  {st['lam_z']:.4f}"
          f"   ({100 * (med / G_thin[0] - 1):+.2f}%, "
          f"{100 * (st['lam_z'] / G_thin[1] - 1):+.2f}%)")
    return dict(mid=mid, median=med, inner=float(lam_t[0]),
                outer=float(lam_t[-1]), lam_z=float(st["lam_z"]),
                p=st["p"], F=st["F"], G_thin=list(G_thin))


def thin_limit_check(angle_from: str = "axial") -> None:
    """As the wall is thinned at fixed mid-radius, the answer must approach
    Table 1.  This is the test that the quadrature and the inverse agree
    with the root-find they generalise."""
    w0 = wall(angle_from)
    r_mid = 0.5 * (w0["r_i"] + w0["r_o"])
    print("\nthin-wall limit: shrink h at fixed mid-radius")
    print(f"  {'h/a':>8} {'G_theta':>9} {'vs Table 1':>11}")
    for f in (1.0, 0.5, 0.2, 0.1, 0.02):
        w = dict(w0)
        h = (w0["r_o"] - w0["r_i"]) * f
        w["r_i"], w["r_o"] = r_mid - 0.5 * h, r_mid + 0.5 * h
        # the loads scale with the wall that carries them
        w["P"] = w0["P"] * f
        w["F"] = w0["F"] * f
        st = solve(w)
        med = float(np.median(st["lam_t"]))
        print(f"  {h / w['r_i']:8.4f} {med:9.4f} "
              f"{100 * (med / w0['G_thin'][0] - 1):+10.2f}%")


if __name__ == "__main__":
    report()
    thin_limit_check()
