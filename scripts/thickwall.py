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


# Table 1 quotes the elastin shear modulus; Eq. 11's c_e is half of it, and
# the FEM's bulk modulus is a ratio times *that*, so K = ratio * CE_EQ11.
CE_EQ11 = 89.71 / 2.0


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


def _volumetric(K: float, J: float) -> float:
    """FEBio's default uncoupled pressure, ``U(J) = K/2 (ln J)^2``.

    ``FEUncoupledMaterial`` with ``pressure_model`` left alone, which is what
    ``write_mbe_feb`` writes, so this is the FEM's own volumetric law rather
    than a convenient stand-in for it.
    """
    return K * np.log(J) / J


def _dilatation(w: dict, K: float, lam_t: float, lam_z: float,
                s_rr: float, J0: float = 1.0) -> float:
    """The ``J`` that carries a given radial stress at a given hoop stretch.

    Radial equilibrium fixes ``sigma_rr`` independently of the constitutive
    law, so the dilatation is whatever the material needs to produce it:

        sigma_rr = U'(J) + dev[sigma]_rr ,     lam_r = J / (lam_t lam_z) .

    ``K`` is three orders above the elastin modulus, so ``J`` sits within a
    fraction of a per cent of one and Newton from ``J = 1`` is two or three
    steps.  Scalar, and the only nonlinearity in the march.
    """
    fib_rr = -(w["fib_tt"] + w["fib_zz"]) / 3.0
    J = J0
    for _ in range(50):
        lam_r = J / (lam_t * lam_z)
        I1 = lam_r ** 2 + lam_t ** 2 + lam_z ** 2
        dev_rr = w["mu"] * J ** (-5.0 / 3.0) * (lam_r ** 2 - I1 / 3.0)
        g = _volumetric(K, J) + dev_rr + fib_rr - s_rr
        # numerical derivative: the analytic one buys nothing at this cost
        h = 1e-8 * max(J, 1.0)
        lam_r2 = (J + h) / (lam_t * lam_z)
        I1b = lam_r2 ** 2 + lam_t ** 2 + lam_z ** 2
        gb = (_volumetric(K, J + h)
              + w["mu"] * (J + h) ** (-5.0 / 3.0) * (lam_r2 ** 2 - I1b / 3.0)
              + fib_rr - s_rr)
        step = g / ((gb - g) / h)
        J -= step
        if abs(step) < 1e-14:
            break
    return J


def state_penalised(w: dict, R_i: float, lam_z: float, K: float,
                    n: int = 2001) -> dict:
    """The through-thickness fields when the wall is only nearly incompressible.

    The incompressible version gets the radial map for free: conservation of
    volume gives ``r(R)`` in closed form and the stresses follow.  With a
    penalty there is no such map, because how much the wall dilates depends
    on the radial stress, which depends on the map.  So this marches instead,
    in ``r`` -- a fixed interval, since the deformed geometry is the imaged
    one -- carrying ``R`` and ``sigma_rr``:

        dR/dr      = 1 / lam_r
        dsigma_rr/dr = (sigma_tt - sigma_rr) / r

    with ``lam_r = J / (lam_t lam_z)`` and ``J`` from :func:`_dilatation` at
    each station.  The deviatoric stresses are evaluated on ``J^(-1/3) lam``,
    the same uncoupled split the plugin uses, so the only difference between
    this wall and the FEM's is the discretisation.

    Starting from ``sigma_rr(r_i) = -P`` makes the pressure exact by
    construction; what the inverse then has to hit is ``sigma_rr(r_o) = 0``.
    """
    from scipy.integrate import solve_ivp

    r_i, r_o = w["r_i"], w["r_o"]
    state_J = {"J": 1.0}          # carried between steps as the Newton seed

    def fields(r, R, s_rr):
        lam_t = r / R
        J = _dilatation(w, K, lam_t, lam_z, s_rr, state_J["J"])
        state_J["J"] = J
        lam_r = J / (lam_t * lam_z)
        f = w["mu"] * J ** (-5.0 / 3.0)
        d_tt = f * (lam_t ** 2 - lam_r ** 2) + w["fib_tt"]
        d_zz = f * (lam_z ** 2 - lam_r ** 2) + w["fib_zz"]
        return J, lam_t, lam_r, d_tt, d_zz

    def rhs(r, y):
        R, s_rr = y
        _, _, lam_r, d_tt, _ = fields(r, R, s_rr)
        return [1.0 / lam_r, d_tt / r]

    r = np.linspace(r_i, r_o, n)
    sol = solve_ivp(rhs, (r_i, r_o), [R_i, -w["P"]], t_eval=r,
                    rtol=1e-11, atol=1e-13, method="RK45")
    if not sol.success:
        raise RuntimeError(f"penalised march failed: {sol.message}")
    R, s_rr = sol.y

    state_J["J"] = 1.0
    out = [fields(ri, Ri, si) for ri, Ri, si in zip(r, R, s_rr)]
    J, lam_t, lam_r, d_tt, d_zz = (np.array(v) for v in zip(*out))

    s_zz = s_rr + d_zz
    F = float(2.0 * np.pi * np.trapezoid(s_zz * r, r))
    return dict(R=R, r=r, R_o=float(R[-1]), lam_t=lam_t, lam_z=lam_z,
                lam_r=lam_r, J=J, p=w["P"], F=F, s_rr=s_rr,
                s_tt=s_rr + d_tt, s_zz=s_zz, s_rr_outer=float(s_rr[-1]))


def solve(w: dict, n: int = 2001, K: float | None = None) -> dict:
    """Find the reference ``(R_i, lam_z)`` that carries Table 1's loads.

    ``K`` is the bulk modulus of the volumetric penalty, in the FEM's own
    units -- ``bulk_ratio * c_e`` with ``c_e`` in Eq. 11's convention, so
    44855 kPa at the default ratio of 1000 on this wall.  Left out, the wall
    is exactly incompressible, which is what the comparison used until it
    became clear that the FEM's near-incompressibility was the leading
    suspect for an offset the mesh would not remove.  Putting the same
    penalty on both sides takes that difference out of the comparison rather
    than estimating it.

    Two residuals either way.  Incompressible: the quadrature returns a
    pressure, which has to be ``P``.  Penalised: the pressure is imposed at
    the lumen and the traction-free outer wall is what has to come out.
    """
    from scipy.optimize import fsolve

    def residual(u):
        if K is None:
            st = state(w, abs(u[0]), abs(u[1]), n)
            return [st["p"] - w["P"], st["F"] - w["F"]]
        st = state_penalised(w, abs(u[0]), abs(u[1]), K, n)
        return [st["s_rr_outer"], st["F"] - w["F"]]

    # the thin-wall answer is the obvious starting point
    u0 = [w["r_i"] / w["G_thin"][0], 1.0 / w["G_thin"][1]]
    u, _, ok, msg = fsolve(residual, u0, full_output=True)[:4]
    if ok != 1:
        raise RuntimeError(f"thick-wall inverse did not converge: {msg}")
    st = (state(w, abs(u[0]), abs(u[1]), n) if K is None
          else state_penalised(w, abs(u[0]), abs(u[1]), K, n))
    st["converged"] = True
    st["K"] = K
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


def penalty_check(angle_from: str = "axial") -> None:
    """How much of the FEM's offset is the FEM not being incompressible?

    The 3D runs sit about half a per cent above this wall and will not come
    down with refinement.  Half of that is not discretisation at all: the
    FEM carries a volumetric penalty and this wall, until now, did not.  Put
    the same penalty here and the difference leaves the comparison.

    The numbers to look at are the ratios.  Going from K/c_e = 10^3 to 10^4
    cuts the gap by ten, which is what a penalty formulation owes and what
    says the volumetric law is being solved rather than approximated.
    """
    w = wall(angle_from)
    inc = solve(w)
    r_mid = 0.5 * (w["r_i"] + w["r_o"])
    print("\n\nthe same penalty the FEM carries, K = ratio * c_e")
    print(f"  {'K/c_e':>8} {'J':>10} {'lam_t mid':>10} {'lam_z':>8} "
          f"{'vs incompressible':>18}")
    print(f"  {'(exact)':>8} {1.0:10.6f} "
          f"{float(np.interp(r_mid, inc['r'], inc['lam_t'])):10.6f} "
          f"{inc['lam_z']:8.5f} {'':>18}")
    for ratio in (1e6, 1e5, 1e4, 1e3):
        st = solve(w, K=ratio * CE_EQ11)
        q = np.interp(st["r"], inc["r"], inc["lam_t"])
        print(f"  {ratio:8.0f} {st['J'].mean():10.6f} "
              f"{float(np.interp(r_mid, st['r'], st['lam_t'])):10.6f} "
              f"{st['lam_z']:8.5f} "
              f"{100 * float(np.mean((st['lam_t'] - q) / q)):+17.4f}%")


if __name__ == "__main__":
    report()
    thin_limit_check()
    penalty_check()
