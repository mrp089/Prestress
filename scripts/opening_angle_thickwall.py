#!/usr/bin/env python3
"""The opening angle a parameter set implies, without a finite element mesh.

``scripts/opening_angle.py`` releases a radial cut in the 3D mesh and reads
the angle off the deformed ring.  That is the honest way to do it, and on
the manuscript's cylinder it gives 3.97 deg against the 4.9 deg of the
thin-ring estimate below -- about twenty per cent, which is what a thin-ring
formula costs at ``h/r = 0.12``.  This script keeps the estimate and drops
the mesh, so that a parameter set can be asked the question in a second
rather than in twenty minutes.

Latorre's Table 1 (latorre20, assembled in ``scripts/mouse_dta.py``) is the
set worth asking.  It is the only one in the repository that was built as a
single internally consistent mixture, it has five fibre families rather than
one, and -- the reason the answer moves -- its elastin is deposited at 1.90
circumferentially and 1.62 axially, against the manuscript cylinder's 1.1
collagen and no elastin prestretch to speak of.  The opening angle is a
direct readout of exactly that mismatch.

WHAT IS COMPUTED
----------------
1. The *loaded* state is the imaged one.  ``thickwall.solve`` places the
   elastin stress-free configuration ``(R_i, lam_z)`` behind it so that the
   wall carries the table's own pressure and axial force.
2. *Unload* it.  The families can no longer be held at their deposition
   stretch -- that is only true at the imaged state -- so each is carried
   constitutively, at ``lam_e = G_f |F M_f|`` with ``F`` measured from the
   imaged configuration.  Two unknowns, ``(r_i, lam_z)``, two conditions:
   zero pressure and zero net axial force.
3. *Bend it open*.  The unloaded ring is self-equilibrated radially but not
   in bending; the moment about its mid-wall is what a radial cut releases:

       M = int sigma_tt (r - R) dr ,   alpha = 2 pi R M / (E* h^3 / 12)

   with ``E* = d(sigma_tt - sigma_rr)/d(ln lam_t)`` at fixed axial stretch,
   which is the modulus that resists bending of an incompressible wall --
   ``4 mu`` for a neo-Hookean, not a uniaxial Young's modulus.

Nothing is linearised except that last step, and the residual stress that
feeds it is finite-strain throughout.

    python scripts/opening_angle_thickwall.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


# ---------------------------------------------------------------------------
# the two walls
# ---------------------------------------------------------------------------
def wall_latorre(angle_from: str = "axial") -> dict:
    """Table 1 of latorre20, with its five families and its own closure."""
    from mouse_dta import TABLE1, closure, families_of
    from thickwall import wall

    w = wall(angle_from)
    w["families"] = families_of(angle_from)
    w["name"] = "latorre"
    return w


def wall_manuscript(preset: str = "implied") -> dict:
    """The manuscript's cylinder, in the same form, as the calibration case.

    ``opening_angle.py`` ran this one through the mesh and got 3.97 deg with
    a thin-ring estimate of 4.9, so whatever this script returns here is
    directly comparable and says how much of the Latorre number is method.
    """
    from prestress.params import PRESETS

    m = PRESETS[preset]
    ang = np.radians(m.fiber_angle_deg)
    fam = []
    for sign in ([0.0] if m.n_families == 1 else [+1.0, -1.0]):
        if m.n_families == 1:
            n_t, n_z = 1.0, 0.0           # circumferential
        else:
            n_t, n_z = sign * np.sin(ang), np.cos(ang)
        fam.append(dict(name="fibre", phi=m.phi_per_family,
                        c1=m.c1, c2=m.c2, lam_dep=m.lam_dep,
                        n_t=n_t, n_z=n_z))
    from mouse_dta import fiber_stress
    s_tt = sum(f["phi"] * fiber_stress(f["c1"], f["c2"], f["lam_dep"])
               * f["n_t"] ** 2 for f in fam)
    s_zz = sum(f["phi"] * fiber_stress(f["c1"], f["c2"], f["lam_dep"])
               * f["n_z"] ** 2 for f in fam)
    return dict(name=f"manuscript/{preset}", mu=m.mu_e,
                fib_tt=s_tt, fib_zz=s_zz,
                r_i=0.33, r_o=0.37, P=m.pressure, F=0.0,
                families=fam, G_thin=(1.1, 0.96, 1.0 / (1.1 * 0.96)))


# ---------------------------------------------------------------------------
# the unloaded state
# ---------------------------------------------------------------------------
def _fibre_stress_at(w: dict, f_t, f_z):
    """Fibre part of ``(sigma_tt - sigma_rr, sigma_zz - sigma_rr)``.

    ``f_t`` and ``f_z`` are the stretches from the *imaged* configuration,
    where every family sits at its deposition stretch and where Table 1's
    fibre angles are measured.  A family's elastic stretch is therefore
    ``G_f`` times the stretch of the mixture along it, and its direction
    rotates with the deformation, so both the magnitude and the ``n (x) n``
    that carries it have to be recomputed -- the latter is why a wall that
    unloads anisotropically redistributes stress between hoop and axial.
    """
    from mouse_dta import fiber_stress

    s_tt = np.zeros_like(np.asarray(f_t, dtype=float))
    s_zz = np.zeros_like(s_tt)
    for f in w["families"]:
        a = f_t * f["n_t"]
        b = f_z * f["n_z"]
        lam = np.sqrt(a * a + b * b)
        s = f["phi"] * fiber_stress(f["c1"], f["c2"], f["lam_dep"] * lam)
        s_tt = s_tt + s * (a / lam) ** 2
        s_zz = s_zz + s * (b / lam) ** 2
    return s_tt, s_zz


def unloaded_state(w: dict, st: dict, r_i: float, lam_z: float, n: int = 2001):
    """Fields of the ring at a trial unloaded ``(r_i, lam_z)``.

    The material points are the elastin reference radii ``R`` that
    ``thickwall.solve`` found; incompressibility carries them to the trial
    configuration, and ``st`` supplies where the same points sat when the
    vessel was imaged, which is the reference the fibres are measured from.
    """
    R, R_i = st["R"], st["R"][0]
    r = np.sqrt(r_i ** 2 + (R ** 2 - R_i ** 2) / lam_z)

    lam_t = r / R
    lam_r = 1.0 / (lam_t * lam_z)

    f_t = r / st["r"]                   # imaged -> unloaded
    f_z = lam_z / st["lam_z"]
    fib_tt, fib_zz = _fibre_stress_at(w, f_t, f_z * np.ones_like(f_t))

    d_tt = w["mu"] * (lam_t ** 2 - lam_r ** 2) + fib_tt
    d_zz = w["mu"] * (lam_z ** 2 - lam_r ** 2) + fib_zz

    # sigma_rr = 0 at the lumen, integrating outwards; the pressure needed to
    # close the wall at the adventitia is the residual that has to vanish
    s_rr = np.concatenate(([0.0], np.cumsum(
        0.5 * (d_tt[1:] / r[1:] + d_tt[:-1] / r[:-1]) * np.diff(r))))
    p = float(s_rr[-1])
    s_zz = s_rr + d_zz
    force = float(2.0 * np.pi * np.trapezoid(s_zz * r, r))

    return dict(R=R, r=r, lam_t=lam_t, lam_r=lam_r, lam_z=lam_z,
                f_t=f_t, f_z=f_z, p=p, force=force,
                s_rr=s_rr, s_tt=s_rr + d_tt, s_zz=s_zz)


def unload(w: dict, st: dict, n: int = 2001) -> dict:
    """Solve for the traction-free configuration of the intact ring."""
    from scipy.optimize import fsolve

    def residual(u):
        s = unloaded_state(w, st, abs(u[0]), abs(u[1]), n)
        return [s["p"], s["force"]]

    u0 = [0.95 * st["r"][0], 0.95 * st["lam_z"]]
    u, _, ok, msg = fsolve(residual, u0, full_output=True)[:4]
    if ok != 1:
        raise RuntimeError(f"unloading did not converge: {msg}")
    s = unloaded_state(w, st, abs(u[0]), abs(u[1]), n)
    s["converged"] = True
    return s


# ---------------------------------------------------------------------------
# the opening angle
# ---------------------------------------------------------------------------
def plane_strain_modulus(w: dict, u: dict, d: float = 1e-4) -> float:
    """``d(sigma_tt - sigma_rr)/d(ln lam_t)`` at fixed axial stretch."""
    def dsig(eps):
        a_, b_ = np.exp(eps), np.exp(-eps)
        lam_t, lam_r = u["lam_t"] * a_, u["lam_r"] * b_
        fib_tt, _ = _fibre_stress_at(w, u["f_t"] * a_,
                                     u["f_z"] * np.ones_like(u["f_t"]))
        return w["mu"] * (lam_t ** 2 - lam_r ** 2) + fib_tt

    return float(((dsig(d) - dsig(-d)) / (2.0 * d)).mean())


def opening_angle(w: dict, u: dict) -> dict:
    r, s_tt = u["r"], u["s_tt"]
    a, b = float(r[0]), float(r[-1])
    R, h = 0.5 * (a + b), b - a
    M = float(np.trapezoid(s_tt * (r - R), r))
    N = float(np.trapezoid(s_tt, r))
    E = plane_strain_modulus(w, u)
    I = h ** 3 / 12.0
    return dict(a=a, b=b, R=R, h=h, M=M, N=N, E_star=E,
                alpha_deg=float(np.degrees(2.0 * np.pi * R * M / (E * I))))



# ---------------------------------------------------------------------------
# the opened sector, without linearising
# ---------------------------------------------------------------------------
def sector_state(w: dict, st: dict, rho_i: float, Phi: float, lam_z: float,
                 n: int = 2001) -> dict:
    """Fields of the ring cut open into a sector subtending ``Phi``.

    The same material points -- the elastin reference radii ``R`` -- mapped
    to a sector of a tube rather than to a full one::

        rho = rho(R),   phi = (Phi / 2 pi) Theta,   z = lam_z Z

    so the hoop stretch picks up the factor ``Phi / 2 pi`` and
    incompressibility reads

        rho^2 = rho_i^2 + (R^2 - R_i^2) (2 pi / Phi) / lam_z .

    Nothing here is linear in the opening: ``Phi`` enters the kinematics,
    not a bending moment, so the sector is as valid at 100 degrees as at 4.
    """
    R, R_i = st["R"], st["R"][0]
    k = 2.0 * np.pi / Phi
    rho = np.sqrt(rho_i ** 2 + (R ** 2 - R_i ** 2) * k / lam_z)

    lam_t = rho / (R * k)
    lam_r = 1.0 / (lam_t * lam_z)

    f_t = lam_t * R / st["r"]           # imaged -> opened, same material point
    f_z = lam_z / st["lam_z"]
    fib_tt, fib_zz = _fibre_stress_at(w, f_t, f_z * np.ones_like(f_t))

    d_tt = w["mu"] * (lam_t ** 2 - lam_r ** 2) + fib_tt
    d_zz = w["mu"] * (lam_z ** 2 - lam_r ** 2) + fib_zz

    s_rr = np.concatenate(([0.0], np.cumsum(
        0.5 * (d_tt[1:] / rho[1:] + d_tt[:-1] / rho[:-1]) * np.diff(rho))))
    s_tt = s_rr + d_tt
    s_zz = s_rr + d_zz

    rc = 0.5 * (rho[0] + rho[-1])
    return dict(R=R, r=rho, lam_t=lam_t, lam_r=lam_r, lam_z=lam_z,
                f_t=f_t, f_z=f_z, Phi=Phi,
                s_rr=s_rr, s_tt=s_tt, s_zz=s_zz,
                # the three things that must vanish on a free sector
                res_outer=float(s_rr[-1]),
                res_moment=float(np.trapezoid(s_tt * (rho - rc), rho)),
                res_axial=float(np.trapezoid(s_zz * rho, rho)))


def open_cut(w: dict, st: dict, u: dict, n: int = 2001) -> dict:
    """Solve for the sector the cut ring springs to.

    Three unknowns -- inner radius, subtended angle, axial stretch -- and
    three free-surface conditions: no radial stress on the adventitia, no
    resultant force on the cut face (automatic once the first holds) and no
    resultant *moment* on it, which is the one the closed ring violates.
    """
    from scipy.optimize import fsolve

    def residual(v):
        s = sector_state(w, st, abs(v[0]), abs(v[1]), abs(v[2]), n)
        return [s["res_outer"], s["res_moment"], s["res_axial"]]

    best, u0 = None, [u["r"][0], 2.0 * np.pi, u["lam_z"]]
    for scale in (1.0, 0.8, 1.3, 0.5):
        v, _, ok, msg = fsolve(residual, [u0[0] * scale, u0[1] * scale, u0[2]],
                               full_output=True)[:4]
        if ok == 1:
            best = v
            break
    if best is None:
        raise RuntimeError(f"opened sector did not converge: {msg}")

    s = sector_state(w, st, abs(best[0]), abs(best[1]), abs(best[2]), n)
    s["opening_deg"] = float(np.degrees(2.0 * np.pi - s["Phi"]))
    s["converged"] = True
    return s


# ---------------------------------------------------------------------------
# the other reading of the same table
# ---------------------------------------------------------------------------
def prescribed_sector(w: dict, G: tuple, rho_i: float, Phi: float,
                      lam_z: float, n: int = 2001) -> dict:
    """``G_e`` prescribed uniformly, as Table 1 states it, not as a reference.

    The AIM returns ``G_e = dx/dX_e``, a *compatible* field: there is a real
    reference configuration behind it, and thick-wall kinematics then force
    the inner layers to a larger prestretch than the outer ones -- 2.22
    against 1.66 on this wall.  Table 1 instead prescribes one ``G_e`` for
    the whole thickness, which is generally not the gradient of any mapping.
    The two are the same vessel described two ways and they do not give the
    same residual stress, so both are computed.

    Here the material coordinate is the *imaged* radius, every point carries
    the same ``G_e``, and the only radial variation is the one unloading
    itself introduces.
    """
    r0 = np.linspace(w["r_i"], w["r_o"], n)
    k = 2.0 * np.pi / Phi
    rho = np.sqrt(rho_i ** 2 + (r0 ** 2 - r0[0] ** 2) * k / lam_z)

    f_t = rho / (r0 * k)                 # imaged -> current
    f_z = lam_z
    f_r = 1.0 / (f_t * f_z)

    G_t, G_z = G[0], G[1]
    G_r = 1.0 / (G_t * G_z)
    lam_t, lam_z_e, lam_r = G_t * f_t, G_z * f_z, G_r * f_r

    fib_tt, fib_zz = _fibre_stress_at(w, f_t, f_z * np.ones_like(f_t))
    d_tt = w["mu"] * (lam_t ** 2 - lam_r ** 2) + fib_tt
    d_zz = w["mu"] * (lam_z_e ** 2 - lam_r ** 2) + fib_zz

    s_rr = np.concatenate(([0.0], np.cumsum(
        0.5 * (d_tt[1:] / rho[1:] + d_tt[:-1] / rho[:-1]) * np.diff(rho))))
    s_tt, s_zz = s_rr + d_tt, s_rr + d_zz
    rc = 0.5 * (rho[0] + rho[-1])
    return dict(r=rho, r0=r0, lam_t=lam_t, lam_r=lam_r, Phi=Phi, lam_z=lam_z,
                s_rr=s_rr, s_tt=s_tt, s_zz=s_zz,
                res_outer=float(s_rr[-1]),
                res_moment=float(np.trapezoid(s_tt * (rho - rc), rho)),
                res_axial=float(np.trapezoid(s_zz * rho, rho)))


def open_cut_prescribed(w: dict, G: tuple, n: int = 2001) -> dict:
    """Unload and cut open the wall whose ``G_e`` is prescribed uniformly."""
    from scipy.optimize import fsolve

    def ring(v):              # closed: two unknowns, two free surfaces
        s = prescribed_sector(w, G, abs(v[0]), 2.0 * np.pi, abs(v[1]), n)
        return [s["res_outer"], s["res_axial"]]

    v = fsolve(ring, [w["r_i"] / G[0], 1.0 / G[1]])
    closed = prescribed_sector(w, G, abs(v[0]), 2.0 * np.pi, abs(v[1]), n)

    def sector(v):            # cut: the moment is the third condition
        s = prescribed_sector(w, G, abs(v[0]), abs(v[1]), abs(v[2]), n)
        return [s["res_outer"], s["res_moment"], s["res_axial"]]

    u, _, ok, msg = fsolve(sector, [closed["r"][0], 2.0 * np.pi,
                                    closed["lam_z"]], full_output=True)[:4]
    if ok != 1:
        raise RuntimeError(f"prescribed-G sector did not converge: {msg}")
    s = prescribed_sector(w, G, abs(u[0]), abs(u[1]), abs(u[2]), n)
    s["opening_deg"] = float(np.degrees(2.0 * np.pi - s["Phi"]))
    s["closed"] = closed
    return s


def run(w: dict, n: int = 2001, verbose: bool = True) -> dict:
    from thickwall import solve

    st = solve(w, n)
    u = unload(w, st, n)
    o = opening_angle(w, u)
    try:
        c = open_cut(w, st, u, n)
    except RuntimeError as e:
        c = dict(opening_deg=float("nan"), note=str(e))
    # the same wall read the other way: G_e prescribed, not a reference
    G = (float(np.interp(0.5 * (w["r_i"] + w["r_o"]), st["r"], st["lam_t"])),
         float(st["lam_z"]))
    try:
        q = open_cut_prescribed(w, G, n)
    except RuntimeError as e:
        q = dict(opening_deg=float("nan"), note=str(e))

    if verbose:
        print(f"\n=== {w['name']} ===")
        print(f"  loaded (imaged)   r_i {w['r_i']:.4f}  h "
              f"{w['r_o'] - w['r_i']:.4f} mm,  p {st['p']:.3f} kPa, "
              f"F {st['F']:.4f} mN")
        print(f"  elastin prestretch, mid-wall "
              f"{np.interp(0.5 * (w['r_i'] + w['r_o']), st['r'], st['lam_t']):.4f} "
              f"circ, {st['lam_z']:.4f} axial")
        print(f"  unloaded          r_i {o['a']:.4f}  h {o['h']:.4f} mm,  "
              f"lam_z {u['lam_z'] / st['lam_z']:.4f} of the imaged length")
        print(f"  residual sigma_tt  {u['s_tt'][0]:+8.3f} kPa at the lumen, "
              f"{u['s_tt'][-1]:+8.3f} at the adventitia")
        print(f"  check: sigma_rr at the adventitia {u['p']:+.3e} kPa, "
              f"net axial force {u['force']:+.3e} mN")
        print(f"  net hoop force    N  = {o['N']:+.4g} kPa mm")
        print(f"  bending moment    M  = {o['M']:+.6g} kPa mm^2")
        print(f"  bending modulus   E* = {o['E_star']:.4g} kPa "
              f"(4 mu = {4 * w['mu']:.4g})")
        print(f"  thin-ring estimate      alpha = {o['alpha_deg']:8.2f} deg")
        print(f"  finite opened sector    alpha = {c['opening_deg']:8.2f} deg"
              + ("" if "note" not in c else f"   [{c['note']}]"))
        if np.isfinite(c["opening_deg"]):
            print(f"    sector r_i {c['r'][0]:.4f}  h {c['r'][-1] - c['r'][0]:.4f} mm"
                  f",  lam_z {c['lam_z'] / st['lam_z']:.4f} of the imaged length")
            print(f"    residuals: outer {c['res_outer']:+.2e}, "
                  f"moment {c['res_moment']:+.2e}, axial {c['res_axial']:+.2e}")
        print(f"  G_e prescribed uniformly at ({G[0]:.4f}, {G[1]:.4f}) instead:")
        print(f"    residual sigma_tt  {q['closed']['s_tt'][0]:+8.3f} kPa at the "
              f"lumen, {q['closed']['s_tt'][-1]:+8.3f} at the adventitia")
        print(f"    opening angle           alpha = {q['opening_deg']:8.2f} deg")

    return dict(name=w["name"], loaded=dict(p=st["p"], F=st["F"],
                                            lam_z=st["lam_z"]),
                unloaded=dict(r_i=o["a"], h=o["h"],
                              lam_z_ratio=u["lam_z"] / st["lam_z"],
                              s_tt_inner=float(u["s_tt"][0]),
                              s_tt_outer=float(u["s_tt"][-1]),
                              check_p=u["p"], check_force=u["force"]),
                prescribed=dict(G_e=list(G), opening_deg=q["opening_deg"],
                                s_tt_inner=float(q["closed"]["s_tt"][0]),
                                s_tt_outer=float(q["closed"]["s_tt"][-1])),
                opened=dict(opening_deg=c["opening_deg"],
                            r_i=float(c["r"][0]) if np.isfinite(c["opening_deg"]) else None,
                            h=float(c["r"][-1] - c["r"][0]) if np.isfinite(c["opening_deg"]) else None,
                            lam_z_ratio=(float(c["lam_z"] / st["lam_z"])
                                         if np.isfinite(c["opening_deg"]) else None)),
                **{k: v for k, v in o.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=2001,
                    help="radial quadrature points")
    ap.add_argument("--out", default="output/opening_angle")
    ap.add_argument("--angle-from", default="axial",
                    choices=["axial", "circumferential"])
    args = ap.parse_args()

    res = [run(wall_manuscript("implied"), args.n),
           run(wall_manuscript("paper"), args.n),
           run(wall_latorre(args.angle_from), args.n)]

    print("\n--- summary ---")
    print(f"  {'parameter set':24s} {'h/r':>6s} {'E* [kPa]':>10s} "
          f"{'thin-ring':>11s} {'finite':>9s} {'G_e prescr.':>12s}")
    for r in res:
        print(f"  {r['name']:24s} {r['h'] / r['R']:6.3f} {r['E_star']:10.1f} "
              f"{r['alpha_deg']:11.2f} {r['opened']['opening_deg']:9.2f} "
              f"{r['prescribed']['opening_deg']:12.2f}")
    print("\n  The last two columns are the same vessel: a compatible elastin\n"
          "  reference, which is what the AIM returns, and one prescribed\n"
          "  deposition stretch held through the thickness, which is what a\n"
          "  table states.  Compatibility is worth an order of magnitude.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "opening_angle_thickwall.json").write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out / 'opening_angle_thickwall.json'}")


if __name__ == "__main__":
    main()
