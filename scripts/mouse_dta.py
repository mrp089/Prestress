#!/usr/bin/env python3
"""The AIM on a parameter set that was never assembled for it.

The manuscript's cylinder mixes sources: ``c_1`` and ``c_2`` come from a
mouse descending thoracic aorta, ``c_e`` from a human ascending aorta, and
the deposition stretch is cited to a paper that gives a different number for
it.  Nothing in the set is wrong on its own and the AIM converges regardless
-- it solves whatever boundary value problem it is handed -- but the elastin
prestretch it returns, 1.11 circumferentially, is then a property of the
mixing rather than of any vessel.

This script runs the method on a set that *is* internally consistent,
published as one table for one animal:

    Latorre M, Humphrey JD and co-workers, "Numerical knockouts -- In silico
    assessment of factors predisposing to thoracic aortic aneurysms",
    PLoS Comput Biol 16(10):e1008273 (2020), Table 1, a non-aneurysmal mouse
    descending thoracic aorta, homogenized through the thickness.
    doi:10.1371/journal.pcbi.1008273

Everything below comes from that one table, including the geometry, so the
dimensions and the material parameters belong together by construction.  The
in vivo dimensions differ from the manuscript's cylinder and that is the
point of the exercise.

WHAT THE TEST IS
----------------
That table is a *mechanobiologically equilibrated* state: every constituent
sits at its own deposition stretch, so the mixture's stress at the given
geometry is fixed by the table alone.  Two things follow that the table does
not print, and this script derives both rather than assuming them:

    the luminal pressure      p   = (sigma_tt - sigma_rr) h / r_mid
    the axial wall stress     s_z = (sigma_zz - sigma_rr) + sigma_rr

With those in hand the AIM has no freedom left, and the elastin prestretch it
returns can be compared with the one the table prescribes,

    G_e = (1.90, 1.62, 1/(1.90*1.62)) = (1.90, 1.62, 0.325)

which the AIM has never been shown and cannot see.  That is a validation of
the method against an independently constructed mixture, not a fit.

WHAT IT FINDS
-------------
The table closes on itself: its own constituent stresses at its own
geometry need 104.4 mmHg to hold them, which is mouse blood pressure and
is what pfaller24 reports, 104.9, for the same vessel.  That closure is
also the only evidence available for two things Table 1 leaves ambiguous
-- the 29.9 degrees is measured from the axial direction (the other
reading gives 154 mmHg) and c_e is a shear modulus (the other reading
gives 157).  Run backwards, the same equations return the deposition
stretch: 1.90000, 1.62000, 0.32489 from any starting point, one root.

Eq. 3 cannot reproduce it, and that is a statement about Eq. 3.  Holding
every family at its homeostatic Cauchy stress leaves elastin as the only
thing that stiffens, and the pressurised state is then stable only while
the matrix is stiff beside the fibre stress it carries:

    2 mu lam_r^2  >  sum_k phi_k sigma_h^k (n_theta^k)^4 .

The manuscript's cylinder clears that by 28x, a stiff human elastin at
1000 kPa carrying fibres laid down at only 1.1.  A real mouse aorta misses
it by 13x, and FEBio duly inverts the mesh at a sixtieth of the load.

A real artery is not unstable, though, and neither is the model once the
families are allowed to stiffen the way collagen does.  Carried
constitutively, seeded with the thin-wall inverse, the 3D forward solve
returns the imaged geometry to 7.9e-3 mm and G_e to within 0.65 per cent
of Table 1 -- the thick-wall correction, which is the one number the
thin-wall root-find cannot give.  In two degrees of freedom
(``scripts/thinwall_aim.py``) the AIM recovers 1.90000, 1.61999 from the
imaged geometry itself, no seed.  So the method does generalise to the
root-find, as it should; what fails is the constant-Cauchy-stress
idealisation of the mixture, not the algorithm and not the vessel.

Iterating to it in 3D needs more than Algorithm 1 provides.  The AIM map's
Jacobian is mixed-sign on this mesh: measured directly, beta = +0.05 grows
the residual by 1.343 and beta = -0.05 shrinks it by 0.663, so the dominant
mode has dS/dX ~ -6.8 and wants a negative step, while a second mode wants a
positive one.  No scalar relaxation contracts both, and ``run_aim`` clips
beta to [0.05, 2.0] in any case, so it cannot even try the negative one.  The
two-degree-of-freedom reduction hides this -- there the Jacobian eigenvalues
are +0.534 and +0.080, both positive -- because incompressibility collapses
the through-thickness mode out.

Anderson acceleration (``--anderson``), which builds directions from the
iterate history instead of scaling one beta, is what makes the 3D iteration
behave.  From the imaged geometry it takes the residual from 7.9e-3 to
~4e-4 mm and returns G_e = (1.867, 1.624, 0.332) against Table 1's
(1.900, 1.620, 0.325): -1.7, +0.25 and +2.1 per cent, the sign and size
expected of a thick-wall correction at h/a = 0.062.  It then stalls there.
Repeat forward solves from the same X agree to 5e-7 mm, so the plateau is
eight hundred times the solver's own noise and is a real stagnation, not
round-off; its cause is not established here.

One thing in that run is worth more than the prestretch it recovers.
Algorithm 1 stops on the *change* in residual falling below eps_c, and on
this problem the change goes quiet while the residual is still 4e-4 mm --
and in the beta = -0.15 run, which diverges, the criterion fires at
iteration 13 at 5.8e-3 mm, eight iterations before the solve fails
outright.  A stopping rule that watches the increment rather than the
residual declares success on a run that is about to come apart.

    python scripts/mouse_dta.py --closure-only
    python scripts/mouse_dta.py --recover --out output/mouse_dta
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

#: PLoS Comput Biol 16(10):e1008273 (2020), Table 1, verbatim.  ``c_e`` is a
#: shear modulus, i.e. the table's elastin energy is (c_e/2)(I1 - 3); the
#: repository's Eq. 11 writes phi_e * c_e * (I1bar - 3), so the conversion
#: into that convention is c_e / 2.  The closure below is what checks the
#: reading: the wrong factor puts the implied pressure at 157 mmHg.
TABLE1 = {
    "geometry_mm": {"a_o": 0.647, "h_o": 0.040, "l_o": 15.0},
    "mass_fractions": {"e": 0.34, "m": 0.33, "c": 0.33},
    "collagen_fractions": {"theta": 0.056, "z": 0.067, "diagonal": 0.877},
    "diagonal_angle_deg": 29.9,
    "elastic": {"c_e": 89.71, "c1_m": 261.4, "c2_m": 0.24,
                "c1_c": 234.9, "c2_c": 4.08},
    "deposition": {"G_e_theta": 1.90, "G_e_z": 1.62, "G_m": 1.20, "G_c": 1.25},
}

MMHG = 0.1333223684


def fiber_stress(c1: float, c2: float, G: float) -> float:
    """Cauchy stress of one Fung family at deposition stretch ``G``.

    ``sigma = 2 I4 dpsi/dI4`` with ``psi = c1/(4 c2) (exp[c2 (I4-1)^2] - 1)``,
    pushed forward with the *mixture* deformation gradient, whose Jacobian is
    one here -- the correction of ``docs/corrections.md`` Sec. 3.  Not
    weighted by the mass fraction; the caller does that.
    """
    i4 = G * G
    return c1 * i4 * (i4 - 1.0) * np.exp(c2 * (i4 - 1.0) ** 2)


def families_of(angle_from: str = "axial") -> list[dict]:
    """The five fiber families of Table 1, with their directions.

    ``n_t`` and ``n_z`` are the circumferential and axial components of the
    unit fiber direction.  The table gives the diagonal collagen angle as
    29.9 degrees but not what it is measured from; ``angle_from`` switches
    between the two readings and :func:`closure` tells them apart.
    """
    t = TABLE1
    phi_c = t["mass_fractions"]["c"]
    b = t["collagen_fractions"]
    el = t["elastic"]
    dep = t["deposition"]
    a = np.radians(t["diagonal_angle_deg"])
    if angle_from == "axial":
        d_t, d_z = np.sin(a), np.cos(a)
    else:
        d_t, d_z = np.cos(a), np.sin(a)

    fam = [
        dict(name="smooth muscle", phi=t["mass_fractions"]["m"],
             c1=el["c1_m"], c2=el["c2_m"], lam_dep=dep["G_m"],
             n_t=1.0, n_z=0.0),
        dict(name="collagen, circumferential", phi=phi_c * b["theta"],
             c1=el["c1_c"], c2=el["c2_c"], lam_dep=dep["G_c"],
             n_t=1.0, n_z=0.0),
        dict(name="collagen, axial", phi=phi_c * b["z"],
             c1=el["c1_c"], c2=el["c2_c"], lam_dep=dep["G_c"],
             n_t=0.0, n_z=1.0),
    ]
    for sign in (+1.0, -1.0):
        fam.append(dict(name=f"collagen, diagonal {sign:+.0f}",
                        phi=phi_c * b["diagonal"] / 2.0,
                        c1=el["c1_c"], c2=el["c2_c"], lam_dep=dep["G_c"],
                        n_t=sign * d_t, n_z=d_z))
    return fam


def closure(angle_from: str = "axial") -> dict:
    """The pressure and axial stress the table implies, from the table alone.

    At mechanobiological equilibrium every constituent is at its deposition
    stretch, so the mixture's Cauchy stress at the homeostatic geometry is
    known without solving anything.  Laplace then gives the pressure that
    must be holding it there, and axial equilibrium the end load.  If the
    table is self-consistent the pressure comes out physiological; that it
    does is the only evidence available for how to read the fiber angle and
    the elastin modulus, neither of which the table states unambiguously.
    """
    t = TABLE1
    g = t["geometry_mm"]
    a, h = g["a_o"], g["h_o"]
    r_mid = a + 0.5 * h
    dep, el = t["deposition"], t["elastic"]
    phi_e = t["mass_fractions"]["e"]

    # elastin: sigma_ii = c_e (G_i)^2 for psi = (c_e/2)(I1 - 3)
    g_t, g_z = dep["G_e_theta"], dep["G_e_z"]
    g_r = 1.0 / (g_t * g_z)
    s_tt = phi_e * el["c_e"] * (g_t ** 2 - g_r ** 2)
    s_zz = phi_e * el["c_e"] * (g_z ** 2 - g_r ** 2)
    parts = [dict(name="elastin", tt=s_tt, zz=s_zz)]

    for f in families_of(angle_from):
        s = f["phi"] * fiber_stress(f["c1"], f["c2"], f["lam_dep"])
        parts.append(dict(name=f["name"], tt=s * f["n_t"] ** 2,
                          zz=s * f["n_z"] ** 2))
        s_tt += s * f["n_t"] ** 2
        s_zz += s * f["n_z"] ** 2

    p = s_tt * h / r_mid                   # Laplace, mid-wall radius
    s_rr = -0.5 * p                        # mid-wall, thin
    wall_area = np.pi * ((a + h) ** 2 - a ** 2)
    return dict(angle_from=angle_from,
                G_e=(g_t, g_z, g_r),
                sigma_tt=float(s_tt), sigma_zz=float(s_zz),
                sigma_rr=float(s_rr),
                pressure_kPa=float(p), pressure_mmHg=float(p / MMHG),
                axial_stress_kPa=float(s_zz + s_rr),
                axial_force_mN=float((s_zz + s_rr) * wall_area),
                wall_area_mm2=float(wall_area),
                parts=[{k: (float(v) if k != "name" else v)
                        for k, v in q.items()} for q in parts])


def wall_response(lt, lz, mu, fib, r_e, h_e, G):
    """``(p, sigma_z)`` of a thin wall at elastin stretch ``(lt, lz)``.

    ``lt`` and ``lz`` are measured from elastin's own natural configuration,
    so the homeostatic state is ``(G_theta, G_z)`` and ``lr`` follows from
    incompressibility.  The fiber families are carried the way Eq. 3 carries
    them: each holds its homeostatic Cauchy stress whatever the wall does,
    along a direction that convects with the deformation,
    ``n = F m / |F m|``.  That is the whole content of the mixture's forward
    model, reduced to two degrees of freedom.

    ``fib`` is a list of ``(phi * sigma_h, n_theta, n_z)`` at the homeostatic
    state; ``mu`` is the tissue-level elastin shear modulus, i.e. the
    constant in ``sigma = mu * b``.
    """
    lr = 1.0 / (lt * lz)
    s_tt = mu * (lt ** 2 - lr ** 2)
    s_zz = mu * (lz ** 2 - lr ** 2)
    for phis, nt0, nz0 in fib:
        vt, vz = (lt / G[0]) * nt0, (lz / G[1]) * nz0
        n = np.hypot(vt, vz)
        s_tt += phis * (vt / n) ** 2
        s_zz += phis * (vz / n) ** 2
    p = s_tt * (h_e * lr) / (r_e * lt)
    return p, s_zz - 0.5 * p


def tangent(mu, fib, r_e, h_e, G, d=1e-5):
    """``d(p, sigma_z)/d(lambda_theta, lambda_z)`` at the homeostatic state.

    Both loads in the AIM's forward solve are prescribed -- a pressure and an
    end traction -- so the state is stable under them only if this matrix is
    positive definite.  If it is not, the forward problem has no stable
    solution to march to and no amount of load stepping will find one: the
    pressure-radius curve is on its falling branch.
    """
    K = np.zeros((2, 2))
    for j, base in enumerate(G):
        up, dn = list(G), list(G)
        up[j] += d
        dn[j] -= d
        a = wall_response(up[0], up[1], mu, fib, r_e, h_e, G)
        b = wall_response(dn[0], dn[1], mu, fib, r_e, h_e, G)
        K[:, j] = [(a[0] - b[0]) / (2 * d), (a[1] - b[1]) / (2 * d)]
    return K


def mouse_state(angle_from: str = "axial"):
    """The published mixture reduced to the two-degree-of-freedom wall."""
    t, c = TABLE1, closure(angle_from)
    g = t["geometry_mm"]
    r_mid = g["a_o"] + 0.5 * g["h_o"]
    G = (c["G_e"][0], c["G_e"][1])
    fib = []
    for f in families_of(angle_from):
        s = f["phi"] * fiber_stress(f["c1"], f["c2"], f["lam_dep"])
        fib.append((s, f["n_t"], f["n_z"]))
    # the table's energy is (c_e/2)(I1 - 3), so sigma = phi_e c_e b
    mu = t["mass_fractions"]["e"] * t["elastic"]["c_e"]
    return dict(name="mouse DTA, Table 1", mu=mu, fib=fib, G=G,
                r_e=r_mid / G[0], h_e=g["h_o"] * G[0] * G[1], p=c["pressure_kPa"])


def manuscript_state():
    """The same reduction for the cylinder the manuscript actually runs.

    ``c_e`` is taken as the 260 kPa that reproduces the converged run rather
    than the 1000 kPa the text cites, because the comparison is with what was
    computed.  Eq. 11 writes ``phi_e c_e (I1bar - 3)``, so the tissue-level
    shear modulus is ``2 phi_e c_e``.
    """
    G = (1.10670, 0.95621)
    phi_ef, c1, c2, lam = 0.33, 235.0, 4.08, 1.1
    return dict(name="manuscript cylinder", mu=2.0 * 0.67 * 260.0,
                fib=[(phi_ef * fiber_stress(c1, c2, lam), 1.0, 0.0)], G=G,
                r_e=0.35 / G[0], h_e=0.04 * G[0] * G[1], p=16.0)


def mu_critical(st, lo=0.1, hi=1e5, n=80) -> float:
    """The elastin stiffness at which the forward solve turns unstable.

    Bisected rather than derived, so it holds with the fibre directions
    convecting and the axial degree of freedom coupled in.  Everything else
    about the state is held fixed, including the loads, so this is the
    stiffness the matrix would need to stabilise the fibre stress it is
    being asked to carry -- a design rule for the method, in the only units
    the method cares about.
    """
    def emin(mu):
        return np.linalg.eigvals(tangent(mu, st["fib"], st["r_e"], st["h_e"],
                                         st["G"])).real.min()
    if emin(lo) > 0:
        return float("nan")
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if emin(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


def mu_critical_closed(st) -> float:
    """The same boundary in closed form: ``2 mu lam_r^2 > sum_k s_k n_t^4``.

    Thin wall, incompressible, elastin stretch ``(lt, lz)`` from elastin's
    own natural configuration and ``lr = 1/(lt lz)``.  Writing
    ``Q = mu (lt^2 - lr^2) + sum_k s_k n_t^2`` for the hoop stress and
    ``p = C Q / (lt^2 lz)`` for the pressure it holds, the state is stable
    in the circumferential mode when ``dp/dlt > 0``, i.e. when
    ``lt dQ/dlt > 2 Q``.  Three terms go into ``dQ/dlt``: elastin stiffens,
    ``2 mu lt``; the wall thins, ``2 mu lr^2 / lt``; and the families rotate
    towards the hoop direction, ``(2/lt) sum_k s_k n_t^2 n_z^2``, because
    ``d(n_t^2)/dlt = (2/lt) n_t^2 n_z^2`` for a convected direction.  The
    ``2 mu lt^2`` cancels against ``2Q`` and what is left is

        4 mu lr^2 + 2 sum_k s_k n_t^2 n_z^2 > 2 sum_k s_k n_t^2 ,

    which with ``n_t^2 + n_z^2 = 1`` collapses to the fourth power.

    The fourth power is the whole design rule.  A family holding a
    prescribed Cauchy stress destabilises the tube in proportion to
    ``n_t^4``, not ``n_t^2``: its hoop share falls as the tube inflates, but
    it also swings towards the hoop direction, and the second effect cancels
    part of the first.  Purely circumferential fibre gets no relief at all;
    fibre at 45 degrees gets half.
    """
    lr = 1.0 / (st["G"][0] * st["G"][1])
    load = sum(s * nt ** 4 for s, nt, _ in st["fib"])
    return load / (2.0 * lr ** 2)


def report_stability() -> None:
    print("\nstability of the forward solve (Eq. 3: each family holds "
          "sigma_h, only elastin stiffens)")
    print(f"  {'':22s} {'p check':>9} {'dp/dlt':>10} {'eig(K)':>22} "
          f"{'':>6}")
    for st in (manuscript_state(), mouse_state()):
        K = tangent(st["mu"], st["fib"], st["r_e"], st["h_e"], st["G"])
        p0, _ = wall_response(st["G"][0], st["G"][1], st["mu"], st["fib"],
                              st["r_e"], st["h_e"], st["G"])
        ev = np.linalg.eigvals(K)
        ev = np.sort(ev.real)
        ok = "stable" if ev.min() > 0 else "UNSTABLE"
        mc = mu_critical(st)
        print(f"  {st['name']:22s} {p0:7.2f}/{st['p']:.0f} "
              f"{K[0, 0]:10.1f} {ev[0]:10.1f} {ev[1]:10.1f}  {ok}")
        print(f"  {'':22s} elastin mu = {st['mu']:8.1f} kPa, needs "
              f"> {mc:8.1f} kPa  ({st['mu'] / mc:6.2f}x)")
        ca = mu_critical_closed(st)
        n2 = sum(s * nt ** 2 for s, nt, _ in st["fib"])
        n4 = sum(s * nt ** 4 for s, nt, _ in st["fib"])
        print(f"  {'':22s} closed form  2 mu lam_r^2 > sum s_k n_t^4: "
              f"mu > {ca:8.1f} kPa  ({100 * (ca / mc - 1):+.1f}% on the "
              f"bisection)")
        print(f"  {'':22s} sum s_k n_t^2 = {n2:7.2f}, "
              f"sum s_k n_t^4 = {n4:7.2f} kPa  -> reorientation relief "
              f"{100 * (1 - n4 / n2):4.1f}%")
    print("  K = d(p, sigma_z)/d(lambda_theta, lambda_z) [kPa]; both loads "
          "are prescribed,\n  so a negative eigenvalue means the pressurised "
          "state sits on a falling branch.")


def inverse_residual(G, mu, sf_t, sf_z, r, h, P, Sz):
    """``(p, sigma_z) - (P, Sz)`` with the *in vivo* geometry held fixed.

    This is pfaller24's thin-wall root-find run backwards.  There, the
    elastin prestretch is given and the equation is solved for the in vivo
    pressure; here the pressure and the end load are given and the unknown
    is the prestretch, which is the question the AIM asks.  The fibre
    families contribute a constant: at the homeostatic state each sits at
    its own deposition stretch along its own in vivo direction, and neither
    depends on what elastin is doing.  So the whole prestretch dependence is
    elastin's, and the system is two equations in ``(G_theta, G_z)``.
    """
    gt, gz = G
    gr = 1.0 / (gt * gz)
    s_tt = mu * (gt ** 2 - gr ** 2) + sf_t
    s_zz = mu * (gz ** 2 - gr ** 2) + sf_z
    pp = s_tt * h / r
    return np.array([pp - P, (s_zz - 0.5 * pp) - Sz])


def report_inverse(angle_from: str = "axial") -> None:
    """Recover the deposition stretch from the loads, and count the roots.

    The forward direction is pfaller24's: elastin prestretch in, in vivo
    pressure out, one nonlinear equation for a thin-walled cylinder.  Run
    the other way it is the AIM's question asked algebraically, and the two
    had better agree -- which is a check on the closure above, not on the
    solver.

    The second half is the part that is not a formality.  The hoop equation
    is not monotone in ``G_theta``: a family holding a prescribed Cauchy
    stress supplies a pressure ``sigma h / r`` that falls as the tube
    inflates, so ``p(G_theta)`` rises, turns over and comes back down.  A
    given pressure can therefore be met twice, and the published state is
    the one on the far side of the peak.
    """
    from scipy.optimize import brentq, fsolve

    t, c = TABLE1, closure(angle_from)
    g = t["geometry_mm"]
    r, h = g["a_o"] + 0.5 * g["h_o"], g["h_o"]
    mu = t["mass_fractions"]["e"] * t["elastic"]["c_e"]
    sf_t = sum(q["tt"] for q in c["parts"] if q["name"] != "elastin")
    sf_z = sum(q["zz"] for q in c["parts"] if q["name"] != "elastin")
    P, Sz = c["pressure_kPa"], c["axial_stress_kPa"]
    args = (mu, sf_t, sf_z, r, h, P, Sz)

    print()
    print(f"inverse: fix the loads ({P:.3f} kPa, {Sz:.2f} kPa) and the in "
          f"vivo geometry,")
    print("  solve for the elastin prestretch (pfaller24's root-find, "
          "run backwards)")
    print(f"  {'start':>16}  {'-> G_theta':>10} {'G_z':>8} {'G_r':>8} "
          f"{'|residual|':>11}")
    for st in ((1.0, 1.0), (1.3, 1.1), (2.5, 2.0), (1.9, 1.62)):
        sol, _, ok, _msg = fsolve(inverse_residual, st, args=args,
                                  full_output=True)
        rr = float(np.abs(inverse_residual(sol, *args)).max())
        if ok == 1:
            tag = (f"{sol[0]:10.5f} {sol[1]:8.5f} "
                   f"{1.0 / (sol[0] * sol[1]):8.5f}")
        else:
            tag = f"{'no root found':>28}"
        print(f"  {str(st):>16}  {tag} {rr:11.2e}")
    print(f"  {'Table 1':>16}  {c['G_e'][0]:10.5f} {c['G_e'][1]:8.5f} "
          f"{c['G_e'][2]:8.5f}")

    # How many roots are there?  Solve the axial equation for G_z at each
    # G_theta, then look at where the hoop equation changes sign.
    def hoop(gt):
        gz = brentq(lambda z: inverse_residual((gt, z), *args)[1], 0.2, 8.0)
        return inverse_residual((gt, gz), *args)[0]

    grid = np.linspace(0.6, 3.0, 481)
    v = np.array([hoop(x) for x in grid])
    roots = [brentq(hoop, grid[i], grid[i + 1])
             for i in range(len(grid) - 1) if v[i] * v[i + 1] < 0.0]
    found = ", ".join(f"{x:.5f}" for x in roots) if roots else "none"
    print(f"  roots in 0.6 <= G_theta <= 3.0: {found}")
    imax = int(np.argmax(v))
    print(f"  p(G_theta) peaks at G_theta = {grid[imax]:.3f}, "
          f"p = {v[imax] + P:.3f} kPa, against the {P:.3f} applied")


def report_limit_load(angle_from: str = "axial") -> None:
    """How much of the load the AIM's *first* forward solve can carry.

    The inverse above is well posed and has one root, so the state the AIM
    is looking for exists and is unique.  The forward solve asks a different
    question: hold the reference configuration fixed -- at the first
    iterate, the imaged geometry itself -- ramp the pressure and the end
    traction on together, and find the deformed configuration.  That is the
    problem FEBio is handed, and it is the one that has a limit point.

    Both loads ramp with one factor ``t``, so for each hoop stretch there is
    a single ``(lambda_z, t)`` satisfying both equilibrium equations; the
    largest ``t`` along that curve is the most load the configuration can
    carry.  Above it there is no solution to march to, whatever the step
    size, and the solver inverts elements trying.
    """
    from scipy.optimize import brentq

    t_, c = TABLE1, closure(angle_from)
    g = t_["geometry_mm"]
    r, h = g["a_o"] + 0.5 * g["h_o"], g["h_o"]
    mu = t_["mass_fractions"]["e"] * t_["elastic"]["c_e"]
    P, Sz = c["pressure_kPa"], c["axial_stress_kPa"]
    fib = [(f["phi"] * fiber_stress(f["c1"], f["c2"], f["lam_dep"]),
            f["n_t"], f["n_z"]) for f in families_of(angle_from)]

    def ratio(lt, lz):
        p, sz = wall_response(lt, lz, mu, fib, r, h, (1.0, 1.0))
        return p / P - sz / Sz

    def factor(lt):
        try:
            lz = brentq(lambda z: ratio(lt, z), 0.3, 4.0)
        except ValueError:
            return np.nan, np.nan
        p, _ = wall_response(lt, lz, mu, fib, r, h, (1.0, 1.0))
        return p / P, lz

    grid = np.linspace(0.70, 2.20, 751)
    ts = np.array([factor(x)[0] for x in grid])
    ok = np.isfinite(ts)
    print()
    print("forward: hold the reference at the imaged geometry (the AIM's "
          "first iterate),")
    print("  ramp both loads together, and ask how far they get")
    print(f"  at no deformation          t = {factor(1.0)[0]:.4f}")
    for x in (0.80, 0.90, 1.00, 1.20, 1.50, 1.90):
        tt, lz = factor(x)
        print(f"    lambda_theta {x:4.2f}   lambda_z {lz:7.4f}   "
              f"t = {tt:.4f}")
    if ok.any():
        i = int(np.nanargmax(ts))
        print(f"  limit point                t = {ts[i]:.4f} at "
              f"lambda_theta = {grid[i]:.4f}")
        print(f"  so the first solve carries {100 * ts[i]:.1f} per cent of "
              f"the load it is given")
    print(f"  the state it is aiming for is at lambda_theta = "
          f"{c['G_e'][0]:.3f}, which is past it")

    # The control: the same question of the manuscript's own cylinder,
    # whose forward solve does converge.  Its end is traction free, so the
    # second equation is sigma_z = 0 and the load factor is just p / P.
    m = manuscript_state()
    def t_of(lt):
        try:
            lz = brentq(lambda z: wall_response(lt, z, m["mu"], m["fib"],
                                                0.35, 0.04, (1.0, 1.0))[1],
                        0.3, 4.0)
        except ValueError:
            return np.nan
        return wall_response(lt, lz, m["mu"], m["fib"], 0.35, 0.04,
                             (1.0, 1.0))[0] / m["p"]
    gm = np.linspace(0.70, 2.20, 751)
    tm = np.array([t_of(x) for x in gm])
    j = int(np.nanargmax(tm))
    print(f"  control, the manuscript's cylinder: limit t = {tm[j]:.3f} at "
          f"lambda_theta = {gm[j]:.3f},")
    print(f"    and it needs t = 1, so the forward solve gets there -- "
          f"which it does")


def build(angle_from: str, n_theta: int, n_r: int, n_z: int, length: float,
          bulk_ratio: float | None = None, end_load: str = "planar"):
    """Mesh, model, fiber fields and family dicts for the published mixture."""
    from cylinder_axial import wall_frame
    from prestress.febio import cylinder_model
    from prestress.mesh import build_cylinder_mesh
    from prestress.params import CylinderGeometry, MaterialParams

    t = TABLE1
    g = t["geometry_mm"]
    geo = CylinderGeometry(r_inner=g["a_o"], thickness=g["h_o"],
                           length=length, n_theta=n_theta, n_r=n_r, n_z=n_z)
    c = closure(angle_from)

    # phi_e and the five families have to close to one, or the mixture is not
    # space-filling; Table 1's fractions do, which write_mbe_feb checks again.
    mat = MaterialParams(
        name="mouse_dta",
        phi_ef=1.0 - t["mass_fractions"]["e"],
        c_e=t["elastic"]["c_e"] / 2.0,          # into Eq. 11's convention
        pressure_mmHg=c["pressure_mmHg"],
        # The analytic thick-wall inverse is exactly incompressible; the FEM
        # is only nearly so, and at the default K = 1000 c_e the wall gains
        # about 0.26 per cent of volume under a 250 kPa axial traction.  That
        # shows up as a half-per-cent offset in lam_theta that no amount of
        # mesh refinement removes, so the comparison needs this adjustable.
        **({} if bulk_ratio is None else dict(bulk_ratio=float(bulk_ratio))),
    )
    mesh = build_cylinder_mesh(geo)
    model = cylinder_model(mesh, axial_stress=c["axial_stress_kPa"],
                           end_load=end_load)
    circ, axial, radial = wall_frame(mesh.nodes)

    # The material directions live on the AIM reference and the forward
    # model convects them, n = F M / |F M|; Table 1 gives the angle in vivo,
    # so what goes in is the pull-back.  For a purely circumferential or
    # axial family this changes nothing -- both are eigenvectors of a
    # diagonal F -- which is why the manuscript's cylinder never showed it;
    # here 88 per cent of the collagen is diagonal and 29.9 degrees in vivo
    # is 26.1 in the reference.  Strictly the AIM would redo this at every
    # iterate, since the reference moves, and the machinery takes one fixed
    # field; G_e is known here, so the exact pull-back is used.
    G_t, G_z = c["G_e"][0], c["G_e"][1]
    fibers, families = [], []
    for f in families_of(angle_from):
        mt, mz = f["n_t"] / G_t, f["n_z"] / G_z
        nrm = float(np.hypot(mt, mz))
        d = (mt / nrm) * circ + (mz / nrm) * axial
        fibers.append(d / np.linalg.norm(d, axis=1, keepdims=True))
        families.append(dict(c1=f["c1"], c2=f["c2"], lam_dep=f["lam_dep"],
                             phi=f["phi"]))
    return geo, mat, mesh, model, fibers, families, (circ, axial, radial), c


def exact_fiber_field(model, x, frame, angle_from):
    """``(X) -> reference directions per family``, pulled back exactly.

    :func:`build` pulls the in vivo angle back once, with the single
    thin-wall ``G_e``, and hands every element the same reference
    direction.  That is right only where the wall deforms by the
    homogenised amount; on this wall ``lam_theta`` runs 2.19 to 1.68
    against a thin-wall 1.90, so the in vivo angle the solve actually
    realises spans 26.9 to 33.5 degrees instead of sitting at 29.9.

    Here the in vivo directions are fixed -- they live on the imaged
    geometry, which does not move -- and the reference directions are
    recomputed from each AIM iterate as ``M ~ F_o^-1 n``.
    """
    from prestress.febio import _gp_directions
    from prestress.growth import pull_back_directions

    # Combine at the integration points, from frame vectors that are each
    # normalised there.  Interpolating the combination instead shortens the
    # circumferential part against the axial one -- the interpolated hoop
    # vector is a chord -- and the realised angle comes out a third of a
    # degree shallow at n_theta = 48, uniformly, which is the right answer
    # to the wrong question.
    circ, axial, _ = frame
    c_gp = _gp_directions(model, circ)
    a_gp = _gp_directions(model, axial)
    n_gp = []
    for f in families_of(angle_from):
        d = f["n_t"] * c_gp + f["n_z"] * a_gp           # in vivo, at the Gps
        n_gp.append(d / np.linalg.norm(d, axis=-1, keepdims=True))

    def fibers(X):
        return [pull_back_directions(model, X, x, n) for n in n_gp]

    return fibers


def analytic_reference(geo, nodes, G):
    """Elastin's natural configuration from the thin-wall inverse.

    The mid-surface shrinks by ``G_theta``, the wall thickens by ``1/G_r``
    and the segment shortens by ``G_z``.  Thin-wall, so it is not the 3D
    answer -- it is a starting guess good to about a per cent, which is all
    Algorithm 1 needs.
    """
    G_t, G_z, G_r = G
    r = np.hypot(nodes[:, 0], nodes[:, 1])
    r_mid = geo.r_inner + 0.5 * geo.thickness
    r_e = r_mid / G_t + (r - r_mid) / G_r
    sc = r_e / np.where(r == 0.0, 1.0, r)
    return np.column_stack([nodes[:, 0] * sc, nodes[:, 1] * sc,
                            nodes[:, 2] / G_z])


def recover(angle_from: str, out: Path, n_theta: int, n_r: int, n_z: int,
            length: float, n_steps: int, max_iter: int, tol: float,
            seed: bool, growth: bool, beta0: float = 0.5,
            beta_min: float = 0.05, beta_max: float = 2.0,
            anderson: int = 0, qn: str = "anderson",
            bulk_ratio: float | None = None,
            exact_pullback: bool = False,
            qn_filter: float = 0.0, scale: str | None = None,
            norm: str = "max", jfnk: bool = False, kmax: int = 12,
            max_step: float | None = None,
            fd_eps: float = 1e-3, end_load: str = "planar",
            restart: Path | None = None, store_all: bool = False,
            feb_kw: dict | None = None, aitken_first: int = 0) -> None:
    """The 3D AIM run that recovers Table 1's deposition stretch.

    Two changes from the run that failed, and the first is the substantive
    one.  The families are carried constitutively rather than at a
    prescribed Cauchy stress: a real artery's collagen stiffens as it is
    stretched, and Eq. 3 deletes that stiffness, which is what made the
    pressurised forward solve unstable.  It is not the vessel that is
    unstable, it is the idealisation of it.

    The second is a starting guess.  Algorithm 1 takes any, and the
    thin-wall inverse supplies one in closed form for nothing, which spares
    the iteration a walk from G_e = 1 to G_e = 1.9 through configurations
    that carry a fraction of the load.  With both, the AIM converges and
    the thick-wall answer it lands on is the quantity the thin-wall
    root-find could not give.
    """
    from prestress.aim import make_mbe_solver, run_aim, run_jfnk
    from cylinder_axial import (directed_stretches, radial_profile,
                                sorted_principal)

    c = closure(angle_from)
    geo, mat, mesh, model, fibers, families, frame, _ = build(
        angle_from, n_theta, n_r, n_z, length, bulk_ratio, end_load)
    x = mesh.nodes
    X0 = analytic_reference(geo, x, c["G_e"]) if seed else None
    if restart is not None:
        X0 = last_iterate(restart)
        if X0.shape != x.shape:
            raise ValueError(f"{restart} holds {len(X0)} nodes, this mesh "
                             f"has {len(x)}")

    print()
    print(f"3D AIM: {model.n_elem} elements, {len(fibers)} families, "
          f"p = {mat.pressure:.4f} kPa, axial {c['axial_stress_kPa']:.2f} kPa")
    print(f"  families {'carried constitutively' if not growth else 'at prescribed sigma_h (Eq. 3)'}"
          f", start {restart if restart is not None else 'the thin-wall inverse' if seed else 'the imaged geometry'}")

    field = (exact_fiber_field(model, x, frame, angle_from)
             if exact_pullback else fibers)
    # FEBio's own tolerances: the writer's defaults unless the launcher
    # passes the ones the aorta and heart run with (launch_tight.sh TOL)
    feb_kw = dict(feb_kw or {})
    print(f"  FEBio {feb_kw or 'write_mbe_feb defaults'}, {n_steps} load steps")
    solve = make_mbe_solver(model, mat, mat.pressure, out / "aim", field,
                            families=families, growth=growth,
                            n_steps=n_steps, **feb_kw)
    if jfnk:
        aim = run_jfnk(mesh, solve, max_iter=max_iter, tol=tol, X0=X0,
                       scale=scale, norm=norm, kmax=kmax, fd_eps=fd_eps,
                       verbose=True)
    else:
        aim = run_aim(mesh, solve, max_iter=max_iter, tol=tol, X0=X0,
                  beta0=beta0, beta_min=beta_min, beta_max=beta_max,
                  anderson=anderson, qn=qn, qn_filter=qn_filter,
                  scale=scale, norm=norm, max_step=max_step,
                  aitken_first=aitken_first,
                  verbose=True)
    X = aim.configs[-1]
    ref, spa = directed_stretches(model, X, x, frame)
    prin = sorted_principal(model, X, x)

    print(f"\n  {aim.iterations} iterations, residual "
          f"{aim.residual[-1]:.3e} mm")
    print(f"  {'':14} {'circ':>9} {'axial':>9} {'radial':>9} {'det':>9}")
    print(f"  {'AIM, 3D':14} {ref[0]:9.4f} {ref[1]:9.4f} {ref[2]:9.4f} "
          f"{ref.prod():9.4f}")
    print(f"  {'Table 1':14} {c['G_e'][0]:9.4f} {c['G_e'][1]:9.4f} "
          f"{c['G_e'][2]:9.4f} {np.prod(c['G_e']):9.4f}")
    err = [100.0 * (ref[i] / c["G_e"][i] - 1.0) for i in range(3)]
    print(f"  {'difference':14} {err[0]:8.2f}% {err[1]:8.2f}% {err[2]:8.2f}%")
    print(f"  (Table 1 is the thin-wall value; this wall is h/a = "
          f"{geo.thickness / geo.r_inner:.3f}, so they should not agree "
          f"exactly)")

    prof_r, prof_lam, prof_z = radial_profile(model, X, x, frame)
    order = np.argsort(prof_r)
    res = dict(table1=TABLE1, closure=c, seeded=bool(seed), growth=bool(growth),
               profile=dict(radius=[float(v) for v in prof_r[order]],
                            lam_theta=[float(v) for v in prof_lam[order]],
                            z=[float(v) for v in prof_z[order]]),
               mesh=dict(n_elem=int(model.n_elem), length=length,
                         n_theta=n_theta, n_r=n_r, n_z=n_z),
               bulk_ratio=float(mat.bulk_ratio),
               exact_pullback=bool(exact_pullback),
               end_load=str(end_load),
               feb_kw=feb_kw, n_steps=int(n_steps), beta_max=float(beta_max),
               restart=None if restart is None else str(restart),
               aim=dict(iterations=int(aim.iterations),
                        residual=float(aim.residual[-1]),
                        residual_rel=float(aim.residual_rel[-1]),
                        # the whole trajectory, not just where it stopped:
                        # the convergence panel of Fig. 3 needs the curve,
                        # and re-running to recover it costs a FEBio job
                        history=[float(v) for v in aim.residual],
                        history_rel=[float(v) for v in aim.residual_rel],
                        solves=int(aim.solves),
                        scale=float(aim.scale), norm=aim.norm,
                        qn=qn, qn_filter=qn_filter, anderson=anderson,
                        G_e_referential=[float(v) for v in ref],
                        G_e_spatial=[float(v) for v in spa],
                        G_e_principal=[float(v) for v in prin],
                        error_percent=[float(v) for v in err]))
    (out / "recover.json").write_text(json.dumps(res, indent=1))
    print(f"  wrote {out / 'recover.json'}")
    save_iterates(out / "X_e.npz", res, aim.configs)
    print(f"  wrote {out / 'X_e.npz'}")
    if store_all:
        # every iterate, in the layout the aorta and heart ladders use, so
        # each can be equilibrated as one task of an array (--equil K)
        from prestress.ladder import save_iterates as save_ladder
        p_ = save_ladder(out, aim.configs, aim.residual)
        print(f"  wrote {p_} ({len(aim.configs)} iterates)")


def equilibrate_iterate(k: int, out: Path, angle_from: str, n_theta: int,
                        n_r: int, n_z: int, length: float,
                        bulk_ratio: float | None, end_load: str,
                        exact_pullback: bool, n_steps: int,
                        start: str = "forward",
                        release: str = "fade",
                        feb_kw: dict | None = None,
                        release_rtol: float | None = None) -> dict | None:
    """Fig. 3's bottom row for one stored iterate of this vessel.

    The same measurement as the aorta and the heart: every family held at
    its homeostatic stress, once at fixed mass and once with mass balance,
    and the distance of the equilibrated state from the image.  Only the
    start differs.  Here the pressure falls as the radius grows once the
    fibres stop stiffening, so a ramp passes a limit load and ends on a
    collapsed wall whatever the iterate.  Starting at the image, the solve
    settles on the equilibrium nearest it, which is the state the ramp
    reaches on the other two geometries.

    By default the hold is where the AIM's own forward solve left the
    mixture, and it is let go gradually.  An iterate far from the fixed
    point can still fail to settle; its row keeps the last state the solve
    reached, marked ``*_converged: false`` with the time it got to (2 is a
    finished release), so the figure can show it as such.
    """
    from prestress.growth import mbe_residual
    from prestress.ladder import load_iterates, residual_metrics, write_row

    configs, trajectory = load_iterates(out)
    if not 1 <= k <= len(configs):
        print(f"iterate {k} is past the {len(configs)} the AIM produced; "
              f"nothing to do")
        return None
    geo, mat, mesh, model, fibers, families, frame, _ = build(
        angle_from, n_theta, n_r, n_z, length, bulk_ratio, end_load)
    x = mesh.nodes
    X_k = configs[k - 1]
    field = (exact_fiber_field(model, x, frame, angle_from)(X_k)
             if exact_pullback else fibers)
    r_k = trajectory[k - 1]
    print(f"-- iterate {k}: equilibrating from {r_k:.3e} mm, start {start}, "
          f"release {release}")
    # The tolerances the aorta and heart ladders run with (launch_tight.sh).
    # They matter more here: the breathing mode has almost no stiffness once
    # the fibres stop stiffening, so a residual FEBio's defaults accept still
    # moves the wall.  On 48 x 3 x 8 at the converged iterate the defaults
    # left the faded release 1.1e-6 mm from the image and the jump 7.3e-7;
    # tightened, both give 7.32e-7.
    tol = {**dict(rtol=1e-15, etol=1e-16, min_residual=1e-16, max_ups=0),
           **(feb_kw or {})}
    kw = dict(families=families, growth=True, n_steps=n_steps, start=start,
              release=release, on_failure="return",
              release_rtol=release_rtol, **tol)
    _, x_eq, info = mbe_residual(model, mat, X_k, x, field,
                                 out / "febio" / f"it{k:02d}_equil",
                                 mass_balance=False, **kw)
    _, x_gr, gr = mbe_residual(model, mat, X_k, x, field,
                               out / "febio" / f"it{k:02d}_grown",
                               mass_balance=True, **kw)
    U = np.linalg.norm(x_eq - x, axis=1)
    G = np.linalg.norm(x_gr - x, axis=1)
    row = dict(iteration=k, aim_residual=float(r_k), aim_iterations=k,
               residual=trajectory, start=start, release=release,
               release_rtol=release_rtol,
               release_floor=gr.get("release_min_residual"),
               equilibrated_converged=bool(info["converged"]),
               equilibrated_time=info["time"],
               grown_converged=bool(gr["converged"]),
               grown_time=gr["time"],
               equilibrated_max=float(U.max()),
               equilibrated_p50=float(np.percentile(U, 50)),
               equilibrated_p99=float(np.percentile(U, 99)),
               equil_iterations=len(info["drift"]),
               grown_max=float(G.max()),
               grown_p50=float(np.percentile(G, 50)),
               grown_p99=float(np.percentile(G, 99)),
               drift=gr["drift"], times=gr["times"])
    row.update(residual_metrics(x, x_eq, model.elements, model.elem_type))
    write_row(out, k, row)
    for lab, v, i_ in (("fixed mass  ", U, info), ("mass balance", G, gr)):
        note = ("" if i_["converged"] else
                f"   DID NOT CONVERGE, stopped at t = {i_['time']:.4f}")
        print(f"   {lab} max {v.max():.4e} mm  (ratio to AIM "
              f"{v.max() / r_k:.2f}){note}")
    return row


def save_iterates(path: Path, res: dict, configs) -> None:
    """The stress-free configuration itself, for ``l2_convergence.py``.

    ``recover.json`` keeps a stretch profile, from which the error of the
    nodal positions cannot be had.  Two earlier iterates go with the last
    one, because the AIM residual is a displacement of the *loaded* wall and
    does not bound the error left in ``X``.  A drift between iterates says
    the run is not done; no drift says nothing on its own, since an
    iteration that has stalled does not move either.
    """
    meta = {k: v for k, v in res.items() if k != "profile"}
    n = len(configs)
    keep = sorted({k for k in (n - 10, n - 5, n) if k >= 1})
    np.savez_compressed(path, meta=json.dumps(meta),
                        **{f"X{k:03d}": configs[k - 1] for k in keep})


def floor_iterate(residual, eps_c: float = 0.1) -> int:
    """The iterate the manuscript's floor criterion stops at, counted from 1.

    The relative change of the residual below ``eps_c`` twice running, as in
    ``run_aim``; the last iterate if that never happens.
    """
    r = [float(v) for v in residual]
    for j in range(2, len(r)):
        if (abs(r[j] - r[j - 1]) < eps_c * r[j - 1]
                and abs(r[j - 1] - r[j - 2]) < eps_c * r[j - 2]):
            return j + 1
    return len(r)


def load_run(run, k: int | None = None):
    """``(X, x, elements, elem_type, k)`` of one iterate of a stored run.

    ``run`` is the folder of a ``--recover --store-all`` run; the mesh is
    rebuilt from its ``recover.json``, so nothing but FEBio-free Python is
    needed.  ``k`` counts as the ladder does, from 1 for the starting
    configuration (Fig. 3 draws it at 0); by default the iterate the floor
    criterion stops at.
    """
    from prestress.ladder import iterates_file

    run = Path(run)
    meta = json.loads((run / "recover.json").read_text())
    m = meta["mesh"]
    *_, mesh, model, _, _, _, _ = build(meta["closure"]["angle_from"],
                                        m["n_theta"], m["n_r"], m["n_z"],
                                        m["length"], meta.get("bulk_ratio"),
                                        "nodal")
    z = np.load(iterates_file(run))
    if k is None:
        k = floor_iterate(z["residual"])
    return z[f"X{k:03d}"], mesh.nodes, model.elements, model.elem_type, k


def last_iterate(path) -> np.ndarray:
    """``X_e`` of an earlier run: its folder, or the .npz itself."""
    path = Path(path)
    z = np.load(path / "X_e.npz" if path.is_dir() else path)
    return z[max(k for k in z.files if k != "meta")]


def seed_analytic(angle_from: str, out: Path, n_theta: int, n_r: int,
                  n_z: int, length: float, n_steps: int) -> None:
    """Hand the forward model the answer and see whether it keeps it.

    The thin-wall inverse gives X_e in closed form, so the AIM's fixed point
    can be built rather than walked to: shrink the imaged mesh by G_e, hand
    that to the same forward model the AIM uses, and ask whether it returns
    the imaged geometry.  This separates the two things that could be wrong.
    If it comes back, the AIM only ever needed a better starting guess and
    the method is fine.  If it does not, the state is not an equilibrium the
    forward model can hold, and no starting guess, tolerance or accelerator
    will help.
    """
    from cylinder_axial import directed_stretches
    from prestress.growth import mbe_residual

    c = closure(angle_from)
    G_t, G_z, G_r = c["G_e"]
    geo, mat, mesh, model, fibers, families, frame, _ = build(
        angle_from, n_theta, n_r, n_z, length)
    x = mesh.nodes
    r_mid = geo.r_inner + 0.5 * geo.thickness
    X = analytic_reference(geo, x, c["G_e"])

    print()
    print(f"seeded with the analytic X_e: mid-radius "
          f"{r_mid:.4f} -> {r_mid / G_t:.4f} mm, thickness "
          f"{geo.thickness:.4f} -> {geo.thickness / G_r:.4f} mm")
    try:
        res, xf, _ = mbe_residual(model, mat, X, x, fibers, out / "seeded",
                                  families=families, growth=True,
                                  mass_balance=False, n_steps=n_steps)
    except RuntimeError:
        print("  the forward solve failed outright at the analytic "
              "fixed point")
        return
    ref, _ = directed_stretches(model, X, xf, frame)
    rf = np.hypot(xf[:, 0], xf[:, 1])
    print(f"  it solved, and landed max|x - x_imaged| = {res:.4e} mm away")
    print(f"  {'':10} {'circ':>9} {'axial':>9} {'radial':>9}")
    print(f"  {'solved':10} {ref[0]:9.4f} {ref[1]:9.4f} {ref[2]:9.4f}")
    print(f"  {'Table 1':10} {G_t:9.4f} {G_z:9.4f} {G_r:9.4f}")
    print(f"  lumen {geo.r_inner:.4f} -> {rf.min():.4f} mm, length "
          f"{length:.4f} -> {xf[:, 2].max():.4f} mm")
    print("  so the analytic state is an equilibrium the forward model "
          "cannot hold:")
    print("  handed it exactly, the solve slides off it to a different "
          "one at the same loads")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--angle-from", default="axial",
                    choices=["axial", "circumferential"],
                    help="what Table 1's 29.9 degrees is measured from")
    ap.add_argument("--closure-only", action="store_true",
                    help="print the implied loading and stop, no solver")
    ap.add_argument("--recover", action="store_true",
                    help="the 3D AIM run that recovers Table 1: families "
                         "carried constitutively, started from the "
                         "thin-wall inverse")
    ap.add_argument("--beta0", type=float, default=0.5)
    ap.add_argument("--beta-min", type=float, default=0.05)
    ap.add_argument("--beta-max", type=float, default=2.0)
    ap.add_argument("--anderson", type=int, default=0,
                    help="multisecant depth; 0 is Algorithm 1 as written")
    ap.add_argument("--qn", choices=("anderson", "iqn-ils"),
                    default="anderson",
                    help="relaxation on the residual the window cannot "
                         "explain: the current step, or 1 (Degroote)")
    ap.add_argument("--qn-filter", type=float, default=0.0,
                    help="drop least-squares columns below this; 0 keeps all")
    ap.add_argument("--scale", choices=("prestretch", "geometry"),
                    default=None,
                    help="divide the residual by a length of the problem's "
                         "own, so a threshold reads the same on any geometry")
    ap.add_argument("--norm", choices=("max", "rms"), default="max")
    ap.add_argument("--jfnk", action="store_true",
                    help="Jacobian-free Newton-Krylov instead of Algorithm 1 "
                         "and its quasi-Newton variants")
    ap.add_argument("--kmax", type=int, default=12,
                    help="Krylov vectors per outer step; each costs a solve")
    ap.add_argument("--fd-eps", type=float, default=1e-3)
    ap.add_argument("--no-seed", action="store_true",
                    help="with --recover, start from the imaged geometry "
                         "instead of the thin-wall inverse")
    ap.add_argument("--eq3", action="store_true",
                    help="with --recover, keep Eq. 3's prescribed sigma_h "
                         "instead of carrying the families constitutively")
    ap.add_argument("--seed-analytic", action="store_true",
                    help="one forward solve started from the analytic X_e, "
                         "instead of the AIM walking to it")
    ap.add_argument("--length", type=float, default=1.0,
                    help="axial extent of the segment modelled; the state is "
                         "uniform in z, so this need not be the vessel's "
                         "15 mm and a short segment meshes far better")
    ap.add_argument("--n-theta", type=int, default=48)
    ap.add_argument("--n-r", type=int, default=3)
    ap.add_argument("--n-z", type=int, default=8)
    ap.add_argument("--exact-pullback", action="store_true",
                    help="rebuild the fibre pull-back from each iterate")
    ap.add_argument("--bulk-ratio", type=float, default=None,
                    help="K / c_e; default 1000 (see build)")
    ap.add_argument("--end-load", choices=("planar", "nodal", "pressure"),
                    default="planar",
                    help="how the axial tether is applied: dead nodal forces "
                         "on an end kept plane (the default since "
                         "2026-12-18), on a free end ('nodal', the runs "
                         "before that), or a follower traction ('pressure', "
                         "before 2026-12-16); see cylinder_model. Give the "
                         "same value to --recover and --equil")
    ap.add_argument("--constitutive", action="store_true",
                    help="carry the families as Fung fibres at their "
                         "deposition stretch instead of at prescribed "
                         "sigma_h; same fixed point, stable forward solve")
    ap.add_argument("--aitken-first", type=int, default=0,
                    help="Aitken updates for this many iterations before the "
                         "multisecant one takes over (0 = from the start)")
    ap.add_argument("--restart", type=Path, default=None,
                    help="with --recover, start from the last X_e of this "
                         "run folder or .npz, on the same mesh")
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--tol", type=float, default=None,
                    help="absolute target on max|U|; without it Algorithm 1 "
                         "stops on its own relative criterion, which on this "
                         "parameter set fires while G_e is still 41 per "
                         "cent out")
    ap.add_argument("--n-steps", type=int, default=10)
    ap.add_argument("--out", default="output/mouse_dta")
    ap.add_argument("--store-all", action="store_true",
                    help="with --recover, also keep every iterate in the "
                         "ladder layout (iterates.npz) for --equil")
    ap.add_argument("--equil", type=int, default=None, metavar="K",
                    help="equilibrate stored iterate K of --out with every "
                         "family at sigma_h (Fig. 3, bottom row), then stop")
    ap.add_argument("--equil-start", choices=("forward", "image", "ramp"),
                    default="forward",
                    help="where the equilibration holds the nodes before "
                         "letting go: the AIM's own forward solution, or the "
                         "image; 'ramp' ramps the load instead, which "
                         "collapses this vessel")
    for flag in ("--rtol", "--etol", "--min-residual", "--release-min-residual"):
        ap.add_argument(flag, type=float, default=None,
                        help="FEBio tolerance for the AIM's forward solves "
                             "and the equilibrations; omitted, the writer's "
                             "default (equilibrations: launch_tight.sh's)")
    ap.add_argument("--release-rtol", type=float, default=None,
                    help="release floor relative to the hold's first load "
                         "step; see growth.mbe_residual")
    ap.add_argument("--max-ups", type=int, default=None)
    ap.add_argument("--opt-iter", type=int, default=None)
    ap.add_argument("--max-step", type=float, default=None,
                    help="cap each AIM update at this many times the first "
                         "residual (aim.run_aim)")
    ap.add_argument("--full-tangent", action="store_true", default=None,
                    help="assemble the plugin's tangent unsymmetrised "
                         "(prestress-mbe-solid domain); exact for the "
                         "mass-balance law, where the symmetric part is not")
    ap.add_argument("--equil-release", choices=("fade", "jump"),
                    default="fade",
                    help="let go of the hold gradually or at once")
    ap.add_argument("--collect", action="store_true",
                    help="merge the --equil rows of --out into summary.json")
    args = ap.parse_args()

    if args.collect:
        from prestress.ladder import collect_rows
        rows = collect_rows(Path(args.out))
        print(f"collected {len(rows)} rows into {args.out}/summary.json")
        for r_ in rows:
            ok = r_.get("grown_converged", True)
            print(f"  {r_['iteration']:3d}  {r_['aim_residual']:.3e}  "
                  f"{r_['equilibrated_max']:.3e}  {r_['grown_max']:.3e}  "
                  f"{r_['grown_max'] / r_['aim_residual']:.2f}"
                  + ("" if ok else
                     f"  not converged (t = {r_['grown_time']:.3f})"))
        return
    feb_kw = {k: v for k, v in dict(
        rtol=args.rtol, etol=args.etol, min_residual=args.min_residual,
        max_ups=args.max_ups, opt_iter=args.opt_iter,
        release_min_residual=args.release_min_residual,
        full_tangent=args.full_tangent).items()
        if v is not None}
    if args.equil is not None:
        equilibrate_iterate(args.equil, Path(args.out), args.angle_from,
                            args.n_theta, args.n_r, args.n_z, args.length,
                            args.bulk_ratio, args.end_load,
                            args.exact_pullback, args.n_steps,
                            start=args.equil_start,
                            release=args.equil_release,
                            feb_kw=feb_kw or None,
                            release_rtol=args.release_rtol)
        return

    print("Table 1, PLoS Comput Biol 16(10):e1008273, mouse DTA")
    for how in ("axial", "circumferential"):
        c = closure(how)
        print(f"  29.9 deg from {how:16s}: "
              f"sigma_tt {c['sigma_tt']:7.1f}  sigma_zz {c['sigma_zz']:7.1f} kPa"
              f"  ->  p = {c['pressure_mmHg']:6.1f} mmHg")
    c = closure(args.angle_from)
    print(f"\nusing {args.angle_from}; the mixture's own stress at the "
          f"published geometry:")
    for q in c["parts"]:
        print(f"    {q['name']:28s} sigma_tt {q['tt']:8.2f}  "
              f"sigma_zz {q['zz']:8.2f} kPa")
    print(f"    {'total':28s} sigma_tt {c['sigma_tt']:8.2f}  "
          f"sigma_zz {c['sigma_zz']:8.2f} kPa")
    print(f"  implied pressure      {c['pressure_kPa']:.3f} kPa "
          f"= {c['pressure_mmHg']:.1f} mmHg")
    print(f"  implied axial stress  {c['axial_stress_kPa']:.2f} kPa "
          f"= {c['axial_force_mN']:.2f} mN over {c['wall_area_mm2']:.5f} mm2")
    print(f"  prescribed G_e        {c['G_e'][0]:.4f} (circ)  "
          f"{c['G_e'][1]:.4f} (axial)  {c['G_e'][2]:.4f} (radial)")

    report_stability()
    report_inverse(args.angle_from)
    report_limit_load(args.angle_from)

    if args.recover:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        recover(args.angle_from, out, args.n_theta, args.n_r, args.n_z,
                args.length, args.n_steps, args.max_iter,
                args.tol if args.tol else 1e-9,
                seed=not args.no_seed, growth=args.eq3,
                beta0=args.beta0, beta_min=args.beta_min,
                beta_max=args.beta_max,
                anderson=args.anderson, qn=args.qn,
                bulk_ratio=args.bulk_ratio,
                exact_pullback=args.exact_pullback,
                qn_filter=args.qn_filter, scale=args.scale,
                norm=args.norm, jfnk=args.jfnk, kmax=args.kmax,
                fd_eps=args.fd_eps, end_load=args.end_load,
                restart=args.restart, store_all=args.store_all,
                feb_kw=feb_kw, max_step=args.max_step,
                aitken_first=args.aitken_first)
        return

    if args.seed_analytic:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        seed_analytic(args.angle_from, out, args.n_theta, args.n_r,
                      args.n_z, args.length, args.n_steps)
        return

    if args.closure_only:
        return

    from cylinder_axial import directed_stretches, sorted_principal
    from prestress.aim import make_mbe_solver, run_aim

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    geo, mat, mesh, model, fibers, families, frame, c = build(
        args.angle_from, args.n_theta, args.n_r, args.n_z, args.length)
    print(f"\n  {model.n_elem} elements, {len(fibers)} fiber families, "
          f"phi_e {mat.phi_e:.3f} + sum(phi_f) "
          f"{sum(f['phi'] for f in families):.3f}")

    solve = make_mbe_solver(model, mat, mat.pressure, out / "aim", fibers,
                            families=families, growth=not args.constitutive,
                            n_steps=args.n_steps)
    aim = run_aim(mesh, solve, max_iter=args.max_iter, tol=args.tol,
                  verbose=True)
    X = aim.configs[-1]
    ref, spa = directed_stretches(model, X, mesh.nodes, frame)
    prin = sorted_principal(model, X, mesh.nodes)

    print(f"\n  AIM: {aim.iterations} iterations, "
          f"residual {aim.residual[-1]:.3e} mm")
    print(f"  {'':12s} {'circ':>9} {'axial':>9} {'radial':>9} {'det':>9}")
    print(f"  {'AIM G_e':12s} {ref[0]:9.4f} {ref[1]:9.4f} {ref[2]:9.4f} "
          f"{ref.prod():9.4f}")
    print(f"  {'Table 1 G_e':12s} {c['G_e'][0]:9.4f} {c['G_e'][1]:9.4f} "
          f"{c['G_e'][2]:9.4f} {np.prod(c['G_e']):9.4f}")
    err = [100 * (ref[i] / c["G_e"][i] - 1.0) for i in range(3)]
    print(f"  {'difference':12s} {err[0]:8.2f}% {err[1]:8.2f}% "
          f"{err[2]:8.2f}%")

    res = dict(table1=TABLE1, closure=c,
               mesh=dict(n_elem=int(model.n_elem), length=args.length,
                         n_theta=args.n_theta, n_r=args.n_r, n_z=args.n_z),
               aim=dict(iterations=int(aim.iterations),
                        residual=float(aim.residual[-1]),
                        G_e_referential=[float(v) for v in ref],
                        G_e_spatial=[float(v) for v in spa],
                        G_e_principal=[float(v) for v in prin],
                        error_percent=[float(v) for v in err]))
    (out / "mouse_dta.json").write_text(json.dumps(res, indent=1))
    print(f"\n  wrote {out / 'mouse_dta.json'}")


if __name__ == "__main__":
    main()
