#!/usr/bin/env python3
"""The AIM reduced to the thin-walled cylinder, where the answer is known.

The objection is a fair one: the AIM and pfaller24's thin-wall root-find
pose the same question, so if the root-find has a unique answer the AIM
ought to find it, and blaming FEBio, the mesh or the stopping rule is
evading the point.  This script removes all three.  The wall is two degrees
of freedom, the forward solve is an ``fsolve`` on two equations, and the
only thing left of the method is its structure:

    X^{k+1} = X^k - beta (S(X^k) - x) ,

with ``S`` the forward solve -- reference in, deformed configuration out --
exactly as Algorithm 1 has it.

Two routes to the same state are compared.  ``inverse`` solves the
equilibrium equations for the prestretch directly, which is the root-find
run backwards and is what succeeds.  ``aim`` wraps the forward solve in the
fixed-point iteration.  They agree on the equations; they differ only in
which variable is being solved for, and that turns out to be the whole
difference.

    python scripts/thinwall_aim.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def wall(angle_from: str = "axial"):
    """The published mixture as a two-degree-of-freedom wall."""
    from mouse_dta import TABLE1, closure, families_of, fiber_stress  # noqa

    t, c = TABLE1, closure(angle_from)
    g = t["geometry_mm"]
    fib = [(f["phi"] * fiber_stress(f["c1"], f["c2"], f["lam_dep"]),
            f["n_t"], f["n_z"]) for f in families_of(angle_from)]
    return dict(
        mu=t["mass_fractions"]["e"] * t["elastic"]["c_e"],
        fib=fib,
        law=[(f["phi"], f["c1"], f["c2"], f["lam_dep"])
             for f in families_of(angle_from)],
        r=g["a_o"] + 0.5 * g["h_o"], h=g["h_o"], L=1.0,
        P=c["pressure_kPa"], Sz=c["axial_stress_kPa"],
        G=(c["G_e"][0], c["G_e"][1]),
    )


def pullback(w, R, L):
    """In vivo fibre directions carried back to the reference ``(R, L)``.

    The material directions live on the reference, and the forward model
    convects them, ``n = F M / |F M|``.  Table 1 gives the angle in vivo, so
    the field the model must be handed is the pull-back.  The AIM has to
    redo this at every iterate, because the reference moves.
    """
    Ft, Fz = w["r"] / R, w["L"] / L
    out = []
    for s, nt, nz in w["fib"]:
        mt, mz = nt / Ft, nz / Fz
        n = np.hypot(mt, mz)
        out.append((s, mt / n, mz / n))
    return out


def equilibrium(lam, w, R, L, H, M, t, growth=True):
    """Out-of-balance of the wall at stretch ``lam`` and load factor ``t``.

    Elastin is constitutive and carries whatever the deformation gives it;
    the families carry their prescribed Cauchy stress, ramped by ``t``
    along with the loads, which is how the forward model is written.
    """
    lt, lz = lam
    lr = 1.0 / (lt * lz)
    s_tt = w["mu"] * (lt ** 2 - lr ** 2)
    s_zz = w["mu"] * (lz ** 2 - lr ** 2)
    Ft, Fz = w["r"] / R, w["L"] / L
    for k, (s, mt, mz) in enumerate(M):
        vt, vz = lt * mt, lz * mz
        n2 = vt * vt + vz * vz
        if growth:
            sig = t * s
        else:
            # carried constitutively: the family is a Fung fibre at the
            # elastic stretch G_f |F M| / |F_o M|, which is exactly its
            # deposition stretch when the solve sits on the imaged
            # geometry, and stiffens either side of it
            from mouse_dta import fiber_stress
            phi, c1, c2, Gf = w["law"][k]
            lam_o = np.hypot(Ft * mt, Fz * mz)
            sig = phi * fiber_stress(c1, c2, Gf * np.sqrt(n2) / lam_o)
        s_tt += sig * vt * vt / n2
        s_zz += sig * vz * vz / n2
    p = s_tt * (H * lr) / (R * lt)
    return np.array([p - t * w["P"], (s_zz - 0.5 * p) - t * w["Sz"]])


def forward(w, R, L, n_steps: int = 60, growth=True):
    """``S(X)``: ramp the loads on the reference ``(R, L)``, return ``(r, l)``.

    This is the black box of Algorithm 1, and it is deliberately solved the
    way a finite element code solves it -- continuation in the load from
    nothing, Newton at each increment from the previous one -- because that
    is what determines which equilibrium is found when there is more than
    one.
    """
    from scipy.optimize import fsolve

    V = 2.0 * np.pi * w["r"] * w["h"] * w["L"]
    H = V / (2.0 * np.pi * R * L)
    M = pullback(w, R, L)
    lam = np.array([1.0, 1.0])
    for t in np.linspace(0.0, 1.0, n_steps + 1)[1:]:
        sol, _, ok, _m = fsolve(equilibrium, lam, args=(w, R, L, H, M, t, growth),
                                full_output=True)
        if ok != 1 or not np.all(np.isfinite(sol)) or np.any(sol <= 0.0):
            return None, float(t)
        lam = sol
    return np.array([R * lam[0], L * lam[1]]), 1.0


def run_aim(w, beta0: float = 0.5, max_iter: int = 60, tol: float = 1e-10,
            aitken: bool = True, verbose: bool = True, growth: bool = True,
            X0=None):
    """Algorithm 1 on the two-degree-of-freedom wall."""
    target = np.array([w["r"], w["L"]])
    X = target.copy() if X0 is None else np.array(X0, float)
    beta, U_prev = beta0, None
    for k in range(1, max_iter + 1):
        x, reached = forward(w, X[0], X[1], growth=growth)
        if x is None:
            if verbose:
                print(f"  {k:3d}:  forward solve lost it at load factor "
                      f"{reached:.4f}")
            return X, None, k
        U = x - target
        r = float(np.abs(U).max())
        if verbose and (k <= 6 or k % 10 == 0):
            print(f"  {k:3d}:  max|U| = {r:.6e}   R = {X[0]:.5f}   "
                  f"L = {X[1]:.5f}   beta = {beta:+.4f}")
        if r < tol:
            return X, r, k
        if aitken and U_prev is not None:
            d = U - U_prev
            den = float(d @ d)
            if den > 0.0:
                beta = -beta * float(U_prev @ d) / den
                beta = float(np.clip(beta, -2.0, 2.0))
        X = X - beta * U
        U_prev = U
        if np.any(X <= 0.0):
            if verbose:
                print(f"  {k:3d}:  iterate left the feasible set, X = {X}")
            return X, None, k
    return X, float(np.abs(U).max()), max_iter


def count_roots(w, R, L, n=40, lo=0.1, hi=6.0):
    """Every equilibrium of the forward problem at full load, by multistart.

    This is the question the AIM's black box is asked, and the answer is
    what decides whether the method can work: at the analytic reference
    there are two, and the one the method needs is not the one load
    continuation selects; at the imaged geometry, where Algorithm 1 starts,
    there are none at all.
    """
    from scipy.optimize import fsolve

    V = 2.0 * np.pi * w["r"] * w["h"] * w["L"]
    H = V / (2.0 * np.pi * R * L)
    M = pullback(w, R, L)
    found = []
    for lt in np.geomspace(lo, hi, n):
        for lz in np.geomspace(lo, hi, n):
            sol, _, ok, _m = fsolve(equilibrium, [lt, lz],
                                    args=(w, R, L, H, M, 1.0),
                                    full_output=True)
            if ok != 1 or np.any(sol <= 0.0):
                continue
            if np.abs(equilibrium(sol, w, R, L, H, M, 1.0)).max() > 1e-8:
                continue
            if not any(np.allclose(sol, f, rtol=1e-5) for f in found):
                found.append(sol)
    return sorted(found, key=lambda a: a[0])


def main() -> None:
    from scipy.optimize import fsolve

    w = wall()
    target = np.array([w["r"], w["L"]])
    R_true, L_true = w["r"] / w["G"][0], w["L"] / w["G"][1]
    print("thin-walled mouse DTA, two degrees of freedom, no mesh and no "
          "FEBio")
    print(f"  imaged      mid-radius {w['r']:.5f} mm, length {w['L']:.5f} mm")
    print(f"  loads       {w['P']:.4f} kPa, {w['Sz']:.2f} kPa")
    print(f"  the answer  R = {R_true:.5f}, L = {L_true:.5f}  "
          f"(G_e = {w['G'][0]:.3f}, {w['G'][1]:.3f})")

    print("\ninverse: solve the equilibrium equations for the reference")
    V = 2.0 * np.pi * w["r"] * w["h"] * w["L"]

    def inv(Z):
        R, L = Z
        H = V / (2.0 * np.pi * R * L)
        M = pullback(w, R, L)
        return equilibrium((w["r"] / R, w["L"] / L), w, R, L, H, M, 1.0)

    sol = fsolve(inv, target, full_output=True)[0]
    print(f"  R = {sol[0]:.5f}, L = {sol[1]:.5f}   "
          f"G_e = ({w['r'] / sol[0]:.5f}, {w['L'] / sol[1]:.5f})   "
          f"|residual| = {np.abs(inv(sol)).max():.2e}")

    print("\nforward solve at that reference, by load continuation:")
    x, reached = forward(w, sol[0], sol[1])
    if x is None:
        print(f"  lost the solution at load factor {reached:.4f}")
    else:
        print(f"  returns r = {x[0]:.5f}, L = {x[1]:.5f}  against the "
              f"imaged {w['r']:.5f}, {w['L']:.5f}")
        print(f"  max|U| = {np.abs(x - target).max():.4e} mm")

    print("\nhow many equilibria does the forward problem have at full "
          "load?")
    for tag, (R, L) in (("the analytic X_e", (R_true, L_true)),
                        ("the imaged geometry, where Algorithm 1 starts",
                         (w["r"], w["L"]))):
        rr = count_roots(w, R, L)
        print(f"  {tag}: {len(rr)}")
        for f in rr:
            print(f"      lambda = ({f[0]:.5f}, {f[1]:.5f})  ->  "
                  f"r = {R * f[0]:.5f} mm, L = {L * f[1]:.5f} mm")

    for beta0, aitken in ((0.5, True), (1.0, False), (0.1, False)):
        tag = "Aitken" if aitken else f"fixed beta = {beta0}"
        print(f"\nAIM, {tag}:")
        X, r, k = run_aim(w, beta0=beta0, aitken=aitken)
        if r is None:
            print(f"  stopped after {k} iterations at R = {X[0]:.5f}, "
                  f"L = {X[1]:.5f}")
        else:
            print(f"  {k} iterations, max|U| = {r:.3e}, R = {X[0]:.5f}, "
                  f"L = {X[1]:.5f}")
            print(f"  G_e = ({w['r'] / X[0]:.5f}, {w['L'] / X[1]:.5f}) "
                  f"against ({w['G'][0]:.5f}, {w['G'][1]:.5f})")


if __name__ == "__main__":
    main()
