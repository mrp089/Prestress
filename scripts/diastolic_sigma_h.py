#!/usr/bin/env python3
"""What would Gebauer's mixture have to look like to be homeostatic here?

Their parameters describe a myocardium that is at mechanobiological
equilibrium in a *systolic* left ventricle at 120 mmHg with active tone on.
This mesh is at diastasis.  The question is not whether the numbers are
right -- they are, for the state they were calibrated at -- but which of
them would have to move, and how far, for the same mixture to be
homeostatic at the state we are actually loading.

    python scripts/diastolic_sigma_h.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prestress.heart import DIASTASIS_PRESSURE_MMHG, MMHG_TO_KPA
from prestress.params import GEBAUER23, GEBAUER23_RHO0


def sigma_of_lambda(c, rho0: float, lam: float) -> float:
    """Their Eq. 5 homeostatic Cauchy stress at deposition stretch ``lam``."""
    i4 = lam * lam
    return (2.0 * c.density(rho0) * i4 * c.a * (i4 - 1.0)
            * np.exp(c.b * (i4 - 1.0) ** 2) * 1e-3)


def laplace(p_kpa: float, r_mm: float, h_mm: float):
    """Wall stress a thin shell of this shape needs to balance ``p``."""
    return p_kpa * r_mm / (2.0 * h_mm), p_kpa * r_mm / h_mm


def main() -> None:
    rho = GEBAUER23_RHO0
    myo, col = GEBAUER23["myocytes"], GEBAUER23["collagen"]
    s_myo = sigma_of_lambda(myo, rho, myo.lam_h)
    s_col = sigma_of_lambda(col, rho, col.lam_h)
    total = s_myo + 4 * s_col

    # measured on eva.vtu: LV cavity 125.5 mL -> equivalent sphere radius,
    # median wall thickness from endocardium to the nearest epicardial node
    r, h = 31.1, 6.2
    p = DIASTASIS_PRESSURE_MMHG["LV"] * MMHG_TO_KPA
    sph, cyl = laplace(p, r, h)

    print(f"LV at diastasis: p = {DIASTASIS_PRESSURE_MMHG['LV']:.0f} mmHg "
          f"= {p:.3f} kPa, r = {r} mm, h = {h} mm")
    print(f"  wall stress needed   {sph:.2f} kPa (spherical) .. "
          f"{cyl:.2f} kPa (cylindrical)")
    print(f"  prescribed fibre     {total:.2f} kPa "
          f"(myocyte {s_myo:.3f} + 4 x collagen {s_col:.3f})")
    print(f"  -> too high by       {total / cyl:.1f}x .. {total / sph:.1f}x")
    print(f"  and that is with the active tone off; it would add "
          f"{26.73:.2f} kPa more\n")

    # The fibres cannot carry more than the wall needs, or elastin is left in
    # compression.  Give them a share and see what each lever would have to do.
    for share in (0.5, 0.7):
        target = share * cyl
        print(f"if the fibres are to carry {share:.0%} of the cylindrical "
              f"estimate, i.e. {target:.2f} kPa:")
        scale = target / total
        print(f"  scale every sigma_h by      {scale:.3f} "
              f"(1/{1 / scale:.1f})")
        for name, c in (("myocyte", myo), ("collagen", col)):
            s_target = (target * (s_myo / total) if name == "myocyte"
                        else target * (s_col / total))
            f = lambda L, c=c, t=s_target: sigma_of_lambda(c, rho, L) - t
            lam = brentq(f, 1.0 + 1e-9, c.lam_h)
            print(f"  {name:9s} lam_h {c.lam_h:.4f} -> {lam:.4f}   "
                  f"(sigma_h {sigma_of_lambda(c, rho, c.lam_h):.3f} -> "
                  f"{s_target:.3f} kPa)")
        print(f"  or divide every stiffness a by {1 / scale:.1f}, or the "
              f"mass fractions xi by {1 / scale:.1f}\n")


if __name__ == "__main__":
    main()
