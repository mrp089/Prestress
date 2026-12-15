#!/usr/bin/env python3
"""Why Table 1's equilibrated state exists but cannot be marched to.

Table 1 is a genuine solution of the equilibrium equations: its own
constituent stresses at its own geometry need 104.4 mmHg to hold them,
which is mouse blood pressure.  It is nonetheless unreachable by the AIM's
forward solve under Eq. 3, and the reason is not the solver.

The AIM's forward map ``S(X)`` is defined by continuation: ramp the load
from nothing, Newton at each increment.  Continuation can only land on
*stable* equilibria.  Under Eq. 3 the families hold a fixed Cauchy stress
and contribute no stiffness, the pressure-stretch curve turns over, and
Table 1 sits on the falling branch behind a limit point.  At the target
pressure the same wall has a second, stable root at a fifth of the radius,
and that is what a pressure ramp finds -- in 3D, by collapsing the mesh.

Carrying the families constitutively restores their stiffness.  The curve
becomes monotone, the limit point disappears, and the same state becomes
the unique stable root.  Nothing about the state changed; what changed is
whether a forward solve can reach it.

    python scripts/plot_limit_point.py [--png]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

KPA_MMHG = 7.50062


def curves(name: str = "mouse"):
    import mouse_dta as m

    st = m.mouse_state() if name == "mouse" else m.manuscript_state()
    G, lz = st["G"], st["G"][1]
    fam = m.families_of("axial")

    def eq3(lt):
        return m.wall_response(lt, lz, st["mu"], st["fib"],
                               st["r_e"], st["h_e"], G)[0]

    def consti(lt):
        lr = 1.0 / (lt * lz)
        s_tt = st["mu"] * (lt ** 2 - lr ** 2)
        for f in fam:
            vt, vz = (lt / G[0]) * f["n_t"], (lz / G[1]) * f["n_z"]
            n = np.hypot(vt, vz)
            s_tt += f["phi"] * m.fiber_stress(
                f["c1"], f["c2"], f["lam_dep"] * n) * (vt / n) ** 2
        return s_tt * (st["h_e"] * lr) / (st["r_e"] * lt)

    lt = np.linspace(0.25, 2.5, 6001)
    return dict(name=st["name"], lt=lt, G=G,
                eq3=np.array([eq3(t) for t in lt]),
                consti=np.array([consti(t) for t in lt]),
                P=eq3(G[0]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--out", type=Path,
                    default=Path("output/fig_limit_point.pdf"))
    args = ap.parse_args()

    import matplotlib.pyplot as plt
    from prestress.plotstyle import save, txt, use

    use()
    c = curves("mouse")
    lt, P = c["lt"], c["P"]

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(lt, c["eq3"] * KPA_MMHG, "-", color="#d62728", lw=1.6,
            label=r"Eq.\ 3: families hold $\sigma_h$")
    ax.plot(lt, c["consti"] * KPA_MMHG, "-", color="black", lw=1.6,
            label=txt("families carried constitutively"))
    ax.axhline(P * KPA_MMHG, ls=":", color="0.45", lw=1.1,
               label=r"$p = 104.4$ mmHg")

    i = int(np.argmax(c["eq3"]))
    ax.plot([lt[i]], [c["eq3"][i] * KPA_MMHG], "v", color="#d62728", ms=7,
            zorder=6)
    ax.annotate(txt("limit point"), (lt[i], c["eq3"][i] * KPA_MMHG),
                textcoords="offset points", xytext=(6, 6), fontsize=7,
                color="#d62728")

    # the two roots at the target pressure
    d = c["eq3"] - P
    for j in np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]:
        ax.plot([lt[j]], [P * KPA_MMHG], "o", mfc="white", mec="#d62728",
                ms=6, zorder=7)
    ax.plot([c["G"][0]], [P * KPA_MMHG], "o", color="black", ms=6, zorder=8)
    ax.annotate(txt("Table 1"), (c["G"][0], P * KPA_MMHG),
                textcoords="offset points", xytext=(6, -12), fontsize=7)

    ax.set_xlabel(r"elastin stretch  $\lambda_\theta$")
    ax.set_ylabel(r"luminal pressure  $[\mathrm{mmHg}]$")
    ax.set_ylim(0, 300)
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
    fig.tight_layout()
    save(fig, args.out, png=args.png)

    print(f"\n  {c['name']}: target p = {P:.4f} kPa "
          f"({P * KPA_MMHG:.1f} mmHg) at lam_t = {c['G'][0]:.4f}")
    print(f"  Eq. 3   peak {c['eq3'].max() * KPA_MMHG:6.1f} mmHg at "
          f"lam_t = {lt[int(np.argmax(c['eq3']))]:.4f}")
    print(f"  constit peak {c['consti'].max() * KPA_MMHG:6.1f} mmHg "
          f"(monotone over the range)" )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
