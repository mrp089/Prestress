#!/usr/bin/env python3
"""Does the 3D cylinder converge, and to which of the two references?

Table 1's ``G_e_theta = 1.90`` is a thin-wall number; ``scripts/thickwall.py``
solves the same wall without that approximation.  The 3D runs sit about
1.7 per cent below the first and within a tenth of a per cent of the
second, which is an assertion until the mesh is refined underneath it.

Two panels, because the two questions are different:

left    ``lam_theta(r)`` against the analytic profile.  This wall spans
        34 per cent from lumen to adventitia, so the question is not
        whether one number is right but whether the mesh resolves a
        gradient at all.
right   the error at mid-wall against ``n_r``, measured from each
        reference in turn.  Convergence to the thick-wall solution shows
        as a falling line; the distance to Table 1 is flat, because the
        thin-wall approximation is not a resolution the mesh can buy.

    python scripts/plot_mesh_convergence.py [--png]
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

RUNS = "output/mesh_nr*"
LBL = r"$G_{e,\theta}$"


def analytic():
    from thickwall import solve, wall
    w = wall("axial")
    st = solve(w)
    r_mid = 0.5 * (w["r_i"] + w["r_o"])
    return dict(r=st["r"], lam=st["lam_t"], r_mid=r_mid,
                mid=float(np.interp(r_mid, st["r"], st["lam_t"])),
                thin=w["G_thin"][0], r_i=w["r_i"], r_o=w["r_o"])


def runs():
    out = []
    for p in sorted(Path(".").glob(f"{RUNS}/recover.json")):
        d = json.loads(p.read_text())
        if "profile" not in d:
            print(f"  {p.parent.name}: no profile stored, skipped")
            continue
        out.append(dict(name=p.parent.name, n_r=d["mesh"]["n_r"],
                        n_elem=d["mesh"]["n_elem"],
                        residual=d["aim"]["residual"],
                        median=d["aim"]["G_e_referential"][0],
                        r=np.array(d["profile"]["radius"]),
                        lam=np.array(d["profile"]["lam_theta"])))
    return sorted(out, key=lambda r: r["n_r"])


def at_mid(run, r_mid):
    """The run's circumferential stretch at mid-wall.

    One radial layer cannot be interpolated, so it stands for itself; this
    is why n_r = 1 is on the plot but carries no order estimate.
    """
    if len(run["r"]) == 1:
        return float(run["lam"][0])
    # average the layers at each radius first: elements at the same radius
    # differ only by discretisation noise
    uniq = np.unique(np.round(run["r"], 9))
    lam = np.array([run["lam"][np.isclose(run["r"], u)].mean() for u in uniq])
    return float(np.interp(r_mid, uniq, lam))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--out", type=Path,
                    default=Path("output/fig_mesh_convergence.pdf"))
    args = ap.parse_args()

    import matplotlib.pyplot as plt
    from prestress.plotstyle import save, txt, use

    use()
    a = analytic()
    rs = runs()
    if not rs:
        print("no runs with a stored profile yet")
        return 1

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.0, 3.6))

    # ---- left: the profile ------------------------------------------
    axL.plot(a["r"], a["lam"], "-", color="black", lw=1.6, zorder=5,
             label=txt("thick-wall analytic"))
    axL.axhline(a["thin"], ls="--", color="#d62728", lw=1.2, zorder=4,
                label=txt("Table 1 (thin wall)"))
    cmap = plt.get_cmap("viridis")
    for i, run in enumerate(rs):
        c = cmap(0.1 + 0.75 * i / max(len(rs) - 1, 1))
        axL.plot(run["r"], run["lam"], "o-", ms=3.2, lw=0.9, color=c,
                 alpha=0.9, label=txt(f"$n_r$ = {run['n_r']}"))
    axL.set_xlabel(txt(r"radius in the imaged wall  $[\mathrm{mm}]$"))
    axL.set_ylabel(txt(LBL))
    axL.grid(True, alpha=0.25, lw=0.5)
    axL.legend(fontsize=6, ncol=2, loc="upper right", framealpha=0.9)

    # ---- right: convergence at mid-wall -----------------------------
    n_r = np.array([r["n_r"] for r in rs], float)
    mid = np.array([at_mid(r, a["r_mid"]) for r in rs])
    e_thick = np.abs(mid - a["mid"])
    e_thin = np.abs(mid - a["thin"])

    axR.loglog(n_r, e_thick, "o-", color="black", ms=4,
               label=txt("from the thick-wall solution"))
    axR.loglog(n_r, e_thin, "s--", color="#d62728", ms=4,
               label=txt("from Table 1 (thin wall)"))
    # second-order reference, anchored on the finest point that has one
    if len(n_r) >= 3 and e_thick[-1] > 0:
        ref = e_thick[-1] * (n_r[-1] / n_r) ** 2
        axR.loglog(n_r, ref, ":", color="0.55", lw=1.0,
                   label=txt(r"second order"))
    axR.set_xlabel(txt(r"elements through the wall  $n_r$"))
    axR.set_ylabel(txt(r"$|\Delta G_{e,\theta}|$"))
    axR.grid(True, which="both", alpha=0.25, lw=0.5)
    axR.legend(fontsize=6, loc="lower left", framealpha=0.9)

    fig.tight_layout()
    save(fig, args.out, png=args.png)

    # ---- the numbers the figure stands on ---------------------------
    print(f"\n  analytic: mid-wall {a['mid']:.4f}, "
          f"Table 1 thin-wall {a['thin']:.4f}")
    print(f"  {'n_r':>4} {'elems':>6} {'residual':>10} {'mid':>8} "
          f"{'vs thick':>9} {'vs thin':>9}")
    for run, m, et, en in zip(rs, mid, e_thick, e_thin):
        print(f"  {run['n_r']:4d} {run['n_elem']:6d} {run['residual']:10.3e} "
              f"{m:8.4f} {100 * (m / a['mid'] - 1):+8.2f}% "
              f"{100 * (m / a['thin'] - 1):+8.2f}%")
    if len(rs) >= 2:
        print("\n  observed order between successive meshes:")
        for i in range(1, len(rs)):
            if e_thick[i] <= 0 or e_thick[i - 1] <= 0:
                continue
            q = np.log(e_thick[i - 1] / e_thick[i]) / np.log(n_r[i] / n_r[i - 1])
            print(f"    n_r {rs[i-1]['n_r']:2d} -> {rs[i]['n_r']:2d}: {q:5.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
