#!/usr/bin/env python3
"""Does the 3D cylinder converge, and to which of the three references?

Three, because two of them were wrong for most of this study and the
difference between them was larger than the error being measured.

``Table 1``        ``G_e_theta = 1.90``, a thin-wall number.  No mesh can
                   converge to a constant, because the wall's deposition
                   stretch runs from 2.23 at the lumen to 1.66 at the
                   adventitia.  What it can be held to is the mean, and
                   there the thick wall gives 1.8934 -- Table 1 to 0.35
                   per cent, with the gradient on top of it.  Latorre's
                   pressure is kept as quoted; re-closing thick-walled to
                   land on 1.90 exactly would need 105.02 mmHg against
                   their 104.36, which is fitting the benchmark to the
                   answer.
``incompressible`` ``scripts/thickwall.py`` without a volumetric penalty.
                   The FEM carries FEBio's ``U(J) = K/2 (ln J)^2``, so at
                   the default ``K/c_e = 1000`` this reference sits 0.27
                   per cent away from the wall the FEM is actually solving.
``penalised``      the same inverse at the run's own ``K``.  This is the
                   one to measure against, and the only one the mesh can
                   be expected to reach.

Two panels:

left    ``lam_theta(r)`` against the analytic profile, as shell means over
        ``z < L/4``.  The far end carries the axial tether and its own
        boundary layer, so the comparison is made where the state is
        uniform.
right   the error against ``n_r``.  The two thick-wall references are
        compared by RMS over the shells; Table 1 is compared by the
        profile's annulus-weighted mean, because an RMS against a single
        number would be measuring the wall's own gradient -- 8 per cent,
        none of it something a mesh can remove.  Convergence shows as a
        falling line; the distance to Table 1 is flat, and is 0.5 per
        cent rather than 8.  That series is a distance, not a
        convergence, and it is not monotone: at ``n_r = 2`` the two
        shells' mean crosses 1.90 on its way past and the curve dips to
        0.014 per cent.  Coarse agreement by accident, not a mesh doing
        better -- from ``n_r = 4`` on it settles towards the thick
        wall's own 0.35 per cent.

The runs this reads refine ``n_r`` alone, on a mesh the other two
directions justify: ``n_theta = 192`` and ``n_z = 6``, picked from sweeps
that varied each on its own.  Those sweeps separated the two errors.
``lam_theta``'s is radial -- refine the circumference eightfold and it
does not fall, it settles at 0.169 per cent -- while ``lam_z``'s is
circumferential, tracking the inscribed polygon's chord deficit at about
1.3 times it.  So this sequence is a radial study and nothing else, and
``lam_z`` bears that out: it sits at +0.023 per cent at every level and
sixteenfold radial refinement does not move it.

The axial tether is carried as a resultant rather than a follower
traction (see ``cylinder_model``).  With the follower form the sequence
plateaued near a quarter of a per cent and the AIM residual stalled at
2-8e-4 mm; both were the end load, not the mesh.

Nine profiles is more than the left panel can carry legibly, so it draws
``PROFILES``; the right panel carries all of them.

    python scripts/plot_mesh_convergence.py [--png] [--runs GLOB]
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

RUNS = "output/cyl_rad*"
PROFILES = (2, 4, 8, 16, 32)   # which ones the left panel draws
LBL = r"$G_{e,\theta}$"


def analytic(bulk: float | None):
    """The thick-wall inverse, with and without the FEM's own penalty."""
    from thickwall import CE_EQ11, solve, wall

    w = wall("axial")
    inc = solve(w)
    pen = inc if bulk is None else solve(w, K=bulk * CE_EQ11)
    r_mid = 0.5 * (w["r_i"] + w["r_o"])
    return dict(
        r=pen["r"], lam=pen["lam_t"], lam_inc=inc["lam_t"],
        r_mid=r_mid,
        mean=float(np.trapezoid(pen["lam_t"] * pen["r"], pen["r"])
                   / np.trapezoid(pen["r"], pen["r"])),
        mid=float(np.interp(r_mid, pen["r"], pen["lam_t"])),
        mid_inc=float(np.interp(r_mid, inc["r"], inc["lam_t"])),
        thin=w["G_thin"][0], r_i=w["r_i"], r_o=w["r_o"], bulk=bulk,
        lam_z=float(pen["lam_z"]),
    )


def shells(d: dict):
    """Shell means of ``lam_theta(r)`` over the uniform part of the segment.

    Binned into ``n_r`` equal-width radial bins rather than by distinct
    radius: in the AIM reference the elements of one layer sit at slightly
    different radii, so rounding to a tolerance invents thousands of bins.
    """
    r = np.array(d["profile"]["radius"])
    lam = np.array(d["profile"]["lam_theta"])
    z = np.array(d["profile"]["z"])
    m = z < d["mesh"]["length"] / 4.0
    r, lam = r[m], lam[m]

    n_r = d["mesh"]["n_r"]
    if n_r == 1:
        return np.array([r.mean()]), np.array([lam.mean()])
    edges = np.linspace(r.min(), r.max() * (1 + 1e-12), n_r + 1)
    idx = np.clip(np.digitize(r, edges) - 1, 0, n_r - 1)
    keep = [i for i in range(n_r) if (idx == i).any()]
    return (np.array([r[idx == i].mean() for i in keep]),
            np.array([lam[idx == i].mean() for i in keep]))


def runs(glob: str):
    out = []
    for p in sorted(Path(".").glob(f"{glob}/recover.json")):
        d = json.loads(p.read_text())
        if "profile" not in d:
            print(f"  {p.parent.name}: no profile stored, skipped")
            continue
        r, lam = shells(d)
        out.append(dict(name=p.parent.name, n_r=d["mesh"]["n_r"],
                        n_elem=d["mesh"]["n_elem"],
                        bulk=d.get("bulk_ratio", 1000.0),
                        end_load=d.get("end_load", "pressure"),
                        residual=d["aim"]["residual"],
                        lam_z=d["aim"]["G_e_referential"][1],
                        r=r, lam=lam))
    return sorted(out, key=lambda r: r["n_r"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--runs", default=RUNS, help=f"glob; default {RUNS}")
    ap.add_argument("--out", type=Path,
                    default=Path("output/fig_mesh_convergence.pdf"))
    args = ap.parse_args()

    import matplotlib.pyplot as plt
    from prestress.plotstyle import save, txt, use

    use()
    rs = runs(args.runs)
    if not rs:
        print(f"no runs with a stored profile under {args.runs}")
        return 1

    bulks = {r["bulk"] for r in rs}
    if len(bulks) > 1:
        print(f"  warning: mixed bulk ratios {sorted(bulks)}; the reference "
              f"is taken at {min(bulks):g} and the others are mismeasured")
    a = analytic(min(bulks))

    ends = {r["end_load"] for r in rs}
    if ends != {"nodal"}:
        print(f"  warning: end loads {sorted(ends)}; a follower traction "
              f"carries sigma times the *deformed* annulus, so those runs "
              f"are not solving the problem the reference poses")

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.0, 3.6))

    # ---- left: the profile ------------------------------------------
    axL.plot(a["r"], a["lam"], "-", color="black", lw=1.6, zorder=5,
             label=txt("thick wall, same penalty"))
    axL.axhline(a["thin"], ls="--", color="#d62728", lw=1.2, zorder=4,
                label=txt("Table 1 (thin wall)"))
    axL.axhline(a["mean"], ls=":", color="#7f3f3f", lw=1.2, zorder=4,
                label=txt("thick-wall annulus mean"))
    cmap = plt.get_cmap("viridis")
    shown = [r for r in rs if r["n_r"] in PROFILES] or rs
    for i, run in enumerate(shown):
        c = cmap(0.1 + 0.75 * i / max(len(shown) - 1, 1))
        axL.plot(run["r"], run["lam"], "o-", ms=3.2, lw=0.9, color=c,
                 alpha=0.9, label=rf"$n_r = {run['n_r']}$")
    axL.set_xlabel(txt("radius in the imaged wall  ") + r"$[\mathrm{mm}]$")
    axL.set_ylabel(LBL)
    axL.grid(True, alpha=0.25, lw=0.5)
    axL.legend(fontsize=6, ncol=2, loc="upper right", framealpha=0.9)

    # ---- right: convergence -----------------------------------------
    n_r = np.array([r["n_r"] for r in rs], float)

    def area_mean(r, lam) -> float:
        """Annulus-weighted mean of a profile sampled at ``r``."""
        return float(np.trapezoid(lam * r, r) / np.trapezoid(r, r))

    def rms(run, ref) -> float:
        """Per cent RMS over the shells.

        Not the mid-wall value: ``lam_theta(r)`` falls by 34 per cent across
        this wall and is strongly convex, so interpolating it between shell
        centres carries an error of its own -- 0.35 per cent at n_r = 4,
        twice the discretisation error being measured.
        """
        return float(100 * np.sqrt((((run["lam"] - ref) / ref) ** 2).mean()))

    e_pen = np.array([rms(r, np.interp(r["r"], a["r"], a["lam"])) for r in rs])
    e_inc = np.array([rms(r, np.interp(r["r"], a["r"], a["lam_inc"]))
                      for r in rs])
    # Not the RMS: Table 1 quotes one number for a wall whose deposition
    # stretch runs from 2.23 at the lumen to 1.66 at the adventitia, so an
    # RMS against it measures the gradient and calls it error -- 8 per cent,
    # none of which any mesh can remove.  What the single number can be held
    # to is the profile's annulus-weighted mean.
    means = np.array([area_mean(r["r"], r["lam"]) for r in rs])
    e_thin = np.abs(100 * (means / a["thin"] - 1.0))

    axR.loglog(n_r, e_pen, "o-", color="black", ms=4,
               label=txt("from the thick wall at the same ") + r"$K$")
    axR.loglog(n_r, e_inc, "^-.", color="#1f77b4", ms=4,
               label=txt("from the incompressible thick wall"))
    axR.loglog(n_r, e_thin, "s--", color="#d62728", ms=4,
               label=txt("area mean, from Table 1"))
    if len(n_r) >= 2 and e_pen[0] > 0:
        # anchored on the coarsest mesh, so the data falling below the guide
        # is the sequence doing better than second order, not worse
        ref = e_pen[0] * (n_r[0] / n_r) ** 2
        axR.loglog(n_r, ref, ":", color="0.55", lw=1.0,
                   label=txt("second order"))
    axR.set_xlabel(txt("elements through the wall  ") + r"$n_r$")
    # the meshes themselves, not decades
    axR.set_xticks(n_r)
    axR.set_xticklabels([f"{int(v)}" for v in n_r], fontsize=7)
    axR.set_xticks([], minor=True)
    axR.set_ylabel(txt("error in ") + LBL + txt("  [%]"))
    axR.grid(True, which="both", alpha=0.25, lw=0.5)
    # headroom, or the two flat series sit on the frame
    lo = min(e_pen.min(), e_inc.min(), e_thin.min())
    hi = max(e_pen.max(), e_inc.max(), e_thin.max())
    axR.set_ylim(lo / 2.0, hi * 2.5)
    axR.legend(fontsize=6, loc="lower left", framealpha=0.9)

    fig.tight_layout()
    save(fig, args.out, png=args.png)

    # ---- the numbers the figure stands on ---------------------------
    print(f"\n  reference: thick wall at K/c_e = {a['bulk']:g}, mid-wall "
          f"{a['mid']:.5f}")
    print(f"             incompressible {a['mid_inc']:.5f}, "
          f"Table 1 thin-wall {a['thin']:.5f}")
    print(f"\n  {'n_r':>4} {'elems':>7} {'residual':>10} {'RMS%':>7} "
          f"{'vs inc%':>8} | {'mean':>8} {'vs T1%':>8} | "
          f"{'lam_z':>8} {'vs ref%':>8}")
    for run, ep, ei, et, m in zip(rs, e_pen, e_inc, e_thin, means):
        print(f"  {run['n_r']:4d} {run['n_elem']:7d} {run['residual']:10.2e} "
              f"{ep:7.3f} {ei:8.3f} | {m:8.4f} {et:8.3f} | "
              f"{run['lam_z']:8.4f} "
              f"{100 * (run['lam_z'] / a['lam_z'] - 1):+8.3f}")
    print(f"\n  Table 1 quotes G_e_theta = {a['thin']:.4f} for a wall whose "
          f"thick-wall profile runs")
    print(f"  {a['lam'][0]:.4f} at the lumen to {a['lam'][-1]:.4f} at the "
          f"adventitia, annulus mean {a['mean']:.4f} "
          f"({100 * (a['mean'] / a['thin'] - 1):+.3f}% of Table 1).")
    print(f"  The runs' means approach that, not zero: shell centres stop "
          f"half a shell short")
    print(f"  of each face, where the profile is most extreme, so the "
          f"remaining drift is the window.")
    if len(rs) >= 2:
        print("\n  observed order between successive meshes:")
        for i in range(1, len(rs)):
            if e_pen[i] <= 0 or e_pen[i - 1] <= 0:
                continue
            q = np.log(e_pen[i - 1] / e_pen[i]) / np.log(n_r[i] / n_r[i - 1])
            print(f"    n_r {rs[i-1]['n_r']:2d} -> {rs[i]['n_r']:2d}: {q:5.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
