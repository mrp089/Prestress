#!/usr/bin/env python3
"""Fig. 2 of the manuscript, extended: what does stopping the AIM early cost?

The manuscript's Fig. 2 plots the AIM residual against the iteration count and
stops there.  Gebauer et al. (BMMB 2023) instead run their prestressing to a
*range* of tolerances and report what each one leaves behind.  This script does
the same for the AIM.

The cost of stopping early is measured without any growth & remodelling time
stepping.  At mechanobiological equilibrium every turning-over constituent is
back at its deposition stretch by definition, so the fibre family is a constant
prestress and the equilibrated state follows from one nonlinear elastic solve
(see ``prestress.growth.equilibrated_residual``).

    python scripts/run_thresholds.py [--modes effective nodal embedded]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt

from prestress import PRESETS, CylinderGeometry, solve_cylinder_0d
from prestress.aim import make_mbe_solver, make_solver, run_aim
from prestress.febio import _as_model
from prestress.growth import equilibrated_residual, mbe_residual
from prestress.mesh import build_cylinder_mesh
from prestress.plotting import use_paper_style
from prestress.vtk import write_vtk

MODE_LABEL = {
    "effective": "effective pressure (Eq. 9)",
    "nodal": "fibre nodal forces",
    "embedded": "embedded fibres",
}
MODE_COLOR = {"effective": "#1f77b4", "nodal": "#2ca02c", "embedded": "#d62728"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", default="implied")
    ap.add_argument("--modes", nargs="+",
                    default=["effective", "nodal", "embedded"])
    ap.add_argument("--outdir", default="output/thresholds")
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--max-iter", type=int, default=40)
    ap.add_argument("--figures-only", action="store_true")
    # The ladder used to be 1e-1 ... 1e-11, which spans 9.7 decades
    # where the aorta and the heart span 2.5, and made the three
    # panels of fig_convergence impossible to compare.  The default
    # now overlaps those two in absolute mm (1e-1 ... 1e-3) and then
    # runs far enough below to still show the cylinder's own knee,
    # which sits near 2e-6 mm.  Thresholds that land on an iteration
    # already taken are skipped, and this mesh drops 1-2 decades per
    # iteration, so a 3-1 ladder yields far fewer stops than rungs: the
    # last three are what put points on the plateau rather than at the
    # knee.
    ap.add_argument("--thresholds", type=float, nargs="+",
                    # 1e0 catches the very first iterate, where the
                    # reference is still the imaged geometry and elastin sits
                    # at its in vivo stretch: the no-prestress anchor
                    default=[1e0, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4,
                             3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7],
                    help="AIM residuals [mm] to stop at and "
                         "equilibrate from")
    ap.add_argument("--equilibration", choices=("mbe", "forces"), default="mbe",
                    help="'mbe' hands each stop to the prestress_mbe FEBio "
                         "material, which also runs G&R and so reports how "
                         "much that stop would grow; 'forces' is the older "
                         "embedded-CMM solve, kept to compare against")
    ap.add_argument("--every-iterate", action="store_true",
                    help="equilibrate every AIM iterate rather than only the "
                         "ones a threshold lands on, so the plateau is drawn "
                         "from the iterates that are actually on it")
    ap.add_argument("--no-growth", action="store_true")
    ap.add_argument("--no-mass-balance", action="store_true")
    ap.add_argument("--aim", choices=("elastin", "mbe"), default="elastin",
                    help="which forward model the AIM iterates on. "
                         "'elastin' is the manuscript's black box; 'mbe' "
                         "iterates on the mixture itself, which removes the "
                         "model gap that sets the equilibrated floor.")
    # The aorta and the heart build one feb_kw and hand it to both the AIM
    # solver and the equilibration, so their two solves always agreed.  This
    # driver called make_solver with no tolerances at all, so the AIM ran at
    # write_elastin_feb's 1e-16 full Newton against an equilibration at
    # write_mbe_feb's 1e-8 BFGS -- a third operator mismatch, worth 7.2e-9 mm
    # on this mesh.  The defaults below are the other two drivers', so all
    # three geometries are measured the same way; pass them tighter to buy
    # the solver floor down (1e-16 / 0 reaches 7e-12 here).
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--etol", type=float, default=1e-8)
    ap.add_argument("--min-residual", type=float, default=1e-10)
    ap.add_argument("--max-ups", type=int, default=10)
    ap.add_argument("--opt-iter", type=int, default=30)
    ap.add_argument("--no-laugon", action="store_true",
                    help="bulk penalty instead of an augmented Lagrangian. "
                         "The ladders used to do this on the equilibration "
                         "while the AIM used the augmented Lagrangian; "
                         "matching them dropped the cylinder floor 32x.")
    args = ap.parse_args()

    laugon = not args.no_laugon
    feb_kw = dict(rtol=args.rtol, etol=args.etol,
                  min_residual=args.min_residual, max_ups=args.max_ups,
                  opt_iter=args.opt_iter, laugon=laugon)
    use_paper_style()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.figures_only:
        summary = json.loads((outdir / "summary.json").read_text())
        _report(summary)
        _figure(summary, outdir)
        print(f"\nredrew figures in {outdir}")
        return

    workroot = Path(args.workdir) if args.workdir else outdir / "febio"
    geo = CylinderGeometry()
    mesh = build_cylinder_mesh(geo)
    mat = PRESETS[args.preset]
    ana = solve_cylinder_0d(mat, geo, radius_convention="mid")
    thresholds = sorted(args.thresholds, reverse=True)

    summary = {}
    for mode in args.modes:
        pressure = ana.p_eff if mode == "effective" else mat.pressure
        print("=" * 78)
        print(f"AIM, {MODE_LABEL[mode]}")
        print("=" * 78)
        # the same single circumferential family the cylindrical fibre
        # generator produces, but as a nodal field -- which is all the aorta
        # and the heart can offer, so it is what the shared material takes
        nx, ny = mesh.nodes[:, 0], mesh.nodes[:, 1]
        rr = np.hypot(nx, ny); rr[rr == 0.0] = 1.0
        fibers = [np.column_stack([-ny / rr, nx / rr, np.zeros_like(rr)])]
        model = _as_model(mesh)

        if args.aim == "mbe":
            solve = make_mbe_solver(model, mat, pressure,
                                    workroot / f"aim_{mode}", fibers,
                                    n_steps=5, **feb_kw)
        else:
            solve = make_solver(mesh, mat, pressure, workroot / f"aim_{mode}",
                                mode=mode, **feb_kw)
        aim = run_aim(mesh, solve, max_iter=args.max_iter)

        if args.every_iterate:
            picks = [(None, k, X, r) for k, (X, r)
                     in enumerate(zip(aim.configs, aim.residual), start=1)]
        else:
            picks, seen = [], set()
            for thr in thresholds:
                try:
                    k0, X, r = aim.config_at_residual(thr)
                except ValueError:
                    continue
                if k0 + 1 in seen:
                    continue
                seen.add(k0 + 1)
                picks.append((thr, k0 + 1, X, r))

        stops = []
        for thr, k, X, r in picks:
            work = workroot / f"eq_{mode}_{k:03d}"
            grown = None
            if args.equilibration == "mbe":
                _, x_eq, info = mbe_residual(
                    model, mat, X, mesh.nodes, fibers, work,
                    growth=not args.no_growth, mass_balance=False,
                    n_steps=5, **feb_kw)
                d = float(np.linalg.norm(x_eq - mesh.nodes, axis=1).max())
                if not args.no_mass_balance:
                    _, x_gr, _ = mbe_residual(
                        model, mat, X, mesh.nodes, fibers,
                        work.with_name(work.name + "_grown"),
                        growth=True, mass_balance=True,
                        n_steps=5, **feb_kw)
                    grown = float(np.linalg.norm(x_gr - mesh.nodes,
                                                 axis=1).max())
                # The same field the aorta and the heart write at every
                # stop, so scripts/plot_equilibrated_3d.py can draw all
                # three cases from one self-contained file rather than
                # rebuilding this mesh and re-reading FEBio's positions.
                u = x_eq - mesh.nodes
                write_vtk(outdir / f"equilibrated_it{k:02d}.vtk",
                          mesh.nodes, mesh.hexes,
                          point_data={"spurious_displacement": u,
                                      "magnitude_mm":
                                          np.linalg.norm(u, axis=1)},
                          title=f"equilibrated cylinder, AIM iterate {k} "
                                f"({r:.2e} mm)")
            else:
                d, _ = equilibrated_residual(mesh, mat, X, work)
            lab = "every" if thr is None else f"{thr:8.0e}"
            print(f"  threshold {lab} -> iteration {k:3d}, "
                  f"residual {r:.3e}, equilibrated {d:.3e} mm"
                  + (f", grown {grown:.3e} mm" if grown is not None else ""))
            stop = dict(threshold=thr, iteration=k, residual=r,
                        equilibrated=d)
            if grown is not None:
                stop["grown"] = grown
            stops.append(stop)
        summary[mode] = dict(residual=list(map(float, aim.residual)),
                             iterations=aim.iterations, stops=stops)

    order = [m for m in ("effective", "nodal", "embedded") if m in summary]
    summary = {m: summary[m] for m in order}
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    _report(summary)
    _figure(summary, outdir)
    print(f"\nwrote results and figures to {outdir}")


def _report(summary) -> None:
    print("\n" + "=" * 78)
    print("Cost of stopping the AIM at a given threshold")
    print("=" * 78)
    for mode, d in summary.items():
        print(f"\n{MODE_LABEL[mode]}  ({d['iterations']} iterations in total)")
        print(f"  {'threshold':>10s} {'iteration':>10s} {'residual [mm]':>15s}"
              f" {'equilibrated [mm]':>19s} {'grown [mm]':>14s}")
        for s in d["stops"]:
            # --every-iterate has no threshold: the stop is the iterate
            thr = ("     every" if s["threshold"] is None
                   else f"{s['threshold']:10.0e}")
            gr = s.get("grown")
            print(f"  {thr} {s['iteration']:10d}"
                  f" {s['residual']:15.3e} {s['equilibrated']:19.3e}"
                  + (f" {gr:14.3e}" if gr is not None else f" {'-':>14s}"))


def _figure(summary, outdir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9))

    # (A) the manuscript's Fig. 2, with the thresholds drawn in
    for mode, d in summary.items():
        r = np.array(d["residual"])
        ax1.semilogy(np.arange(1, len(r) + 1), r, "-", lw=1.2,
                     color=MODE_COLOR[mode], label=MODE_LABEL[mode])
        k = np.array([s["iteration"] for s in d["stops"]])
        v = np.array([s["residual"] for s in d["stops"]])
        ax1.semilogy(k, v, "o", ms=3.5, color=MODE_COLOR[mode])
    for s in summary[next(iter(summary))]["stops"]:
        # --every-iterate has no thresholds to draw: every iterate is a stop
        if s["threshold"] is not None:
            ax1.axhline(s["threshold"], color="#cccccc", lw=0.5, zorder=0)
    ax1.set_xlabel("iteration $k$")
    ax1.set_ylabel(r"AIM residual  max$\,|\mathbf{U}_k|$  [mm]")
    ax1.set_title("A  convergence and stopping thresholds", fontsize=8, loc="left")
    ax1.legend(fontsize=6)

    # (B) what stopping there actually costs
    for mode, d in summary.items():
        r = np.array([s["residual"] for s in d["stops"]])
        e = np.array([s["equilibrated"] for s in d["stops"]])
        ax2.loglog(r, e, "o-", ms=3.5, color=MODE_COLOR[mode],
                   label=MODE_LABEL[mode])
        g = [s.get("grown") for s in d["stops"]]
        if all(v is not None for v in g):
            ax2.loglog(r, np.asarray(g, float), "s--", ms=3.5, mfc="none",
                       color=MODE_COLOR[mode], alpha=0.75,
                       label=MODE_LABEL[mode] + ", after G&R")
    lim = np.array(ax2.get_xlim())
    ax2.loglog(lim, lim, ":", color="#999999", lw=0.8, label="1:1")
    ax2.set_xlim(*lim)
    ax2.set_xlabel(r"AIM residual at which it was stopped  [mm]")
    ax2.set_ylabel("equilibrated residual\ndisplacement  [mm]")
    ax2.set_title("B  cost of stopping early", fontsize=8, loc="left")
    ax2.legend(fontsize=6)

    fig.tight_layout()
    fig.savefig(outdir / "fig2_thresholds.pdf")
    fig.savefig(outdir / "fig2_thresholds.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
