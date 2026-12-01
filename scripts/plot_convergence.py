#!/usr/bin/env python3
"""Convergence of the AIM on all three geometries, and what stopping costs.

Top row: the AIM residual max|U| against iteration, with the stopping
thresholds drawn across it and a marker where each one fires.

Bottom row: what that stopping threshold actually buys.  The prestressed
configuration is handed to the mechanobiologically equilibrated mixture and
released; whatever it moves is spurious, because an equilibrated mixture
handed its own homeostatic state should not move at all.  Plotted against the
AIM residual it was started from, with the identity line for reference: a
point on the line means the AIM residual is an honest estimate of the error,
a point above it means the AIM residual understates the error.

All three panels share both axes, so the floors can be read against each
other: they sit about four decades apart, and that spread is physical (see
docs/heart.md).  Making them comparable needed the cylinder's threshold
ladder rerun -- it used to span 9.7 decades against the other two's 2.5,
which is a choice of threshold list, not a property of the method.

One difference remains and is not cosmetic: the cylinder equilibrates with
the embedded CMM material (`equilibrated_residual`, an exact single solve)
while the aorta and heart use the nodal-force fixed point
(`equilibrated_forces_residual`).  The cylinder's floor is therefore a
cleaner measurement than the other two, not a like-for-like one.

    python scripts/plot_convergence.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

CASES = ("cylinder", "aorta", "heart")
TITLES = {"cylinder": "idealised cylinder",
          "aorta": "VMR 0012_H_AO_H aorta  (97 mmHg)",
          "heart": "Pfaller19 four-chamber heart"}
# Gebauer et al. (2023), Sec. 3.1: their own prestress ladder on a prolate
# spheroid LV, for comparison -- (threshold, iterations, displacement after
# G&R) in mm.  Their ratio is a constant 3-4x over three decades.
GEBAUER23_LADDER = [(1e-1, 136, 4e-1), (1e-2, 393, 3e-2), (1e-3, 745, 3e-3)]
COLOR = {"cylinder": "#1f77b4", "aorta": "#d62728", "heart": "#2ca02c"}


def _find(root: Path, *candidates: str) -> Path:
    """First candidate that exists under root.

    --root takes either a local ``output/`` tree or an unpacked release
    archive, which flattens the same files under ``ladders/`` and ``aim/``.
    """
    for c in candidates:
        p = root / c
        if p.is_file():
            return p
    raise FileNotFoundError(str(root / candidates[0]))


def _decade_grid(ax) -> None:
    """Grid on the major ticks only -- one line per decade on a log axis.

    The minor log ticks put eight more lines inside every decade, which on a
    six-decade axis is denser than the data.
    """
    ax.grid(False, which="both")
    ax.grid(True, axis="both", which="major", alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)


def _ladder(root: Path, case: str, *candidates):
    """The ladder rows, or just the AIM trajectory if none has run yet.

    The AIM phase finishes long before the equilibrations it feeds, so a
    ladder in flight still has a convergence curve worth drawing.
    """
    try:
        return json.loads(_find(root, *candidates).read_text()), None
    except FileNotFoundError:
        for p in (root / f"{case}_equil" / "iterates.npz",
                  root / "iterates" / f"{case}.npz"):
            if p.is_file():
                print(f"  {case}: no equilibrations yet, drawing the AIM "
                      f"trajectory from {p.name}")
                return [], [float(v) for v in np.load(p)["residual"]]
        raise


def _trajectory(rows):
    """The longest AIM residual history any ladder row recorded, or None.

    Every row stores the trajectory truncated at its own stop, so the
    longest is the whole thing.
    """
    best = max((r.get("residual") or [] for r in rows), key=len, default=[])
    return best or None


def load(case: str, root: Path) -> dict:
    """Residual history and, where it exists, the equilibrated ladder."""
    if case == "cylinder":
        d = json.loads(_find(root, "thresholds/summary.json",
                             "ladders/cylinder_thresholds.json").read_text())
        # the nodal variant, to match the aorta run
        v = d.get("nodal", next(iter(d.values())))
        return dict(residual=np.asarray(v["residual"], float),
                    stops=[(s["iteration"], s["residual"], s["equilibrated"])
                           for s in v["stops"]],
                    elastic=False)
    if case == "aorta":
        rows, traj = _ladder(root, "aorta", "aorta_equil/summary.json",
                             "ladders/aorta_equilibrated.json")
        if traj is not None:
            return dict(residual=np.asarray(traj, float), stops=[],
                        elastic=False)
        # Prefer the ladder's own trajectory over the standalone p97 run.
        # They are different runs, and since min_quality went from 0.05 to
        # 0.10 they are not even on the same mesh -- the two agree for three
        # iterations and then part company.  Drawing one curve under the
        # other's markers is the bug that was fixed for the heart.
        res = _trajectory(rows)
        if res is None:
            print("  aorta: ladder has no residual history, top panel falls "
                  "back to the standalone p97 run (markers may not lie on it)")
            res = np.load(_find(root, "p97/aim_nodal.npz",
                                "aim/aorta_aim.npz"))["residual"]
        return dict(residual=np.asarray(res, float),
                    stops=[(r["aim_iterations"], r["aim_residual"],
                            r["equilibrated_max"]) for r in rows],
                    elastic=False)
    if case == "heart":
        h = json.loads(_find(root, "heart/summary_heart.json",
                             "ladders/heart_summary.json").read_text())
        # The elastic heart has no equilibration step.  The constrained
        # mixture of Gebauer et al. (2023) does, and when that ladder has been
        # run it is plotted like the other two.
        try:
            rows, traj = _ladder(root, "heart", "heart_equil/summary.json",
                                 "ladders/heart_equilibrated.json")
            if traj is not None:
                return dict(residual=np.asarray(traj, float), stops=[],
                            elastic=False)
        except FileNotFoundError:
            return dict(residual=np.asarray(h["residual"], float),
                        stops=[], elastic=True)
        # Draw the mixture run's own trajectory, not the elastic heart's.
        # They are different simulations -- the elastic one needs 15
        # iterations where the mixture needs 8 -- so borrowing the elastic
        # curve puts the stopping markers nowhere near it.  Older ladders
        # predate `residual` being recorded; fall back and say so.
        traj = _trajectory(rows)
        if traj is None:
            print("  heart: ladder has no residual history, top panel falls "
                  "back to the elastic run (markers will not lie on it)")
            traj = h["residual"]
        # Materials 1-4 carry the prescribed fibre stress; the great
        # vessels (material 5) carry none, so they have no homeostatic state
        # to sit in and a whole-mesh max measures a region the prestressing
        # never addressed -- and the great vessels, being the softest and
        # spring-supported, dominate it.  Prefer the myocardial measure.
        myo = all("equilibrated_max_myo" in r for r in rows)
        key = "equilibrated_max_myo" if myo else "equilibrated_max"
        return dict(residual=np.asarray(traj, float),
                    stops=[(r["aim_iterations"], r["aim_residual"], r[key])
                           for r in rows],
                    elastic=False, region="myocardium" if myo else None)
    raise SystemExit(case)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("output"))
    ap.add_argument("--out", type=Path,
                    default=Path("output/fig_convergence.png"))
    ap.add_argument("--png", action="store_true",
                    help="also write a PNG beside the PDF, to look at")
    ap.add_argument("--top-only", action="store_true",
                    help="just the AIM convergence row; useful while the "
                         "equilibrations that fill the bottom row are still "
                         "running")
    args = ap.parse_args()

    from prestress.plotstyle import save, txt, use
    use()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    data = {}
    for c in CASES:
        try:
            data[c] = load(c, args.root)
        except FileNotFoundError as e:
            print(f"  {c}: skipped, missing {e.filename}")
    if not data:
        raise SystemExit("no results found under " + str(args.root))

    # Every axes is square (set_box_aspect below), so the slots are square
    # too -- otherwise the bottom row floats in a wider box and the two rows
    # drift apart.  A square bottom row also puts the identity line at 45
    # degrees, since its x and y limits are the same.
    nrows = 1 if args.top_only else 2
    fig, axes = plt.subplots(nrows, len(data),
                             figsize=(3.9 * len(data), 4.4 * nrows),
                             squeeze=False)

    # One frame for all three panels, so the floors can be read against each
    # other instead of against three different axes.
    pts = [v for d in data.values() for s_ in d["stops"] for v in s_[1:3]]
    # with no stops yet the bottom row has no data to set a frame from
    g = np.array(pts, float)
    if len(g):
        g = np.concatenate([g, np.array(GEBAUER23_LADDER, float)[:, [0, 2]]
                            .ravel()])
        bot_lim = (10 ** np.floor(np.log10(g.min())) * 0.5,
                   10 ** np.ceil(np.log10(g.max())))
    else:
        res_all = np.concatenate([d["residual"] for d in data.values()])
        bot_lim = (10 ** np.floor(np.log10(res_all.min())),
                   10 ** np.ceil(np.log10(res_all.max())))

    # The top row is cut at the same floor as the bottom one.  Every stopping
    # threshold fires above it; what lies below is the cylinder running down
    # to solver precision, which docs/corrections.md §6 is explicit is a
    # property of the output and not of the method.  Letting it set the scale
    # costs the other two panels four decades of resolution, so it is clipped
    # and the panel says where the curve goes instead.
    res_all = np.concatenate([d["residual"] for d in data.values()])
    top_ylim = (bot_lim[0], 10 ** np.ceil(np.log10(res_all.max())))
    top_xlim = (-0.6, max(len(d["residual"]) for d in data.values()) - 0.4)

    floors: dict[str, float] = {}
    for col, (case, d) in enumerate(data.items()):
        res, stops, c = d["residual"], d["stops"], COLOR[case]

        # --- top: residual against iteration ------------------------------
        ax = axes[0][col]
        # X_1 = x_target in run_aim, so residual[0] is the error with no
        # prestress at all -- plot it as iteration 0, which is what it is
        it = np.arange(0, len(res))
        ax.semilogy(it, res, "-o", color=c, ms=4, lw=1.6, zorder=3)
        # no marker per stop: every iterate is equilibrated now, so each
        # one is a stop and the squares would sit on every point
        ax.set_xlabel("AIM iteration   (0 = unprestressed)")
        ax.set_xlim(*top_xlim)
        ax.set_ylim(*top_ylim)
        # iteration counts are integers; let matplotlib pick 5s or 10s but
        # never 2.5
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[5, 10]))
        if res.min() < top_ylim[0]:
            ax.annotate(f"continues to {res.min():.1e} mm\n(solver precision)",
                        xy=(0.97, 0.04), xycoords="axes fraction",
                        ha="right", va="bottom", fontsize=7.5, color=c)
        if col == 0:
            ax.set_ylabel(r"AIM residual  $\max|U|$  [mm]")
        else:
            ax.tick_params(labelleft=False)
        title = TITLES[case]
        if case == "heart" and not d["elastic"]:
            # the panel is now the constrained mixture, not the elastic run
            title += "\n(Gebauer23 mixture)"
        ax.set_title(title, fontsize=10)
        _decade_grid(ax)

        if args.top_only:
            continue

        # --- bottom: what the stop costs ----------------------------------
        ax = axes[1][col]
        if d["elastic"]:
            lo, hi = bot_lim
            xs = np.array([lo, hi])
            ax.loglog(xs, xs, "-", color="0.4", lw=1.2, label="identity")
            ax.text(0.5, 0.42,
                    "purely elastic:\nno constrained mixture,\nso no separate "
                    "equilibration.\nThe AIM residual *is*\nthe spurious "
                    "displacement.",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=9, color="0.25")
        else:
            r_aim = np.array([s[1] for s in stops])
            r_eq = np.array([s[2] for s in stops])
            lo, hi = bot_lim
            xs = np.array([lo, hi])
            ax.loglog(xs, xs, "-", color="0.4", lw=1.2, label="identity")
            if not len(stops):
                # AIM done, equilibrations still running: the frame and the
                # identity line are honest, an empty panel is the point
                ax.text(0.5, 0.5, "equilibrations\nstill running",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=9, color="0.45")
                ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
                ax.set_xlabel(r"AIM residual  $\max|U|$  [mm]")
                if col == 0:
                    ax.set_ylabel(txt("after equilibrated G&R:") + "\n"
                                  + txt("spurious displacement  ")
                                  + r"$\max|u|$" + txt("  [mm]"))
                else:
                    ax.tick_params(labelleft=False)
                _decade_grid(ax)
                continue
            lab = "equilibrated"
            if d.get("region"):
                lab += f" ({d['region']})"
            ax.loglog(r_aim, r_eq, "-o", color=c, ms=6, lw=1.6, label=lab)
            # The floor is what you get for converging the AIM all the way,
            # so read it at the tightest stop rather than as the minimum --
            # on the heart the loosest stop happens to sit lowest, and
            # r_eq.min() would name that instead.
            floor = float(r_eq[np.argmin(r_aim)])
            # Name it when the AIM tightened far more than the answer
            # improved.  Testing r_eq.max()/floor instead would miss exactly
            # the strongest case -- a ladder that is *already* on its floor at
            # the loosest stop, which is flat and so looks like no floor.
            if (r_aim.max() / r_aim.min()) / (r_eq.max() / r_eq.min()) > 3:
                ax.axhline(floor, color=c, lw=0.9, ls="--", alpha=0.7)
                floors[case] = floor
            loc = "lower right"
            if case == "heart":
                g = np.array(GEBAUER23_LADDER, float)
                ax.loglog(g[:, 0], g[:, 2], "--^", color="0.45", ms=6,
                          lw=1.3, label="Gebauer23 (their LV)")
            ax.legend(fontsize=8, loc=loc)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        # deliberately the same string as the top row's ylabel:
        # it is the same number, read along a different axis
        ax.set_xlabel(r"AIM residual  $\max|U|$  [mm]")
        if col == 0:
            ax.set_ylabel(txt("after equilibrated G&R:") + "\n"
                          + txt("spurious displacement  ")
                          + r"$\max|u|$" + txt("  [mm]"))
        else:
            ax.tick_params(labelleft=False)
        _decade_grid(ax)

    for row in axes:
        for ax in row:
            ax.set_box_aspect(1)

    if args.top_only:
        fig.suptitle("AIM convergence", fontsize=12)
    else:
        fig.suptitle(txt("AIM convergence (top) and what survives "
                         "equilibrated G&R (bottom)") + "\n"
                     + txt("the AIM residual is the top row's y axis and "
                           "the bottom row's x axis"),
                     fontsize=11)
    fig.tight_layout(h_pad=2.2)
    out = save(fig, args.out, png=args.png)
    print(f"wrote {out}" + (f"  (+ .png)" if args.png else ""))
    for case, d in data.items():
        f = floors.get(case)
        print(f"  {case:9s} {len(d['residual']):3d} iterations, "
              f"final {d['residual'][-1]:.3e} mm, "
              f"{len(d['stops'])} equilibrated stops"
              + (f", floor {f:.3e} mm" if f else ""))


if __name__ == "__main__":
    main()
