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
other, and all three are now measured the same way: every stop is handed to
the one `prestress_mbe` FEBio material (prestress.growth.mbe_residual), so
the three floors differ because the geometries do, not because the
measurement does.  Making them comparable also needed the cylinder's
threshold ladder rerun -- it used to span 9.7 decades against the other
two's 2.5, which is a choice of threshold list, not a property of the
method.  What is left is the two patient-specific geometries sitting
together near 1e-2 mm while the idealised cylinder sits two decades below
them (see docs/heart.md).

Each stop is solved twice: once at fixed fibre mass, which is the
equilibrated state the ladder has always reported, and once with mass free
to follow the volume change, which is where a G&R simulation started from
that iterate comes to rest.  The second is drawn as open squares.  The two
mass laws differ only through J_o/J and coincide at J = J_o, so on a nearly
incompressible wall the grown state lands on the equilibrated one whatever
the prestress error -- which is the point: an AIM iterate does not grow away
from the image.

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
# The panel names the geometry; the line under it names the run, because the
# aorta panel is no longer the traction-free wall it used to be.  Both go
# through txt(), so "in vivo" is marked up for LaTeX and left alone under
# mathtext, where \textit is not a thing.
# The cylinder case is titled "Idealized aorta": it is the thick-walled
# tube standing in for an aorta, with the same elastin and the same fibre
# families, and naming it so puts it beside the patient-specific one as
# the idealized version of the same vessel.  The case *key* stays
# "cylinder" -- it is what --ladder, --max-iteration and the archive use.
TITLES = {"cylinder": "Idealized aorta",
          "aorta": "@In vivo@ aorta",
          "heart": "@In vivo@ four-chamber heart"}
SUBTITLES = {"aorta": "130 mmHg, external tissue support 1 kPa/mm",
             "heart": "Gebauer et al. 2023 mixture"}
# Gebauer et al. (2023), Sec. 3.1: their own prestress ladder on a prolate
# spheroid LV, for comparison -- (threshold, iterations, displacement after
# G&R) in mm.  Their ratio is a constant 3-4x over three decades.
GEBAUER23_LADDER = [(1e-1, 136, 4e-1), (1e-2, 393, 3e-2), (1e-3, 745, 3e-3)]
# This work is drawn in black throughout -- the panel title says which
# geometry, so a colour per case would be decoration.  Colour is spent on the
# two things that are *not* our data: the identity line and Gebauer et al.
_DEFAULT_LABELS = ("AIM on elastin (black box)", "AIM on the mixture")
COLOR = {c: "black" for c in CASES}
IDENTITY_COLOR = "#1f77b4"
GEBAUER_COLOR = "#d62728"

# The manuscript writes the AIM residual as ||U_k||_inf, the largest absolute
# component of the nodal field, which is what run_aim stores
# (np.abs(U).max()).  U is a bold upright tensor (\tens in manuscript.tex).
# \mathbf is exactly what \tens expands to and is the one spelling both LaTeX
# and mathtext understand, so the axis and the text set the same glyphs.
LBL_U = (r"AIM residual  $\Vert\mathbf{U}_{k}\Vert_{\infty}$  "
         r"$[\mathrm{mm}]$")
# The bottom row is a residual too -- how far the mixture drifts from the
# imaged geometry once it is allowed to equilibrate, rather than after one
# forward solve -- so it carries U with a subscript, not u.  u is the
# prestress itself, x - X_e, which Fig. 4 draws and which does NOT go to
# zero: confusing the two makes the millimetres of Fig. 4 look like a
# failure to converge.  Its maximum is over nodal magnitudes, not components,
# hence max||.|| here and ||.||_inf above.
LBL_u = r"$\max\Vert\mathbf{U}_{\mathrm{G\&R}}\Vert$"
# the bottom row's axis, said in one line: the reader already has "after
# equilibrated G&R" from the caption, and the two-line label crowded the
# leftmost panel
LBL_u_SHORT = (r"Residual after G\&R  "
               r"$\max\Vert\mathbf{U}_{\mathrm{G\&R}}\Vert$  "
               r"$[\mathrm{mm}]$")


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


def _emph(s: str) -> str:
    """``@...@`` spans to italics; the implementation lives in plotstyle,
    which is where the other script that needs it can reach it."""
    from prestress.plotstyle import emph
    return emph(s)


def _base(case: str) -> str:
    """The geometry a case key names, before any ``@tag``.

    A panel is identified by its full key so the same geometry can appear
    twice -- the aorta at two pressures, say -- while the colour, the title
    and the loader all key off the geometry itself.
    """
    return case.split("@", 1)[0]


def _kv(pairs, what: str) -> dict[str, str]:
    """``CASE=VALUE`` pairs off the command line, checked against CASES."""
    out: dict[str, str] = {}
    for item in pairs or ():
        if "=" not in item:
            raise SystemExit(f"--{what} wants CASE=VALUE, got {item!r}")
        case, value = item.split("=", 1)
        if _base(case) not in CASES:
            raise SystemExit(f"--{what}: unknown case {case!r}; "
                             f"pick from {', '.join(CASES)}")
        out[case] = value
    return out


def _identity(ax, lo, hi, fs, legend_label=None, labelled=True,
              below: bool = False) -> None:
    """The identity line, named ``1:1`` beside its middle.

    Upright, and set in the empty wedge above the line: in the AIM-E figure
    the data lie *on* the identity, so a label on it would be buried under
    the markers, and in the AIM figure the floor runs in from the left at
    mid height.  The upper-left wedge is clear of both in every panel.
    """
    import numpy as _np
    xs = _np.array([lo, hi])
    ax.loglog(xs, xs, "-", color=IDENTITY_COLOR, lw=1.4 * fs,
              label=legend_label)
    if not labelled:
        return
    m = 10 ** ((_np.log10(lo) + _np.log10(hi)) / 2)
    # ``below``: where the data run well above the line (Latorre's cylinder,
    # whose equilibrated residual is ~50 times the AIM's) the upper wedge is
    # theirs, so the label goes under the line instead
    ax.annotate("1:1", xy=(m, m),
                xytext=(6 * fs, -6 * fs) if below else (-6 * fs, 6 * fs),
                textcoords="offset points",
                ha="left" if below else "right",
                va="top" if below else "bottom",
                fontsize=9 * fs, color=IDENTITY_COLOR, zorder=5)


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


def _truncate(d: dict, n: int) -> dict:
    """Cut one loaded ladder at AIM iteration ``n``.

    The ladders run well past the point where the residual has settled --
    48 iterates on the cylinder and the aorta -- so that the flat tail is
    measured rather than assumed.  A figure does not need all of it.  This
    cuts the trajectory and the stops together, in place, so the top row's
    curve and the bottom row's markers always come from the same iterates.

    ``n`` is an iteration number on the top row's axis, where 0 is the
    unprestressed state (``run_aim`` sets ``X_1 = x_target``, so
    ``residual[0]`` is the error with no prestress at all).  So iteration
    ``n`` is ladder row ``n + 1``, and cutting at ``n`` keeps ``n + 1``
    rows and puts a point at ``x = n`` -- the right end of the axis is
    labelled, the same way the left end is labelled 0.
    """
    d["residual"] = d["residual"][:n + 1]
    keep = [i for i, s in enumerate(d["stops"]) if s[0] <= n + 1]
    gr = d.get("grown") or []
    if gr:
        d["grown"] = [gr[i] for i in keep if i < len(gr)]
    cv = d.get("conv") or []
    if cv:
        d["conv"] = [cv[i] for i in keep if i < len(cv)]
    d["stops"] = [d["stops"][i] for i in keep]
    return d


def _trajectory(rows):
    """The longest AIM residual history any ladder row recorded, or None.

    Every row stores the trajectory truncated at its own stop, so the
    longest is the whole thing.
    """
    best = max((r.get("residual") or [] for r in rows), key=len, default=[])
    return best or None


def load(case: str, root: Path, override: str | None = None) -> dict:
    """Residual history and, where it exists, the equilibrated ladder.

    ``override`` is a path under ``root`` tried ahead of the usual
    candidates, so a rerun can be plotted without being moved into place --
    the deep ladders live beside the ones they supersede, not on top of them.
    """
    if override is not None and not (root / override).is_file():
        # Falling through to the defaults here would silently draw a
        # different run than the one asked for, which is worse than stopping
        raise SystemExit(f"--ladder {case}: no such file "
                         f"{root / override}")
    pre = (override,) if override else ()
    if case == "cylinder":
        d = json.loads(_find(root, *pre, "thresholds_mbe/summary.json",
                             "thresholds/summary.json",
                             "ladders/cylinder_thresholds.json").read_text())
        if isinstance(d, dict):
            # run_thresholds.py's own layout: one entry per fibre-accounting
            # mode, each with its own trajectory and threshold stops.  Take
            # the nodal variant, to match the aorta run.
            v = d.get("nodal", next(iter(d.values())))
            return dict(residual=np.asarray(v["residual"], float),
                        stops=[(s["iteration"], s["residual"],
                                s["equilibrated"]) for s in v["stops"]],
                        grown=[s.get("grown") for s in v["stops"]],
                        elastic=False)
        # run_cylinder_equilibrated.py writes the shared ladder rows, the
        # same ones the aorta and the heart write
        rows = d
        res = _trajectory(rows)
        if res is None:
            raise SystemExit(
                "cylinder: the ladder carries no residual history; "
                "rerun the AIM phase")
        # A failed equilibration keeps the last state it reached
        # (mouse_dta.py --equil), so the panel can show it as such
        return dict(residual=np.asarray(res, float),
                    stops=[(r["aim_iterations"], r["aim_residual"],
                            r["equilibrated_max"]) for r in rows],
                    grown=[r.get("grown_max") for r in rows],
                    conv=[(r.get("equilibrated_converged", True),
                           r.get("grown_converged", True)) for r in rows],
                    elastic=False)
    if case == "aorta":
        rows, traj = _ladder(root, "aorta", *pre,
                             "aorta_k1_p130_mbe/summary.json",
                             "aorta_equil/summary.json",
                             "ladders/aorta_equilibrated.json")
        if traj is not None:
            return dict(residual=np.asarray(traj, float), stops=[],
                        elastic=False)
        # The top panel's curve has to be the one the bottom panel's markers
        # came from: a trajectory from a different run drawn under them is
        # the bug that was fixed for the heart.
        res = _trajectory(rows)
        if res is None:
            # There used to be a fallback here to the standalone 97 mmHg
            # run.  The aorta is drawn at 130 mmHg only now, so that would
            # put one pressure's curve under the other's markers -- the bug
            # that was fixed for the heart, reintroduced by the back door.
            raise SystemExit(
                "aorta: the ladder carries no residual history, and there "
                "is no longer a trajectory to fall back on; rerun the AIM "
                "phase")
        return dict(residual=np.asarray(res, float),
                    stops=[(r["aim_iterations"], r["aim_residual"],
                            r["equilibrated_max"]) for r in rows],
                    grown=[r.get("grown_max") for r in rows],
                    elastic=False)
    if case == "heart":
        h = json.loads(_find(root, "heart/summary_heart.json",
                             "ladders/heart_summary.json").read_text())
        # The elastic heart has no equilibration step.  The constrained
        # mixture of Gebauer et al. (2023) does, and when that ladder has been
        # run it is plotted like the other two.
        try:
            rows, traj = _ladder(root, "heart", *pre,
                                 "heart_deep/summary.json",
                                 "heart_equil/summary.json",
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
        gkey = "grown_max_myo" if myo and all(
            "grown_max_myo" in r for r in rows) else "grown_max"
        return dict(residual=np.asarray(traj, float),
                    stops=[(r["aim_iterations"], r["aim_residual"], r[key])
                           for r in rows],
                    grown=[r.get(gkey) for r in rows],
                    elastic=False, region="myocardium" if myo else None)
    raise SystemExit(case)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("output"))
    ap.add_argument("--out", type=Path,
                    default=Path("output/fig_convergence.png"))
    ap.add_argument("--png", action="store_true",
                    help="also write a PNG beside the PDF, to look at")
    ap.add_argument("--ladder", nargs="*", metavar="CASE=PATH",
                    help="plot CASE from this summary.json under --root "
                         "instead of the default, e.g. "
                         "aorta=aorta_k1_p130_tight/summary.json")
    ap.add_argument("--cases", nargs="+", default=list(CASES),
                    help="which geometries to draw (default: all three).  "
                         "A case may carry a @tag and appear more than once, "
                         "e.g. 'aorta@97 aorta@130' puts the same geometry "
                         "at two pressures in one frame; the tag selects the "
                         "--ladder, --title and --subtitle keys.")
    ap.add_argument("--ladder2", nargs="*", metavar="CASE=PATH",
                    help="a SECOND variant to overlay, same syntax as "
                         "--ladder.  Use it to put the two AIM variants in "
                         "one frame: the manuscript's elastin black box, "
                         "whose equilibrated residual floors out, against "
                         "the one that iterates on the mixture, whose "
                         "equilibrated residual is the AIM residual.")
    ap.add_argument("--frame-from", nargs="*", metavar="CASE=PATH",
                    help="include these ladders when choosing the axis "
                         "limits but do not draw them.  Two figures that "
                         "show one variant each are only comparable if they "
                         "share a frame: pass each the other's ladders.")
    ap.add_argument("--labels", nargs=2, metavar=("ONE", "TWO"),
                    default=_DEFAULT_LABELS,
                    help="legend names for the two variants")
    ap.add_argument("--subtitle", nargs="*", metavar="CASE=TEXT",
                    help="override the run line under a panel title, which "
                         "names the pressure and the support")
    ap.add_argument("--title", nargs="*", metavar="CASE=TEXT",
                    help="override a panel title; a run with external "
                         "tissue support is not the traction-free one the "
                         "default titles name")
    ap.add_argument("--xlabel", nargs="*", metavar="CASE=TEXT",
                    help="override the top row's x label for one panel, "
                         "e.g. where iteration 0 is not the unprestressed "
                         "state")
    ap.add_argument("--font-scale", type=float, default=1.5,
                    help="multiply every size in prestress.plotstyle by "
                         "this.  The style is tuned for a figure printed one "
                         "column wide; this one runs the full text width, so "
                         "it can carry larger type")
    ap.add_argument("--fixed-mass", nargs="*", default=[], metavar="CASE",
                    help="cases whose bottom panel keeps the fixed-mass "
                         "law whatever --mass-law says.  On Latorre's "
                         "cylinder the two laws part: the mass-balance "
                         "release finds no equilibrium near the image")
    ap.add_argument("--mass-law", choices=("balance", "fixed"),
                    default="balance",
                    help="which equilibrated mixture the bottom row "
                         "measures.  'balance' is the mass-balance law: "
                         "elastin does not turn over, so it keeps phi_e J_o/J "
                         "of the current volume and the turning-over families "
                         "take up the rest, which is what a G&R simulation "
                         "run after the prestressing actually does.  'fixed' "
                         "holds the family mass at its homeostatic value, so "
                         "nothing grows -- a diagnostic, not a simulation.  "
                         "The two share a fixed point exactly (both factors "
                         "are 1 at J = J_o), so they differ only where the "
                         "solver stops short; see docs/heart.md.")
    ap.add_argument("--max-iteration", nargs="+", default=None,
                    metavar="N|CASE=N",
                    help="draw AIM iterations 0 to N, 0 being the "
                         "unprestressed state.  The ladders deliberately run "
                         "past the point where the residual settles, so the "
                         "flat tail is measured rather than assumed; the "
                         "figures do not need all of it.  There is a point "
                         "at N, so the axis is labelled at both ends.  Cuts "
                         "the trajectory and the stops together, and applies "
                         "to --ladder2 and --frame-from alike, so a case and "
                         "the ladder framing it are cut at the same place.  "
                         "A bare N cuts every case there; CASE=N cuts one, "
                         "and the cases then get their own x axis -- they "
                         "settle at different iterates (the cylinder by 12, "
                         "the heart by 11, the aorta not until 36) and a "
                         "shared axis has to carry the longest.  The y axis "
                         "stays shared either way, since that is the one the "
                         "three are compared on.")
    ap.add_argument("--bare", action="store_true",
                    help="the presentation the paper figures use: no overall "
                         "title, no run-line subtitles, no legend where only "
                         "one series is drawn, a plain iteration label, and a "
                         "bottom row carrying only the identity and the "
                         "displacement after equilibrated G&R -- no floor "
                         "line, no mass-balance squares.  The one legend left "
                         "is the Gebauer et al. comparison, which is the only "
                         "series a reader cannot infer from the axes.")
    ap.add_argument("--no-suptitle", action="store_true",
                    help="drop the overall title, keeping everything else "
                         "--bare would also drop.  A figure printed with a "
                         "caption under it does not want the caption's "
                         "sentence repeated above the axes as well.")
    ap.add_argument("--top-only", action="store_true",
                    help="just the AIM convergence row; useful while the "
                         "equilibrations that fill the bottom row are still "
                         "running")
    args = ap.parse_args()

    from prestress.plotstyle import save, txt, use
    use()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fs = args.font_scale
    if fs != 1.0:
        # plotstyle stays the single source of truth for the ratios between
        # these; this only moves them all together
        for key in ("font.size", "axes.labelsize", "axes.titlesize",
                    "xtick.labelsize", "ytick.labelsize", "legend.fontsize",
                    "figure.titlesize"):
            plt.rcParams[key] = plt.rcParams[key] * fs
        plt.rcParams["axes.linewidth"] *= 0.5 * (1 + fs)

    ladders = _kv(args.ladder, "ladder")
    xlabels = _kv(args.xlabel, "xlabel")
    TITLES.update(_kv(args.title, "title"))
    SUBTITLES.update(_kv(args.subtitle, "subtitle"))
    for k in args.cases:
        if _base(k) not in CASES:
            raise SystemExit(f"--cases: unknown case {k!r}; "
                             f"pick from {', '.join(CASES)}")

    data = {}
    for c in args.cases:
        try:
            data[c] = load(_base(c), args.root, ladders.get(c))
        except FileNotFoundError as e:
            print(f"  {c}: skipped, missing {e.filename}")
    if not data:
        raise SystemExit("no results found under " + str(args.root))

    # the second variant, drawn in the same frame wherever it exists
    data2: dict = {}
    for c, path in _kv(args.ladder2, "ladder2").items():
        if c not in data:
            continue
        try:
            data2[c] = load(_base(c), args.root, path)
        except FileNotFoundError as e:
            print(f"  {c} (variant 2): skipped, missing {e.filename}")

    # One bare N, or CASE=N pairs.  cut_at(case) -> int or None.
    cuts: dict[str, int] = {}
    cut_all: int | None = None
    per_case = False
    for item in args.max_iteration or ():
        if "=" in item:
            per_case = True
            c, v = item.split("=", 1)
            if _base(c) not in CASES:
                raise SystemExit(f"--max-iteration: unknown case {c!r}; "
                                 f"pick from {', '.join(CASES)}")
            cuts[c] = int(v)
        else:
            cut_all = int(item)

    def cut_at(case: str) -> int | None:
        return cuts.get(case, cut_all)

    for name, d in list(data.items()) + list(data2.items()):
        n = cut_at(name)
        if n is not None:
            _truncate(d, n)

    # The bottom row carries one equilibrated curve.  Both mass laws are
    # measured at every stop, so choosing between them is a swap here rather
    # than a different run: `stops[i][2]` is the fixed-mass answer as loaded
    # and `grown[i]` the mass-balance one.  Swapping leaves `grown` empty, so
    # the dashed mass-balance overlay below draws nothing and the solid curve
    # is the mass-balance one -- there is only ever one G&R answer in the
    # frame, whichever law is named.
    if args.mass_law == "balance":
        for name, d in list(data.items()) + list(data2.items()):
            if name in args.fixed_mass or name.split("_")[0] in args.fixed_mass:
                # one law per panel: drop the mass-balance overlay too
                d["grown"] = []
                continue
            gr = d.get("grown") or []
            if len(gr) != len(d["stops"]) or any(v is None for v in gr):
                print(f"  {name}: no mass-balance column, "
                      f"falling back to fixed mass")
                continue
            d["stops"] = [(it, r, g) for (it, r, _), g in zip(d["stops"], gr)]
            d["grown"] = []
            d["law"] = "balance"
    for name, d in list(data.items()) + list(data2.items()):
        j = 1 if d.get("law") == "balance" else 0
        d["failed"] = [not c[j] for c in (d.get("conv") or [])]

    # With both variants in the frame the legend has to name them.  With
    # only one it usually need not -- but a figure that shows one variant
    # beside a companion showing the other does, so --labels turns the
    # legend on by itself.
    named = bool(args.ladder2) or args.labels is not _DEFAULT_LABELS

    # Ladders that set the frame without appearing in it
    frame_only: list = []
    frame_by_case: dict[str, list] = {}
    for c, path in _kv(args.frame_from, "frame-from").items():
        if c not in data:
            continue
        try:
            fd = load(_base(c), args.root, path)
            n = cut_at(c)
            if n is not None:
                _truncate(fd, n)
            # keyed, so a per-case x axis can use the ladder that frames
            # that case rather than the longest of all three
            frame_only.append(fd)
            frame_by_case.setdefault(c, []).append(fd)
        except FileNotFoundError as e:
            print(f"  {c} (frame): skipped, missing {e.filename}")

    # Every axes is square (set_box_aspect below), so the slots are square
    # too -- otherwise the bottom row floats in a wider box and the two rows
    # drift apart.  A square bottom row also puts the identity line at 45
    # degrees, since its x and y limits are the same.
    nrows = 1 if args.top_only else 2
    fig, axes = plt.subplots(nrows, len(data),
                             figsize=(4.5 * len(data), 5.0 * nrows),
                             squeeze=False)

    # One frame for all three panels, so the floors can be read against each
    # other instead of against three different axes.
    _all = list(data.values()) + list(data2.values()) + frame_only
    pts = [v for d in _all for s_ in d["stops"] for v in s_[1:3]]
    pts += [v for d in _all for v in (d.get("grown") or [])
            if v is not None]
    # with no stops yet the bottom row has no data to set a frame from
    g = np.array(pts, float)
    if len(g):
        g = np.concatenate([g, np.array(GEBAUER23_LADDER, float)[:, [0, 2]]
                            .ravel()])
        bot_lim = (10 ** np.floor(np.log10(g.min())) * 0.5,
                   10 ** np.ceil(np.log10(g.max())))
    else:
        res_all = np.concatenate([d["residual"] for d in _all])
        bot_lim = (10 ** np.floor(np.log10(res_all.min())),
                   10 ** np.ceil(np.log10(res_all.max())))

    # The top row spans every residual any case reached, so no point is
    # clipped off the bottom.  That costs resolution -- the cylinder runs to
    # solver precision and drags the axis down several decades past where any
    # stopping threshold fires -- but a curve that leaves the frame is worse:
    # it hides exactly the stagnation these deep runs were made to show.
    res_all = np.concatenate([d["residual"] for d in _all])
    # half a decade of room below the lowest point, so a floor that lands on
    # a power of ten (the heart's 1.0e-10) is not drawn on the spine
    top_ylim = (10 ** np.floor(np.log10(0.5 * res_all.min())),
                10 ** np.ceil(np.log10(res_all.max())))
    top_xlim = (-0.6, max(len(d["residual"]) for d in _all) - 0.4)

    def xlim_for(case: str):
        """The top row's x limits for one panel.

        Shared by default, so iteration counts are read against each other.
        With per-case cuts the cases are deliberately not comparable along
        x -- that is the point of cutting them differently -- so each panel
        gets the span of its own ladder and the one framing it.
        """
        if not per_case:
            return top_xlim
        ds = [data[case]] + ([data2[case]] if case in data2 else [])
        ds += frame_by_case.get(case, [])
        return (-0.6, max(len(d["residual"]) for d in ds) - 0.4)

    floors: dict[str, float] = {}
    for col, (case, d) in enumerate(data.items()):
        base = _base(case)
        res, stops, c = d["residual"], d["stops"], COLOR[base]

        # --- top: residual against iteration ------------------------------
        ax = axes[0][col]
        # X_1 = x_target in run_aim, so residual[0] is the error with no
        # prestress at all -- plot it as iteration 0, which is what it is
        it = np.arange(0, len(res))
        ax.semilogy(it, res, "-o", color=c, ms=4 * fs, lw=1.6 * fs,
                    zorder=3, label=txt(args.labels[0]) if named else None)
        if case in data2:
            r2 = data2[case]["residual"]
            ax.semilogy(np.arange(0, len(r2)), r2, "--^", color=c,
                        mfc="none", ms=4.5 * fs, lw=1.4 * fs, alpha=0.85,
                        zorder=4, label=txt(args.labels[1]))
            ax.legend(loc="lower left", fontsize=8.5 * fs, framealpha=0.9)
        elif named and data2 and not args.bare:
            ax.legend(loc="lower left", fontsize=8.5 * fs, framealpha=0.9)
        # no marker per stop: every iterate is equilibrated now, so each
        # one is a stop and the squares would sit on every point
        ax.set_xlabel(txt(xlabels.get(case) or (
            "AIM iteration" if args.bare
            else "AIM iteration   (0 = unprestressed)")))
        ax.set_xlim(*xlim_for(case))
        ax.set_ylim(*top_ylim)
        # iteration counts are integers; let matplotlib pick 5s or 10s but
        # never 2.5
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[5, 10]))
        if res.min() < top_ylim[0]:
            ax.annotate(f"continues to {res.min():.1e} mm\n(solver precision)",
                        xy=(0.97, 0.04), xycoords="axes fraction",
                        ha="right", va="bottom", fontsize=7.5 * fs, color=c)
        if col == 0:
            ax.set_ylabel(LBL_U)
        else:
            ax.tick_params(labelleft=False)
        # the run line is dropped for the elastic heart, which is a
        # different simulation from the mixture SUBTITLES describes
        sub_ = SUBTITLES.get(case, SUBTITLES.get(base))
        if base == "heart" and d["elastic"]:
            sub_ = "elastic, no mixture"
        # the same pad whether or not a run line follows, so the geometry
        # names sit on one baseline across the row
        ax.set_title(_emph(txt(TITLES.get(case, TITLES[base]))),
                     pad=8 if args.bare else 22)
        if sub_ and not args.bare:
            # a second set_title would overwrite the first: same slot
            ax.annotate(_emph(txt(sub_)), xy=(0.5, 1.015),
                        xycoords="axes fraction", ha="center", va="bottom",
                        fontsize="small", color="0.3")
        _decade_grid(ax)

        if args.top_only:
            continue

        # --- bottom: what the stop costs ----------------------------------
        ax = axes[1][col]
        if d["elastic"]:
            lo, hi = bot_lim
            # the panel's own paragraph is centred where the label would
            # go, and with no ladder to compare there is nothing to read
            # against the line anyway
            _identity(ax, lo, hi, fs, legend_label="identity",
                      labelled=False)
            ax.text(0.5, 0.42,
                    "purely elastic:\nno constrained mixture,\nso no separate "
                    "equilibration.\nThe AIM residual *is*\nthe spurious "
                    "displacement.",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=9 * fs, color="0.25")
        else:
            r_aim = np.array([s[1] for s in stops])
            r_eq = np.array([s[2] for s in stops])
            lo, hi = bot_lim
            _identity(ax, lo, hi, fs,
                      legend_label=None if args.bare else "identity",
                      below=bool(len(stops)) and
                      float(np.median(r_eq / r_aim)) > 3)
            if not len(stops):
                # AIM done, equilibrations still running: the frame and the
                # identity line are honest, an empty panel is the point
                ax.text(0.5, 0.5, "equilibrations\nstill running",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=9 * fs, color="0.45")
                ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
                ax.set_xlabel(LBL_U)
                if col == 0:
                    ax.set_ylabel(txt("after equilibrated G&R:") + "\n"
                                  + txt("residual  ")
                                  + LBL_u + txt("  ") + r"$[\mathrm{mm}]$")
                else:
                    ax.tick_params(labelleft=False)
                _decade_grid(ax)
                continue
            lab = txt(args.labels[0]) if named else "equilibrated"
            if d.get("region"):
                lab += f" ({d['region']})"
            bad = np.array(d.get("failed") or [False] * len(r_aim), bool)
            if len(bad) != len(r_aim):
                bad = np.zeros(len(r_aim), bool)
            # NaN breaks the line, so it joins only consecutive iterates
            # that both settled
            y_ok = np.where(bad, np.nan, r_eq)
            ax.loglog(r_aim, y_ok, "-o", color=c, ms=5 * fs,
                      lw=1.6 * fs, label=None if args.bare else lab)
            if bad.any():
                # where the solve stopped, not an equilibrium: open
                # markers, no line through them
                ax.loglog(r_aim[bad], r_eq[bad], "o", color=c, mfc="white",
                          mew=1.2 * fs, ms=5 * fs, ls="none", zorder=4,
                          label=txt("did not converge (state reached)"))
            # Where a G&R simulation started from that iterate comes to
            # rest: the same equilibrated mixture with the fibre mass free
            # to follow the volume change, rather than held at its
            # homeostatic value.  The two coincide wherever the prestress is
            # good, because the mass laws agree at J = J_o, so a visible gap
            # is prestress error that growth has amplified.
            if case in data2 and data2[case]["stops"] and not args.bare:
                st2 = data2[case]["stops"]
                ax.loglog([t[1] for t in st2], [t[2] for t in st2],
                          "--^", color=c, mfc="none", ms=5.5 * fs,
                          lw=1.4 * fs, alpha=0.85,
                          label=txt(args.labels[1]))
            gr = [v for v in (d.get("grown") or []) if v is not None]
            if len(gr) == len(r_aim) and not data2 and not args.bare:
                ax.loglog(r_aim, np.asarray(gr, float), "--s",
                          color=c, mfc="none", ms=5 * fs, lw=1.3 * fs,
                          alpha=0.75,
                          label=txt("after G&R (mass balance)"))
            # The floor is what you get for converging the AIM all the way,
            # so read it at the tightest stop rather than as the minimum --
            # on the heart the loosest stop happens to sit lowest, and
            # r_eq.min() would name that instead.
            floor = float(r_eq[np.argmin(r_aim)])
            # Name it when the AIM tightened far more than the answer
            # improved.  Testing r_eq.max()/floor instead would miss exactly
            # the strongest case -- a ladder that is *already* on its floor at
            # the loosest stop, which is flat and so looks like no floor.
            # 10, not 3: the cylinder's equilibrated residual follows its AIM
            # residual at ratios that wander between 7 and 157, which
            # compresses its span by 3 without any floor
            if ((r_aim.max() / r_aim.min()) / (r_eq.max() / r_eq.min()) > 10
                    and not args.bare):
                ax.axhline(floor, color=c, lw=0.9 * fs, ls="--", alpha=0.6)
                floors[case] = floor
            loc = "lower right"
            # The legend names one reference series, so it is secondary to
            # the axis labels and need not grow with them: at --font-scale 2
            # the full-width label is wider than the panel and the box hangs
            # out past the spine.  Damp it, and tighten the padding.
            leg_kw = dict(loc=loc, framealpha=0.9,
                          fontsize=plt.rcParams["legend.fontsize"] * 0.62,
                          borderpad=0.4, handlelength=1.8,
                          handletextpad=0.5, borderaxespad=0.5)
            if base == "heart":
                g = np.array(GEBAUER23_LADDER, float)
                ax.loglog(g[:, 0], g[:, 2], "-^", color=GEBAUER_COLOR,
                          ms=5.5 * fs, lw=1.5 * fs,
                          label=_emph(txt("Gebauer et al. 2023 "
                                          "(idealized LV)")))
                ax.legend(**leg_kw)
            elif (data2 or bad.any()) and not args.bare:
                ax.legend(**leg_kw)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        # deliberately the same string as the top row's ylabel:
        # it is the same number, read along a different axis
        ax.set_xlabel(LBL_U)
        if col == 0:
            ax.set_ylabel(LBL_u_SHORT if args.bare else
                          (txt("after equilibrated G&R:") + "\n"
                           + txt("residual  ")
                           + LBL_u + txt("  ") + r"$[\mathrm{mm}]$"))
        else:
            ax.tick_params(labelleft=False)
        _decade_grid(ax)

    for row in axes:
        for ax in row:
            ax.set_box_aspect(1)

    if args.bare or args.no_suptitle:
        pass
    elif args.top_only:
        fig.suptitle(txt("AIM convergence"))
    else:
        fig.suptitle(txt("AIM convergence (top) and what survives "
                         "equilibrated G&R (bottom)") + "\n"
                     + txt("the AIM residual is the top row's y axis and "
                           "the bottom row's x axis"))
    # h_pad is in font-size units, so it already grows with --font-scale;
    # 2.2 of a doubled font opens a band of white between the rows wider
    # than either row's x label needs.  Hold the physical gap roughly fixed.
    fig.tight_layout(h_pad=2.2 / max(1.0, fs))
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
