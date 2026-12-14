#!/usr/bin/env python3
"""Convergence of each iteration variant, on all three geometries.

The top panel of Fig. 2 asks how fast the AIM residual falls on one
geometry.  This asks something narrower and more useful for choosing an
iteration: with the geometry, the mesh and the forward model all held
fixed, how does the residual fall for each way of driving the fixed
point -- and does the ordering survive changing the geometry?  That last
part is the whole question, because every setting in this work was tuned
on the mouse cylinder and then assumed to carry.

Two x-axes, and the difference is not cosmetic.  Against the iterate k
(the default, matching Fig. 2) a Jacobian-free Newton step counts as one
iterate while costing ten to twenty forward solves, so the panel flatters
it.  ``--x solves`` counts forward solves instead, which is what the
wall clock is made of and the only axis on which the variants can be
compared honestly.  Expect the ordering to change between them; if it
does not, that is worth knowing too.

    python scripts/plot_method_convergence.py
    python scripts/plot_method_convergence.py --x solves
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prestress import plotstyle

CASES = ("cylinder", "aorta", "heart")
TITLES = {"cylinder": "Idealized aorta",
          "aorta": "@In vivo@ aorta",
          "heart": "@In vivo@ four-chamber heart"}
# Defaults match what launch_convergence.sh and the local cylinder runs
# write.  A missing directory is skipped with a note, so this draws
# whatever has finished rather than failing on a job still queued.
DEFAULTS = {
    # convp_cyl_*, not conv_cyl_*: the latter are the mouse-DTA inverse
    # recovery, a different and much worse conditioned problem, and putting
    # them beside the other two panels invited a comparison that is not
    # there. Every panel here is the equilibrated AIM prestress, which is
    # what figure 2 shows. JFNK is left out for the same reason -- it was
    # only ever run on the recovery problem.
    # The plain entry is Algorithm 1 as published -- Aitken alone, no
    # Anderson columns -- so the figure shows what the acceleration buys
    # over the baseline rather than only comparing two accelerations.
    "cylinder": [("Algorithm 1, Aitken only", "convp_cyl_plain"),
                 ("Algorithm 1 + Anderson 5", "convp_cyl_anderson"),
                 ("Algorithm 1 + IQN-ILS 5", "convp_cyl_iqn-ils")],
    "aorta": [("Algorithm 1, Aitken only", "conv_aorta_plain"),
              ("Algorithm 1 + Anderson 5", "conv_aorta_anderson"),
              ("Algorithm 1 + IQN-ILS 5", "conv_aorta_iqn-ils")],
    "heart": [("Algorithm 1, Aitken only", "conv_heart_plain"),
              ("Algorithm 1 + Anderson 5", "conv_heart_anderson"),
              ("Algorithm 1 + IQN-ILS 5", "conv_heart_iqn-ils")],
}
STYLE = {"Algorithm 1, Aitken only": dict(color="#888888", marker="d"),
         "Algorithm 1 + Anderson 5": dict(color="black", marker="o"),
         "Algorithm 1 + IQN-ILS 5": dict(color="#1f77b4", marker="s"),
         "JFNK, untuned": dict(color="#d62728", marker="^")}

LBL_U = r"AIM residual  $\max\Vert\mathbf{U}\Vert$  $[\mathrm{mm}]$"


def history(path: Path):
    """``(residual, solves)`` for one run, from whichever file holds it.

    The cylinder driver writes recover.json and the two in vivo drivers
    write iterates.npz; both carry the trajectory, under different names.
    ``solves`` is None where the run did not record it, which means one
    solve per iterate -- true for everything except JFNK.
    """
    j = path / "recover.json"
    if j.is_file():
        d = json.loads(j.read_text()).get("aim", {})
        if "history" in d:
            n = d.get("solves")
            return [float(v) for v in d["history"]], n
        # a run from before the history was stored keeps only its last value
        if "residual" in d:
            print(f"  {path.name}: only the final residual was stored; "
                  f"re-run to get the curve")
            return None, None
    z = path / "iterates.npz"
    if z.is_file():
        return [float(v) for v in np.load(z)["residual"]], None
    # iterates.npz holds every configuration -- hundreds of MB on the two
    # in vivo geometries -- so cluster runs are reduced to the curve there
    # and only that is fetched back
    r = path / "residual.json"
    if r.is_file():
        return [float(v) for v in json.loads(r.read_text())["residual"]], None
    return None, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("output"))
    ap.add_argument("--out", type=Path,
                    default=Path("output/fig_method_convergence.pdf"))
    ap.add_argument("--x", choices=("iterate", "solves"), default="iterate",
                    help="iterate k matches Fig. 2; solves is the honest "
                         "cost axis when a variant spends many per iterate")
    ap.add_argument("--png", action="store_true")
    for c in CASES:
        ap.add_argument(f"--{c}", nargs="*", metavar="LABEL=DIR", default=None,
                        help=f"override the runs drawn in the {c} panel")
    args = ap.parse_args()

    plotstyle.use()
    fig, axes = plt.subplots(1, len(CASES), figsize=(plotstyle.TEXT_WIDTH, 2.9),
                             sharey=True)
    drawn = 0
    for ax, case in zip(axes, CASES):
        spec = getattr(args, case)
        runs = ([tuple(s.split("=", 1)) for s in spec] if spec
                else DEFAULTS[case])
        for label, rel in runs:
            d = args.root / rel
            res, solves = history(d)
            if not res:
                print(f"  {case}: {label} -- nothing at {d}")
                continue
            if args.x == "solves" and solves:
                # spread the iterates over the solves actually spent; the
                # per-iterate counts are not stored, only the total
                x = np.linspace(solves / len(res), solves, len(res))
            else:
                x = np.arange(1, len(res) + 1)
            ax.semilogy(x, res, lw=1.2, ms=3.2, mfc="none",
                        label=plotstyle.txt(label),
                        **STYLE.get(label, dict(color="gray", marker="x")))
            drawn += 1
        ax.set_title(plotstyle.emph(plotstyle.txt(TITLES[case])))
        ax.set_xlabel(plotstyle.txt(
            "forward solves" if args.x == "solves" else "iteration $k$"))
        ax.grid(True, which="both", alpha=0.25, lw=0.5)
        if not ax.lines:                      # a panel whose jobs are queued
            ax.text(0.5, 0.5, plotstyle.txt("not yet run"), ha="center",
                    va="center", transform=ax.transAxes, color="0.55")
            ax.set_xticks([])
    if not drawn:
        print("nothing to draw")
        return 1
    axes[0].set_ylabel(LBL_U)
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    out = plotstyle.save(fig, args.out, png=args.png)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
