#!/usr/bin/env python3
"""Principal stretches of the elastin prestretch, as histograms.

The manuscript's Fig. 5 histograms the three principal stretches of
``G_e`` -- the elastin prestretch -- at all integration points of the
cylinder, the aorta and the heart.  ``G_e`` is the map from the
prestressed reference configuration the AIM finds to the imaged one,

    G_e = F_o = dx / dX* ,

so its principal stretches are ``sqrt(eig(F_o^T F_o))``, sorted large to
small.  For an incompressible wall their product is 1, which is the cheapest
check that the tensor is the right way round: the manuscript's cylinder
medians 1.172, 0.937, 0.912 multiply to 1.002.

Only elements that actually carry prestress are counted.  On the cylinder and
the aorta that is every element; on the heart it is the myocardium, materials
1-4, since material 5 is the great vessels -- a soft isotropic support with no
homeostatic state and so no prestretch to report.

The aorta and the heart need their source meshes, which live on the cluster,
so this runs in two steps:

    # on the cluster, once per case
    python scripts/prestretch_hist.py --extract aorta \\
        --ladder output/aorta_k1_p97_v2 --out output/prestretch_aorta.npz

    # locally, after rsyncing the npz files back
    python scripts/prestretch_hist.py --out-fig output/fig_prestretch.pdf --png

The npz holds one ``(n_gp, 3)`` float32 array, which is a few MB even for the
heart's 1.3 million integration points -- far less than shipping the iterates.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CASES = ("cylinder", "aorta", "heart")
#: the two lines drawn on every panel, over bars light enough to show them
UNITY = "#d62728"          # lambda = 1, solid
MEDIAN = "#0b4fd6"         # the median, dotted
BARS = "0.52"
ORDINALS = ("First", "Second", "Third")
TITLES = {"cylinder": "Idealized aorta",
          "aorta": "@In vivo@ aorta",
          "heart": "@In vivo@ four-chamber heart"}


# ----------------------------------------------------------------- extract

def principal_stretches(X: np.ndarray, x: np.ndarray, elements: np.ndarray,
                        elem_type: str) -> np.ndarray:
    """``(n_elem * n_gp, 3)`` principal stretches of ``F_o = dx/dX``.

    Sorted large to small, so column 0 is the first principal stretch.
    """
    from prestress.kinematics import deformation_gradients

    F = deformation_gradients(X, x, elements, elem_type)   # (ne, ng, 3, 3)
    C = np.einsum("egki,egkj->egij", F, F)                 # F^T F, symmetric
    # eigvalsh is the symmetric solver: real, ascending, and far steadier
    # here than the general one, which can return tiny imaginary parts
    lam2 = np.linalg.eigvalsh(C)
    lam = np.sqrt(np.clip(lam2, 0.0, None))
    return lam[..., ::-1].reshape(-1, 3).astype(np.float32)


def _cylinder(ladder: Path, preset: str = "implied",
              iterate: int | None = None) -> tuple:
    """The cylinder's stress-free configuration.

    Latorre's vessel is read from a ``mouse_dta.py --recover --store-all``
    folder.  Any other folder is the older cylinder, whose AIM-E stored no
    iterates, so its fixed point is recomputed.
    """
    if (ladder / "recover.json").is_file():
        from mouse_dta import load_run
        X, x, el, et, k = load_run(ladder, iterate)
        print(f"  cylinder: {ladder}, iterate {k}")
        return X, x, el, et
    from prestress import PRESETS, CylinderGeometry
    from prestress.aim import make_mbe_solver, run_aim
    from prestress.febio import _as_model
    from prestress.mesh import build_cylinder_mesh

    mat = PRESETS[preset]
    mesh = build_cylinder_mesh(CylinderGeometry())
    model = _as_model(mesh)
    x = mesh.nodes
    nx, ny = x[:, 0], x[:, 1]
    rr = np.hypot(nx, ny)
    rr[rr == 0.0] = 1.0
    fibers = [np.column_stack([-ny / rr, nx / rr, np.zeros_like(rr)])]
    solve = make_mbe_solver(model, mat, mat.pressure, ladder / "aim_prestretch",
                            fibers, n_steps=5)
    aim = run_aim(mesh, solve, max_iter=18, verbose=False)
    print(f"  cylinder AIM-E: {aim.iterations} iterations, "
          f"residual {aim.residual[-1]:.3e} mm")
    return aim.configs[-1], x, model.elements, model.elem_type


def _aorta(ladder: Path, src: str, thickness_frac: float, k_outer: float):
    from prestress.febio import wall_model
    from prestress.ladder import load_iterates
    from run_aorta import build_wall

    _, mesh, _, _, _ = build_wall(Path("output/aorta/radius.npz"), src,
                                  thickness_frac, run=ladder)
    model = wall_model(mesh, k_outer=k_outer)
    configs, res = load_iterates(ladder)
    print(f"  aorta: {len(configs)} iterates, "
          f"final residual {res[-1]:.3e} mm")
    return configs[-1], mesh.nodes, model.elements, model.elem_type


def _heart(ladder: Path, mesh_path: str):
    from prestress.heart import CHAMBERS, heart_model, load_heart
    from prestress.ladder import load_iterates

    h = load_heart(mesh_path, surfaces={**CHAMBERS, "vessels": "dsurf20",
                                        "epi": "dsurf8", "base": "dsurf19"})
    model, _ = heart_model(h)
    configs, res = load_iterates(ladder)
    print(f"  heart: {len(configs)} iterates, "
          f"final residual {res[-1]:.3e} mm")
    if h.material is None:
        raise SystemExit("heart mesh carries no material ids, so the "
                         "prestressed elements cannot be picked out")
    keep = np.isin(h.material, h.MYOCARDIUM)
    print(f"  myocardium: {keep.sum()} of {len(keep)} elements "
          f"({100 * keep.mean():.1f} %); the rest is great vessels, "
          f"which carry no prestress")
    return configs[-1], h.nodes, model.elements[keep], model.elem_type


def extract(args) -> None:
    ladder = Path(args.ladder)
    if args.extract == "cylinder":
        X, x, el, et = _cylinder(ladder, args.preset, args.iterate)
    elif args.extract == "aorta":
        X, x, el, et = _aorta(ladder, args.src, args.thickness_frac,
                              args.k_outer)
    else:
        X, x, el, et = _heart(ladder, args.mesh)

    lam = principal_stretches(X, x, el, et)
    det = lam.prod(axis=1)
    print(f"  {len(lam)} integration points over {len(el)} elements")
    print(f"  medians  {np.median(lam[:, 0]):.4f}  "
          f"{np.median(lam[:, 1]):.4f}  {np.median(lam[:, 2]):.4f}")
    print(f"  det G_e: median {np.median(det):.6f}, "
          f"range {det.min():.4f}-{det.max():.4f} (1 if incompressible)")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, stretches=lam)
    print(f"  wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


# -------------------------------------------------------------------- plot

def column_frames(stretches, pad: float = 0.004, step: float = 0.01,
                  include_one: bool = True) -> list:
    """The tightest stretch range per column that holds every point and 1.

    All three have the same width, that of the widest, so a narrow
    distribution still looks narrow beside a wide one.  ``include_one=False``
    drops the 1, for a case whose elastin is nowhere near unstretched.
    """
    one = (1.0,) if include_one else ()
    n = []                                              # in units of step
    for j in range(3):
        lo = min([*one, *(float(d[:, j].min()) for d in stretches)]) - pad
        hi = max([*one, *(float(d[:, j].max()) for d in stretches)]) + pad
        n.append((int(np.floor(lo / step)), int(np.ceil(hi / step))))
    width = max(b - a for a, b in n)
    out = []
    for a, b in n:
        a -= (width - (b - a)) // 2
        out.append((a * step, (a + width) * step))
    return out


def draw(args) -> None:
    from plot_convergence import _emph
    from prestress.plotstyle import save, txt, use

    use()
    import matplotlib.pyplot as plt

    fs = args.font_scale
    if fs != 1.0:
        for key in ("font.size", "axes.labelsize", "axes.titlesize",
                    "xtick.labelsize", "ytick.labelsize", "legend.fontsize",
                    "figure.titlesize"):
            plt.rcParams[key] = plt.rcParams[key] * fs
        plt.rcParams["axes.linewidth"] *= 0.5 * (1 + fs)

    root = Path(args.root)
    data = {}
    for c in [c for c in CASES if c in args.cases]:
        p = root / f"prestretch_{c}.npz"
        if not p.is_file():
            print(f"  {c}: skipped, no {p}")
            continue
        data[c] = np.load(p)["stretches"]

    if not data:
        raise SystemExit("no prestretch npz files found under " + str(root))

    # One frame per column, so the three cases are read against each other,
    # and one count axis per row, so the three stretches of a case are.  The
    # count axis is logarithmic, which is what keeps a one-point bin and a
    # half-million-point bin on the same panel.
    # A case in --own-axes gets a frame of its own, from its points alone:
    # Latorre's vessel carries an elastin prestretch near 1.9, 1.6 and 0.33,
    # and a frame shared with the aorta and the heart, which sit within a
    # fifth of 1, would squeeze both of them into a sliver.
    bw = args.binw
    own = [c for c in data if c in (args.own_axes or [])]
    shared = [data[c] for c in data if c not in own]
    if args.xlim:
        frames = [tuple(args.xlim)] * 3
    else:
        frames = column_frames(shared) if shared else None
    row_frames = {c: (column_frames([data[c]], include_one=False)
                      if c in own else frames) for c in data}

    titles = dict(TITLES)
    for spec in (args.title or []):
        k, _, v = spec.partition("=")
        titles[k] = v

    nrow = len(data)
    fig, axes = plt.subplots(nrow, 3, figsize=(4.6 * 3, 3.2 * nrow),
                             squeeze=False, sharey="row")
    for i, (case, lam) in enumerate(data.items()):
        peak = 0.0
        for j in range(3):
            ax = axes[i][j]
            ax.set_axisbelow(True)
            ax.grid(True, which="major", color="0.85", lw=0.5 * fs,
                    zorder=0)
            lo, hi = row_frames[case][j]
            edges = np.arange(round(lo / bw), round(hi / bw) + 1) * bw
            # one outline, not one box per bin: PDF viewers show seams between
            peak = max(peak, ax.hist(lam[:, j], bins=edges, color=BARS,
                                     histtype="stepfilled", zorder=2)[0].max())
            # lambda = 1 is the only number on this axis with a meaning of
            # its own -- a constituent neither stretched nor compressed --
            # and the median is the number the manuscript quotes.  Where they
            # coincide the dots let the red through.
            ax.axvline(1.0, color=UNITY, lw=1.6 * fs, zorder=3)
            ax.axvline(float(np.median(lam[:, j])), color=MEDIAN,
                       ls=(0, (1.0, 1.1)), lw=1.6 * fs, zorder=4)
            n_out = int(((lam[:, j] < lo) | (lam[:, j] > hi)).sum())
            if n_out:
                print(f"  {case}: {n_out} points outside {lo:.2f}-{hi:.2f} "
                      f"in column {j + 1}, say so in the caption")
            if i == 0:
                # math, so it must not go through txt(), which escapes the
                # braces and underscores it is made of
                ax.set_title(rf"$\lambda_{{{j + 1}}}^{{e}}$",
                             fontsize=1.25 * plt.rcParams["axes.titlesize"],
                             pad=6 * fs)
            if i == nrow - 1:
                ax.set_xlabel(txt(f"{ORDINALS[j]} principal stretch"))
            if j == 0:
                ax.set_ylabel(txt("integration points"))
            ax.set_yscale("log")
        # sharey="row", so one call does the row
        axes[i][0].set_ylim(0.6, 3 * peak)
        fr = row_frames[case]
        width = fr[0][1] - fr[0][0]
        # a ladder that always lands on 1, so that line has a label too, and
        # no more than about five labels whatever the width
        tick = next(t for t in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0)
                    if width / t <= 5.5)
        labelled = i == nrow - 1 or case in own
        for j in range(3):
            axes[i][j].set_xlim(*fr[j])
            axes[i][j].xaxis.set_major_locator(MultipleLocator(tick))
            axes[i][j].xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            axes[i][j].tick_params(labelbottom=labelled)
        if labelled:
            # the only tick label that means something on its own; red ties
            # it to the line drawn at the same place in every panel
            fig.canvas.draw()
            for ax in axes[i]:
                for t in ax.get_xticklabels():
                    if abs(t.get_position()[0] - 1.0) < 1e-9:
                        t.set_color(UNITY)
        axes[i][0].annotate(
            _emph(txt(titles[case])), xy=(-0.30, 0.5),
            xycoords="axes fraction", rotation=90, ha="center", va="center",
            fontsize=plt.rcParams["axes.titlesize"])

    if args.no_suptitle:
        fig.tight_layout(rect=(0.02, 0, 1, 1))
    else:
        fig.suptitle(txt("Principal stretches of the elastin prestretch ")
                     + r"$\mathbf{G}_{e}$"
                     + txt(", prestressed elements only"))
        fig.tight_layout(rect=(0.02, 0, 1, 0.96))
    out = Path(args.out_fig)
    save(fig, out, png=args.png)
    print(f"wrote {out}" + ("  (+ .png)" if args.png else ""))
    for case, lam in data.items():
        qs = [np.percentile(lam[:, j], [0, 50, 100]) for j in range(3)]
        print(f"  {case:9s} n={len(lam):>9d}  " + "  ".join(
            f"p{j + 1} {a[1]:.3f} ({a[0]:.3f}-{a[2]:.3f})"
            for j, a in enumerate(qs)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", choices=CASES,
                    help="compute one case's stretches and write --out")
    ap.add_argument("--ladder", default=None,
                    help="the AIM-E run directory to take the fixed point from")
    ap.add_argument("--out", default=None, help="npz to write when extracting")
    ap.add_argument("--iterate", type=int, default=None,
                    help="cylinder from a mouse_dta.py run: the iterate, "
                         "counted from 1 (default: the floor criterion)")
    # rebuilding the aorta and the heart needs the same arguments their
    # drivers were given, or the mesh is not the one the AIM ran on
    from run_aorta import SRC
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--thickness-frac", type=float, default=0.10)
    ap.add_argument("--k-outer", type=float, default=1.0)
    ap.add_argument("--mesh", default="eva.vtu", help="heart mesh")
    ap.add_argument("--preset", default="implied",
                    help="cylinder material; 'paper' is the manuscript's "
                         "c_e = 1000 kPa, 'implied' the 260 kPa its own "
                         "numbers imply (see docs/corrections.md)")
    # plotting
    ap.add_argument("--root", default="output")
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--out-fig", default="output/fig_prestretch.pdf")
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--own-axes", nargs="*", metavar="CASE", default=[],
                    help="cases whose row gets stretch axes of its own "
                         "instead of sharing each column's")
    ap.add_argument("--title", nargs="*", metavar="CASE=TEXT",
                    help="override a row label; the defaults are the "
                         "names the convergence figure uses")
    ap.add_argument("--no-suptitle", action="store_true",
                    help="drop the overall title, for a figure that "
                         "is printed with a caption under it")
    ap.add_argument("--font-scale", type=float, default=1.4)
    ap.add_argument("--xlim", type=float, nargs=2, metavar=("LO", "HI"),
                    default=None,
                    help="one stretch range for all nine panels. The default "
                         "is a range per column, all of the same width and as "
                         "tight as holds every point. Aorta runs on the old "
                         "decimated mesh need this: folded wedges at the branch "
                         "roots stretch their range to 3.1. Points left out "
                         "are counted on the terminal.")
    # Freedman-Diaconis asks for 0.0001 to 0.0008 here, but it fits the bulk of
    # the distribution, and these are read in the tails, on a log axis.  At
    # 0.001 a third of the aorta's bins above 1.10 are empty.  0.002 fills most
    # of them, still separates the cylinder's layers, which 0.004 merges, and
    # puts a bin edge on 1 and on every tick.
    ap.add_argument("--binw", type=float, default=0.002,
                    help="histogram bin width")
    args = ap.parse_args()

    if args.extract:
        if not args.ladder or not args.out:
            raise SystemExit("--extract needs --ladder and --out")
        extract(args)
    else:
        draw(args)


if __name__ == "__main__":
    main()
