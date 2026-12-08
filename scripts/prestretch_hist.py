#!/usr/bin/env python3
"""Principal stretches of the elastin prestretch, as histograms.

The manuscript's Fig. 5 histograms the three principal stretches of
``G_e`` -- the elastin prestretch -- "at all integration points of the
aortic geometry (bin width 0.005)".  ``G_e`` is the map from the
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
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CASES = ("cylinder", "aorta", "heart")
#: the colour of the lambda = 1 reference line
UNITY = "#c0392b"
TITLES = {"cylinder": "Idealized aorta",
          "aorta": "@In vivo@ aorta",
          "heart": "@In vivo@ four-chamber heart"}
# the manuscript binned at 0.005; --binw overrides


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


def _cylinder(ladder: Path, preset: str = "implied") -> tuple:
    """The cylinder AIM-E fixed point, recomputed -- it stores no iterates."""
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
                                  thickness_frac)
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
        X, x, el, et = _cylinder(ladder, args.preset)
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

    # One frame for all nine panels, so every stretch of every case is read
    # on the same scale, and one count axis per row, so the three components
    # of a case are read against each other.  The extent is the full data
    # range -- nothing is trimmed.  The aorta's first principal stretch
    # reaches 2.02 and its third 0.656 at a handful of the badly distorted
    # wedges near the branch junctions (det G_e runs 0.85-1.94 there), so
    # the frame is far wider than the bulk of any distribution; the count
    # axis is logarithmic, which is what keeps a one-point bin and a
    # half-million-point bin on the same panel.
    bw = args.binw
    if args.xlim:
        lo, hi = args.xlim
    else:
        lo = min(d.min() for d in data.values())
        hi = max(d.max() for d in data.values())
    edges = np.arange(np.floor(lo / bw) * bw,
                      np.ceil(hi / bw) * bw + bw, bw)

    titles = dict(TITLES)
    for spec in (args.title or []):
        k, _, v = spec.partition("=")
        titles[k] = v

    nrow = len(data)
    fig, axes = plt.subplots(nrow, 3, figsize=(4.6 * 3, 3.2 * nrow),
                             squeeze=False, sharex="all", sharey="row")
    for i, (case, lam) in enumerate(data.items()):
        for j in range(3):
            ax = axes[i][j]
            ax.set_axisbelow(True)
            ax.grid(True, which="major", color="0.85", lw=0.5 * fs,
                    zorder=0)
            ax.grid(True, which="minor", color="0.93",
                    lw=0.4 * fs, zorder=0)
            ax.hist(lam[:, j], bins=edges, color="black", zorder=2)
            med = float(np.median(lam[:, j]))
            # lambda = 1 is the only number on this axis with a meaning of
            # its own -- a constituent neither stretched nor compressed --
            # so it is drawn, in colour, on every panel; the median is the
            # number the manuscript quotes, so it is drawn too, dashed.
            ax.axvline(1.0, color=UNITY, lw=0.9 * fs, zorder=3)
            ax.axvline(med, color="black", ls="--", lw=1.2 * fs, alpha=0.6,
                       zorder=4)
            n_out = int(((lam[:, j] < edges[0])
                         | (lam[:, j] > edges[-1])).sum())
            note = (f"median {med:.3f}\n"
                    f"range {lam[:, j].min():.3f}-{lam[:, j].max():.3f}")
            if n_out:
                # say what the frame hides, so the range above cannot be
                # mistaken for the extent of the axis
                note += f"\n{n_out} off axis"
            # these distributions sit hard against one end of the shared
            # frame, so the note goes to whichever corner the bars are not in
            right = (med - edges[0]) / (edges[-1] - edges[0]) > 0.5
            # zoomed in, the bars reach the top of both corners, so the note
            # needs a mat to stay legible wherever it lands
            ax.annotate(txt(note), xy=(0.03 if right else 0.97, 0.95),
                        xycoords="axes fraction",
                        ha="left" if right else "right", va="top",
                        fontsize=7.5 * fs, zorder=5,
                        bbox=dict(boxstyle="square,pad=0.25", facecolor="white",
                                  edgecolor="none"))
            if i == 0:
                # math, so it must not go through txt(), which escapes the
                # braces and underscores it is made of
                ax.set_title(rf"$G_{{e,\,\mathrm{{principal}}{j + 1}}}$")
            if i == nrow - 1:
                ax.set_xlabel(txt("principal stretch  ") + r"$[-]$")
            if j == 0:
                ax.set_ylabel(txt("integration points"))
            ax.set_yscale("log")
        # Headroom above the tallest bar of the row, so the note sits on white
        # rather than on the distribution: zoomed in, the peaks reach the top
        # of the frame and a semi-transparent mat reads as a second colour in
        # the data.  sharey="row" means one call does the row.
        peak = max(np.histogram(lam[:, j], bins=edges)[0].max()
                   for j in range(3))
        axes[i][0].set_ylim(0.6, peak * 300)
        # the geometry, once per row, on the left-hand panel
        axes[i][0].set_xlim(edges[0], edges[-1])
        # A tick ladder that always lands on 1.000, so the unity line is a
        # labelled gridline too.  Labels every 0.10 and gridlines every 0.05:
        # nine panels at this font size cannot carry a label every 0.05
        # without the numbers running into each other.
        axes[i][0].xaxis.set_major_locator(MultipleLocator(0.10))
        axes[i][0].xaxis.set_minor_locator(MultipleLocator(0.05))
        if i == nrow - 1:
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
    ap.add_argument("--title", nargs="*", metavar="CASE=TEXT",
                    help="override a row label; the defaults are the "
                         "names the convergence figure uses")
    ap.add_argument("--no-suptitle", action="store_true",
                    help="drop the overall title, for a figure that "
                         "is printed with a caption under it")
    ap.add_argument("--font-scale", type=float, default=1.4)
    ap.add_argument("--xlim", type=float, nargs=2, metavar=("LO", "HI"),
                    default=None,
                    help="clip the shared frame to this stretch range, so the "
                         "bulk of the distributions is readable. A handful of "
                         "badly shaped wedges at the aortic branch junctions "
                         "otherwise stretch the frame to 3.1 and squeeze every "
                         "panel into one bar. Each panel then reports its own "
                         "full range and how many points the frame hides.")
    ap.add_argument("--binw", type=float, default=0.001,
                    help="histogram bin width (the manuscript used 0.005)")
    args = ap.parse_args()

    if args.extract:
        if not args.ladder or not args.out:
            raise SystemExit("--extract needs --ladder and --out")
        extract(args)
    else:
        draw(args)


if __name__ == "__main__":
    main()
