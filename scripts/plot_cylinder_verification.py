#!/usr/bin/env python3
"""Fig. 2 and Table 2: the recovered cylinder against its analytical solutions.

Three panels, or A and B alone with ``--no-update-panel``, as the paper
draws it: its update is the one main settled on (Aitken with Anderson
acceleration), and panel C compares it with alternatives it does not use.

A   Circumferential prestretch of elastin through the wall.  The nodal values
    are ``r / R`` with the stress-free radius the AIM returned for that node,
    so nothing is averaged or interpolated.
B   Relative L2 error of the stress-free positions and of the prestretch
    against the number of elements through the wall, from
    ``l2_convergence.measure``.
C   AIM residual against iteration for the three updates, same mesh and
    start.

The numbers behind all three, and those of Table 2, are written to a JSON file
next to the figure, and ``--from-json`` redraws it without the runs.

A mesh whose run is no longer at hand can be given by its errors alone with
``--reported N_R=E_X,E_G,BEST_X,BEST_G`` (in percent).  It appears in panel B
only, and ``--reported-from`` is stored with it as its source.  A run given
with ``--mesh`` takes precedence over a reported one with the same N_R.

    python scripts/plot_cylinder_verification.py \\
        --mesh RUN_R03 RUN_R04 RUN_R06 RUN_R08 \\
        --update Aitken=RUN "Anderson=RUN" "IQN-ILS=RUN" \\
        --out manuscript/figures/figure2.pdf
    python scripts/plot_cylinder_verification.py --from-json \\
        --out manuscript/figures/figure2.pdf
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

BLUE, RED = "#1f77b4", "#d62728"


def recovered(run: Path) -> dict:
    """Dimensions and prestretch of the recovered wall, from nodes alone."""
    from l2_convergence import load, measure
    from prestress.mesh import build_cylinder_mesh
    from prestress.params import CylinderGeometry

    d, its = load(run)
    m, g = d["mesh"], d["table1"]["geometry_mm"]
    X = its[max(its)]
    x = build_cylinder_mesh(CylinderGeometry(
        r_inner=g["a_o"], thickness=g["h_o"], length=m["length"],
        n_theta=m["n_theta"], n_r=m["n_r"], n_z=m["n_z"])).nodes
    use = x[:, 2] < 0.25 * m["length"] + 1e-9
    r, R = np.hypot(*x[use, :2].T), np.hypot(*X[use, :2].T)
    layers = np.round(np.unique(np.round(r, 9)), 9)
    Rl = np.array([R[np.abs(r - a) < 1e-8].mean() for a in layers])
    # area mean of r/R over the annulus; R is quadratic enough in r between
    # two nodes for a fine interpolation of R, not of r/R
    q = np.linspace(layers[0], layers[-1], 20001)
    lam = q / np.interp(q, layers, Rl)
    mean = np.trapezoid(lam * q, q) / np.trapezoid(q, q)
    lam_z = 1.0 / np.polyfit(x[use, 2], X[use, 2], 1)[0]
    out = measure(run)
    out.pop("earlier")
    out.update(r=layers.tolist(), lam_t=(layers / Rl).tolist(),
               mean=float(mean), lam_z=float(lam_z), R_in=float(Rl[0]),
               H=float(Rl[-1] - Rl[0]), history=d["aim"]["residual_history"]
               if "residual_history" in d["aim"] else None)
    return out


def history(log: Path) -> list[float]:
    """Residuals from the run's log; ``recover.json`` keeps only the last."""
    return [float(l.split("=")[1].split()[0]) for l in
            log.read_text().splitlines()
            if l.startswith("  AIM ") and "max|U| =" in l and "c =" in l]


def analytic() -> dict:
    from thickwall import CE_EQ11, solve, wall

    w = wall("axial")
    out = dict(r_in=w["r_i"], r_out=w["r_o"], P=w["P"], F=w["F"],
               thin=dict(lam_t=w["G_thin"][0], lam_z=w["G_thin"][1]))
    for key, K in (("incompressible", None), ("penalized", 1000 * CE_EQ11)):
        st = solve(w, K=K)
        r, lam, R = st["r"], st["lam_t"], st["R"]
        s = slice(None, None, 20)
        out[key] = dict(
            r=r[s].tolist(), lam_t_profile=lam[s].tolist(),
            mean=float(np.trapezoid(lam * r, r) / np.trapezoid(r, r)),
            lumen=float(lam[0]), adventitia=float(lam[-1]),
            lam_z=float(st["lam_z"]), R_in=float(R[0]),
            H=float(R[-1] - R[0]))
    return out


def draw(d: dict, out: Path, png: bool, update_panel: bool = True) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    from prestress.plotstyle import save, txt, use

    use()
    update_panel = update_panel and bool(d.get("updates"))
    if update_panel:
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.5, 2.35))
    else:
        # the same panel size as in the three-panel version
        fig, (a, b) = plt.subplots(1, 2, figsize=(6.5 * 2 / 3, 2.35))
        c = None
    kw = dict(fontsize=7, handlelength=1.6, borderpad=0.35,
              labelspacing=0.3, handletextpad=0.5)

    ref = d["analytic"]
    best = [m for m in d["meshes"] if "r" in m][-1]
    h = np.array(ref["penalized"]["r"]) - ref["r_in"]
    a.axhline(ref["thin"]["lam_t"], color=RED, ls="--", lw=1.2,
              label=txt("thin wall"))
    a.plot(1e3 * h, ref["penalized"]["lam_t_profile"], color=BLUE, lw=1.6,
           label=txt("thick wall"))
    a.plot(1e3 * (np.array(best["r"]) - ref["r_in"]), best["lam_t"], "o",
           color="black", ms=3.6, label=txt("AIM"), zorder=4)
    a.set_xlabel(r"$r - r_{\mathrm{in}}$  $[\mathrm{\mu m}]$")
    a.set_ylabel(r"$\lambda_{\theta}^{e}$")
    a.set_xlim(-1.5, 41.5)
    a.legend(loc="upper right", **kw)

    n = np.array([m["n_r"] for m in d["meshes"]], float)
    for key, mk, col, lab, p in (
            ("e_G", "s", "black", r"$\mathcal{E}_{G}$", 1),
            ("e_X", "o", "black", r"$\mathcal{E}_{X}$", 2)):
        e = 100 * np.array([m[key] for m in d["meshes"]])
        b.loglog(n, e, mk + "-", color=col, ms=4,
                 mfc="white" if key == "e_G" else col, lw=1.2, label=lab)
        # the expected slope, shifted down so it does not hide the data
        g = np.array([n[-2], n[-1]])
        y = 0.72 * e[-2] * (g / g[0]) ** -p
        b.loglog(g, y, color=BLUE, lw=1.0)
        # named like the identity of Fig. 3 (plot_convergence._identity):
        # rise:run, upright, in the line's color
        b.annotate(txt(f"{p}:1"), (np.sqrt(g.prod()), np.sqrt(y.prod())),
                   xytext=(-3, -3), textcoords="offset points", ha="right",
                   va="top", fontsize=7, color=BLUE)
    b.set_xlabel(txt("elements through the wall  ") + r"$n_{r}$")
    b.set_ylabel(txt("relative error  ") + r"$[\%]$")
    b.xaxis.set_major_locator(FixedLocator(n))
    b.set_xticklabels([f"{int(v)}" for v in n])
    b.xaxis.set_minor_locator(NullLocator())
    b.set_xlim(n[0] / 1.12, n[-1] * 1.12)
    # room below the finest E_X for its slope line and label
    lo = 100 * min(m["e_X"] for m in d["meshes"])
    b.set_ylim(min(0.05, 0.4 * lo), 12)
    b.legend(loc="lower left", **kw)

    style = {"Aitken": dict(color=RED, ls="--"),
             "Anderson": dict(color=BLUE, ls="-."),
             "IQN-ILS": dict(color="black", ls="-")}
    if c is not None:
        for name, res in d["updates"].items():
            c.semilogy(np.arange(len(res)), res, lw=1.3, label=txt(name),
                       **style[name])
        c.set_xlabel(txt("AIM iteration  ") + r"$k$")
        c.set_ylabel(r"$\Vert\mathbf{U}_{k}\Vert_{\infty}$  $[\mathrm{mm}]$")
        c.yaxis.set_minor_formatter(NullFormatter())
        c.legend(loc="lower left", **kw)

    panels = ((a, "A"), (b, "B")) + (((c, "C"),) if c is not None else ())
    for ax, lab in panels:
        ax.grid(True, alpha=0.25, lw=0.5)
        ax.set_title(rf"\textbf{{{lab}}}" if plt.rcParams["text.usetex"]
                     else lab, loc="left", pad=4, fontsize=10)
        ax.set_box_aspect(1)
    fig.tight_layout(w_pad=0.8)
    save(fig, out, png=png)


def table(d: dict) -> None:
    w, ref = d["analytic"], d["analytic"]
    r_in, h = w["r_in"], w["r_out"] - w["r_in"]
    lt, lz = ref["thin"]["lam_t"], ref["thin"]["lam_z"]
    H = h * lt * lz
    print(f"{'':16s} {'mean':>8} {'lumen':>7} {'advent.':>7} {'lam_z':>8} "
          f"{'R_in':>8} {'H':>8} {'L/l':>7}")
    print(f"{'thin':16s} {lt:8.4f} {'':7} {'':7} {lz:8.4f} "
          f"{(r_in + h / 2) / lt - H / 2:8.5f} {H:8.5f} {1 / lz:7.4f}")
    rows = [(k, ref[k]) for k in ("incompressible", "penalized")]
    rows += [(f"AIM n_r={m['n_r']}", dict(m, lumen=m["lam_t"][0],
                                          adventitia=m["lam_t"][-1]))
             for m in d["meshes"] if "r" in m]
    for name, s in rows:
        print(f"{name:16s} {s['mean']:8.4f} {s['lumen']:7.4f} "
              f"{s['adventitia']:7.4f} {s['lam_z']:8.4f} {s['R_in']:8.5f} "
              f"{s['H']:8.5f} {1 / s['lam_z']:7.4f}")
    m = [m for m in d["meshes"] if "r" in m][-1]
    print(f"  Table 2, n_r = {m['n_r']}: ${m['mean']:.3f}$ & ${m['lam_t'][0]:.3f}$ "
          f"& ${m['lam_t'][-1]:.3f}$ & ${m['lam_z']:.3f}$ & ${m['R_in']:.4f}$ "
          f"& ${m['H']:.4f}$ & ${1 / m['lam_z']:.3f}$")
    print(f"\n{'n_r':>4} {'residual':>9} {'E_X %':>8} {'order':>6} "
          f"{'E_G %':>8} {'order':>6}  interpolant X, G %")
    for i, m in enumerate(d["meshes"]):
        o = ["", ""]
        if i:
            p = d["meshes"][i - 1]
            o = [f"{np.log(p[k] / m[k]) / np.log(m['n_r'] / p['n_r']):.2f}"
                 for k in ("e_X", "e_G")]
        res = f"{m['residual']:.1e}" if "r" in m else "reported"
        print(f"{m['n_r']:4d} {res:>9} {100 * m['e_X']:8.4f} "
              f"{o[0]:>6} {100 * m['e_G']:8.4f} {o[1]:>6}  "
              f"{100 * m['best_X']:.4f}, {100 * m['best_G']:.4f}")
    for name, res in d["updates"].items():
        hit = {t: next((i for i, v in enumerate(res) if v < t), None)
               for t in (1e-5, 1e-6, 1e-8)}
        print(f"  {name:9s} first k below 1e-5, 1e-6, 1e-8 mm: "
              f"{list(hit.values())}, best {min(res):.1e}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", nargs="+", type=Path, default=[])
    ap.add_argument("--update", nargs="+", default=[], metavar="NAME=LOG")
    ap.add_argument("--reported", nargs="+", default=[],
                    metavar="N_R=E_X,E_G,BEST_X,BEST_G")
    ap.add_argument("--reported-from", default="")
    ap.add_argument("--from-json", action="store_true")
    ap.add_argument("--out", type=Path,
                    default=Path("manuscript/figures/figure2.pdf"))
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--no-update-panel", action="store_true",
                    help="draw A and B only; the updates stay in the JSON")
    args = ap.parse_args()

    store = args.out.with_suffix(".json")
    if args.from_json:
        d = json.loads(store.read_text())
    else:
        if args.reported and not args.reported_from:
            ap.error("--reported needs --reported-from")
        by_n = {}
        for item in args.reported:
            n, v = item.split("=")
            e = [float(q) / 100 for q in v.split(",")]
            by_n[int(n)] = dict(n_r=int(n), e_X=e[0], e_G=e[1], best_X=e[2],
                                best_G=e[3], source=args.reported_from)
        for p in args.mesh:
            m = recovered(p)
            m.pop("history", None)
            by_n[m["n_r"]] = m
        meshes = [by_n[n] for n in sorted(by_n)]
        d = dict(analytic=analytic(), meshes=meshes,
                 updates={n: history(Path(p)) for n, p in
                          (u.split("=", 1) for u in args.update)})
        store.write_text(json.dumps(d, indent=1))
    draw(d, args.out, args.png, update_panel=not args.no_update_panel)
    table(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
