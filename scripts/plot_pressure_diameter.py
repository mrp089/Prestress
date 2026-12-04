"""The wall's pressure-diameter response, against what a scan measures.

Left: circumferential stretch against pressure, referred to the imaged
geometry, so the curve passes through 1 at the imaging pressure by
construction.  Right: the one number that can be held against a
measurement -- circumferential strain across the pulse pressure, 80 to 120
mmHg -- for each elastin stiffness, beside the MRI range.

Our data is black throughout; the measured band is the only colour, as in
the convergence figures.

    python scripts/plot_pressure_diameter.py --out output/fig_pd.pdf --png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

# Wakeham et al. 2026, descending aorta, cine MRI, circumferential strain
# across the cardiac cycle (pulse pressure, about 40 mmHg).
MRI = {"young": (11.4, 2.2), "older": (4.8, 1.3)}
PULSE = (80.0, 120.0)


def load(path: Path) -> dict:
    j = json.loads(Path(path).with_suffix(".json").read_text())
    rows = [r for r in j["rows"] if not r.get("failed")]
    j["p"] = np.array([r["mmhg"] for r in rows])
    j["circ"] = np.array([r["circumferential"] for r in rows])
    j["axial"] = np.array([r["axial"] for r in rows])
    j["radial"] = np.array([r["radial"] for r in rows])
    return j


def pulse_strain(j: dict) -> float | None:
    """Circumferential strain from 80 to 120 mmHg, in percent."""
    p, c = j["p"], j["circ"]
    if p.min() > PULSE[0] or p.max() < PULSE[1]:
        return None
    lo, hi = np.interp(PULSE, p, c)
    return 100.0 * (hi / lo - 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+",
                    default=["output/pd_aorta_ce1000.npz=1000",
                             "output/pd_aorta_ce270.npz=270"],
                    help="PATH=LABEL pairs, label being the elastin stiffness")
    ap.add_argument("--out", default="output/fig_pd.pdf")
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--font-scale", type=float, default=1.4)
    ap.add_argument("--no-mri", action="store_true",
                    help="drop the MRI comparison.  The idealised cylinder "
                         "is a MOUSE descending thoracic aorta (params.py), "
                         "so human cine-MRI strain is not its measurement.")
    ap.add_argument("--title", default="Pressure-diameter response of the "
                                       "prestressed aorta")
    args = ap.parse_args()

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

    runs = []
    for spec in args.runs:
        path, _, label = spec.partition("=")
        p = Path(path)
        if not p.with_suffix(".json").is_file():
            print(f"  skipped, no {p.with_suffix('.json')}")
            continue
        runs.append((label or p.stem, load(p)))
    if not runs:
        raise SystemExit("none of the runs exist yet")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.0, 5.0),
                                 gridspec_kw=dict(width_ratios=(1.6, 1.0)))

    styles = ["-", "--", ":", "-."]
    for (label, j), ls in zip(runs, styles):
        ax.plot(j["p"], j["circ"], ls, color="black", lw=1.6 * fs,
                marker="o", ms=3.5 * fs,
                label=r"$c_e = " + label + r"$" + txt(" kPa"))
        img = j["image_mmhg"]
        ax.axvline(img, color="black", lw=0.8 * fs, alpha=0.25)

    # the pulse-pressure window the measurement is taken over
    ax.axvspan(*PULSE, color="tab:blue", alpha=0.12, lw=0,
               label=txt("pulse pressure, 80-120 mmHg"))
    ax.set_xlabel(txt("luminal pressure  ") + r"$[\mathrm{mmHg}]$")
    ax.set_ylabel(txt("circumferential stretch, vs. imaged  ") + r"$[-]$")
    ax.axhline(1.0, color="black", lw=0.8 * fs, alpha=0.25)
    ax.legend(frameon=False, loc="best")

    # ---- the comparable number
    names, vals = [], []
    for label, j in runs:
        s = pulse_strain(j)
        if s is None:
            continue
        names.append(txt("model\n") + rf"$c_e = {label}$")
        vals.append(s)
    n_model = len(names)          # names grows below; this must not
    pos = np.arange(n_model + (0 if args.no_mri else len(MRI)))
    bx.bar(pos[:n_model], vals, color="black", width=0.55)
    for x, v in zip(pos[:n_model], vals):
        bx.annotate(txt(f"{v:.1f} %"), xy=(x, v), xytext=(0, 4),
                    textcoords="offset points", ha="center",
                    fontsize=9 * fs)
    for k, (who, (m, sd)) in enumerate(() if args.no_mri else MRI.items()):
        x = pos[n_model + k]
        bx.bar(x, m, yerr=sd, color="tab:blue", width=0.55,
               error_kw=dict(ecolor="tab:blue", capsize=4 * fs,
                             lw=1.2 * fs))
        names.append(txt(f"MRI\n{who}"))
        bx.annotate(txt(f"{m:.1f} %"), xy=(x, m + sd), xytext=(0, 4),
                    textcoords="offset points", ha="center",
                    fontsize=9 * fs, color="tab:blue")
    bx.set_xlim(-0.75, len(pos) - 0.25)
    bx.set_xticks(pos)
    bx.set_xticklabels(names)
    bx.set_ylabel(txt("circumferential strain, 80-120 mmHg  ")
                  + r"$[\%]$")

    fig.suptitle(txt(args.title))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = Path(args.out)
    save(fig, out, png=args.png)
    print(f"wrote {out}" + ("  (+ .png)" if args.png else ""))
    for label, j in runs:
        s = pulse_strain(j)
        print(f"  c_e {label:>6s} kPa: pulse strain "
              + ("n/a" if s is None else f"{s:6.2f} %"))


if __name__ == "__main__":
    main()
