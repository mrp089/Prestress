#!/usr/bin/env python3
"""Build the figure archive that a reader downloads to regenerate the plots.

What goes in is the smallest set that reproduces every figure *without* the
source geometry and without FEBio:

  * one self-contained ``.vtu`` per geometry -- mesh, displacement, the three
    principal stretches and their directions, and the exclusion mask;
  * the convergence and equilibration ladders as JSON;
  * the AIM results as ``.npz`` (reference configuration and residual
    history), for anyone who wants to recompute rather than replay.

What stays out is the input geometry.  The VMR model (337 MB) and the
Pfaller19 heart mesh (35 MB) belong to their originators and are fetched from
their own records instead; see ``docs/data_release.md``.

    python scripts/package_results.py --out dist/prestress-figures.tar.gz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

# published path -> source, relative to the repository root
CONTENTS = {
    # Latorre's vessel with the planar end, iterate 23 of cyl_planar_deep:
    # the run behind Fig. 3's cylinder column, its prestretch histogram and
    # Figs. 4A and 5A since 18 December 2026.  aim/cylinder_planar/ holds
    # every iterate and the run's recover.json, from which
    # visualize_prestress.py --case cylinder --npz rebuilds the field.
    "vtu/cylinder.vtu": "output/cyl_planar_deep/fig_prestress_cylinder.vtu",
    "aim/cylinder_planar/iterates.npz": "output/cyl_planar_deep/iterates.npz",
    "aim/cylinder_planar/recover.json": "output/cyl_planar_deep/recover.json",
    "prestretch_cylinder.npz": "output/prestretch_cylinder_planar.npz",
    "ladders/cylinder_planar.json": "output/cyl_planar_deep/summary.json",
    "ladders/aorta_common.json": "output/aorta_a15b2/summary.json",
    "ladders/heart_common.json": "output/heart_a15b2/summary.json",
    # The cylinder at c_e = 260 kPa, which the figures showed before, and
    # the c_e = 1000 kPa field published before that: Table 1 quoted
    # 1000 kPa, and the two answer different questions
    # (docs/corrections.md Sec. 1).
    "vtu/cylinder_ce260.vtu": "output/cyl_v3_aim_e/fig_prestress_cylinder.vtu",
    "vtu/cylinder_ce1000.vtu": "output/cylinder/fig_prestress_cylinder.vtu",
    # The aorta is published from the 130 mmHg AIM-E run, the same one the
    # ladder below and Figs. 4B, 5 (middle) and 6 (middle) come from.  The
    # 97 mmHg elastin-load field that used to sit here is kept beside it:
    # it is what the figures showed before December 2026, and nothing else
    # in the archive would let a reader tell the two apart.
    "vtu/aorta.vtu": "output/aorta_k1_p130_tight/fig_prestress_aorta.vtu",
    "vtu/aorta_p97_aim.vtu": "output/aorta/fig_prestress_aorta.vtu",
    # Same story as the aorta: the heart is published from heart_tight, the
    # AIM-E run behind its ladder and its prestretch histogram.  The earlier
    # field under output/heart/ is kept beside it.
    "vtu/heart.vtu": "output/heart_tight/fig_prestress_heart.vtu",
    "vtu/heart_earlier_aim.vtu": "output/heart/fig_prestress_heart.vtu",
    # The ladders behind today's figures: each geometry solved twice, once
    # with the AIM iterating on elastin alone (the manuscript's black box)
    # and once on the mixture itself.  The aorta is published at 130 mmHg
    # alone: that is the pressure PRESETS['aorta'] carries and the one the
    # manuscript states.  The 97 mmHg runs stay in output/, unpublished.
    # plot_convergence takes these by --ladder/--ladder2, relative to the
    # archive root.
    # All three now come from the run_*_equilibrated.py family, which share
    # prestress.ladder, the same run_aim arguments (tol, beta_max 8,
    # anderson 5) and the same row schema.  The cylinder used to come from
    # run_thresholds.py, whose own AIM call let Algorithm 1's eps_c stop the
    # run at 16 iterates; see scripts/run_cylinder_equilibrated.py.
    "ladders/cylinder_aim.json": "output/cyl_v3_aim/summary.json",
    "ladders/aorta_p130_aim.json": "output/aorta_k1_p130_mbe/summary.json",
    "ladders/heart_aim.json": "output/heart_deep/summary.json",
    # The AIM-E ladders run with the solver tolerance matched throughout
    # (etol = rtol = min_residual = 1e-16, full Newton), which is what the
    # mass-balance curve needs: it is the law a G&R simulation run after the
    # prestressing obeys, and at the production tolerance it floors on the
    # solver rather than on the AIM.  See scripts/launch_tight.sh.
    "ladders/cylinder_aim_e.json": "output/cyl_v3_aim_e/summary.json",
    "ladders/aorta_p130_aim_e.json": "output/aorta_k1_p130_tight/summary.json",
    "ladders/heart_aim_e.json": "output/heart_tight/summary.json",
    # the same four at the production tolerance, superseded but kept: they
    # are what the solver-floor discussion in docs/heart.md measures
    "ladders/loose/cylinder_aim_e.json": "output/cyl_v2_penalty/summary.json",
    "ladders/loose/aorta_p130_aim_e.json": "output/aorta_k1_p130_v2long/summary.json",
    "ladders/loose/heart_aim_e.json": "output/heart_v2/summary.json",
    # the principal stretches of G_e at every integration point, which is
    # what prestretch_hist.py replays; it looks for them under the root
    "prestretch_cylinder_ce260.npz": "output/prestretch_cylinder.npz",
    "prestretch_aorta.npz": "output/prestretch_aorta.npz",
    "prestretch_heart.npz": "output/prestretch_heart.npz",
    # the earlier ladders the figures no longer use, kept because
    # plot_convergence still names them as fallback candidates
    "ladders/cylinder_thresholds.json": "output/thresholds/summary.json",
    "ladders/aorta_equilibrated.json": "output/aorta_equil/summary.json",
    "ladders/heart_summary.json": "output/heart/summary_heart.json",
    "ladders/heart_equilibrated.json": "output/heart_equil/summary.json",
    "aim/cylinder_aim_e.npz": "output/cyl_v3_aim_e/aim_e_final.npz",
    "aim/cylinder_aim.npz": "output/cylinder/aim_paper.npz",
    "aim/aorta_aim_e.npz": "output/aorta_k1_p130_tight/aim_e_final.npz",
    # the surface that run's wall is built from; the runs from before the
    # uniform remeshing have none and are listed as missing here
    "aim/lumen_surface.npz": "output/aorta_k1_p130_tight/lumen_surface.npz",
    "aim/heart_aim_e.npz": "output/heart_tight/aim_e_final.npz",
    "aim/heart_aim.npz": "output/heart/aim_heart.npz",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path,
                    default=Path("dist/prestress-figures.tar.gz"))
    args = ap.parse_args()

    present, missing = {}, []
    for name, src in CONTENTS.items():
        path = args.root / src
        if path.is_file():
            present[name] = path
        else:
            missing.append((name, src))
    if missing:
        print("missing, will be left out:")
        for name, src in missing:
            print(f"  {name:38s} <- {src}")

    manifest = {
        "description": "Figure data for the augmented iterative method paper",
        "regenerate": "python scripts/visualize_prestress.py "
                      "--from-vtu vtu/<case>.vtu   and   "
                      "python scripts/plot_convergence.py --root .",
        "files": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with tarfile.open(args.out, "w:gz") as tar:
        for name, p in present.items():
            tar.add(p, arcname=name)
            size = p.stat().st_size
            total += size
            manifest["files"][name] = {"bytes": size, "sha256": sha256(p)}
            print(f"  + {name:38s} {size / 1e6:8.2f} MB")
        mf = args.out.parent / "MANIFEST.json"
        mf.write_text(json.dumps(manifest, indent=2))
        tar.add(mf, arcname="MANIFEST.json")

    print(f"\nwrote {args.out}  "
          f"({args.out.stat().st_size / 1e6:.1f} MB packed, "
          f"{total / 1e6:.1f} MB raw)")
    print(f"      {mf}")


if __name__ == "__main__":
    main()
