# Manuscript

LaTeX source of

> S. Parikh, S. Chen, S. Loerakker, M. R. Pfaller,
> *An augmented iterative method for establishing a homeostatic prestressed
> reference configuration for constrained mixture modeling.*

```bash
make              # manuscript.pdf
make submission   # the same with line numbers, as manuscript-lineno.pdf
make help         # watch, latexdiff, re-fetch the .bst, clean
```

Both PDFs come from the same `manuscript.tex`; `submission` just defines
`\submission`, which switches `lineno` on. Everything is stock TeX Live except
`style/bst/sn-vancouver-num.bst`, which the Makefile reaches through
`BSTINPUTS`; `make fetch-bst` re-downloads it.

## What is here

| | |
|---|---|
| `manuscript.tex` | the whole article, one file |
| `references.bib` | the references, keys `ref01` … `ref41` = numbers [1] … [41] |
| `figures/` | the figures the build uses |
| `figures/original/` | the figures as extracted from the original `.docx` |
| `style/bst/` | Springer's Vancouver numbered style |

## Two things the build depends on

**The `\nocite` at the top of `manuscript.tex` has to stay the first
citation-producing command.** `sn-vancouver-num.bst` numbers in citation order,
and the published reference list is not in citation order, so that line is what
pins the numbering.

**Tensors are bold upright**, through `\tens`, `\tsigma` and `\tvarepsilon`;
`\dd` is the differential of an integral. Use the macros rather than `\mathbf`,
so a change of convention is one line. The `d` in `d = \theta`,
`\lambda_d^\alpha` and `\sigma_{dd}` is an index and stays italic.

## Notation

One position for each kind of label, in the text, the captions and the figures:

| position | meaning | examples |
|---|---|---|
| superscript | constituent: `e` elastin, `f` fiber family, `\alpha` any | `\tens{X}^{e}`, `\varphi^{f}`, `c_{1}^{f}`, `\lambda_{1}^{e}` |
| subscript `k` | iteration, counted from 0 | `\tens{X}_{k}`, `\tens{U}_{k}`, `\beta_{k}` |
| subscript `o` | in vivo state | `\kappa_{o}`, `\tens{G}_{o}`, `J_{o}` |
| subscript `h` | homeostatic | `\lambda_{h}^{f}`, `\sigma_{h}^{f}` |
| subscript `\mathrm{t}` | tissue level, weighted by the mass fraction | `\tsigma_{\mathrm{t}}^{f}` |

Cylinder dimensions are lowercase in vivo (`r_{\mathrm{in}}`, `h`, `l`) and
uppercase when elastin is free of stress (`R_{\mathrm{in}}`, `H`, `L`).
`\|.\|` is the Euclidean norm of a vector, `\|.\|_{\infty}` the largest
component of a nodal field, which is what `run_aim` reports as `max|U|`.

Passages that still rest on superseded runs are marked `%% PENDING` in
`manuscript.tex`.

## Figures

`figure1.tex` is a TikZ drawing, `\input` straight into the float, so it sets
in the document's own fonts and needs no build step. Its three panels are the
configurations of the mixture, the nodal force balance, and what the AIM and the
G&R code exchange in one iteration. The bitmap it replaced, which drew a
formulation the paper no longer uses, is kept in `figures/original/`.

The rest are built from the archived results in the repository root's `data/`,
by the scripts the root `Makefile` drives:

| file | command |
|---|---|
| `figure2.pdf`, Table 2 | `scripts/plot_cylinder_verification.py --from-json --no-update-panel`, which reads `figure2.json` |
| `figure3.pdf` | `scripts/plot_convergence.py`, in full below |
| `figure4{a,b,c}.pdf`, `figure5{a,b,c}{1,2,3}.png` | `scripts/visualize_prestress.py --from-vtu data/vtu/{cylinder,aorta,heart}.vtu` |
| `figure6.pdf` | `scripts/prestretch_hist.py --root data --cases cylinder aorta heart --own-axes cylinder --no-suptitle --font-scale 2.6 --title cylinder=Cylinder aorta=Aorta heart=Heart` |

```bash
python scripts/plot_convergence.py --root data --no-suptitle --font-scale 1.6 \
    --cases cylinder aorta heart \
    --ladder cylinder=ladders/cylinder_planar.json \
             aorta=ladders/aorta_common.json heart=ladders/heart_common.json \
    --max-iteration cylinder=29 aorta=39 heart=14 \
    --title cylinder=Cylinder aorta=Aorta heart=Heart \
    --subtitle "cylinder=104 mmHg, smooth muscle and four collagen families" \
               "aorta=130 mmHg, two diagonal families" \
               "heart=8/6 mmHg, myocyte and four collagen families" \
    --xlabel "cylinder=AIM iteration   (0 = thin-wall estimate)" \
    --labels AIM AIM-E --out manuscript/figures/figure3.pdf
```

`figure2.json` holds the mesh study of the cylinder with the planar loaded
end, `cyl_l2p_r03` to `cyl_l2p_r12` (n_r = 3, 4, 6, 8, 12; run on bouchet from
`~/repos/Prestress-l2`). Only each run's `X_e.npz` is read; with those copied
to `output/cyl_l2p_rNN/`, `plot_cylinder_verification.py --mesh
output/cyl_l2p_r{03,04,06,08,12} --no-update-panel` rebuilds the meshes and
the analytical part. Panel A and Table 2 take the finest mesh. The file's
`updates` (panel C, not in the paper) were carried over from the earlier
version of the file.

Figures 1, 2, 3, 4 and 6 are vector; figures 4 and 5 carry a volume rendering
inside them, which stays raster. The `figure5*` panels carry no text at all and are
labelled by the LaTeX tabular that lays them out.

`figure4{a,b,c}` are the `_invariant.pdf` panels: the elastin invariant
`Ibar_1^e - 3`, computed at the integration points from the archived mesh and
displacement and averaged per element. Each case has its own view
(`INVARIANT_VIEW` in the script): the cylinder uncut, seen from 30 degrees
above and drawn at 0.55 of the panel's model height, since it is a 1 mm
segment beside a whole aorta and heart; the aorta whole; the heart cut on the
four-chamber plane. Elements whose stretch is imposed are grey: the clamped
boundaries, and the heart's great vessels, which `vtu/heart.vtu` marks in its
`support` array (materials 3 and 4; see `HeartMesh.GREAT_VESSELS`). The
`_displacement.pdf` panels, `||u||`, are still written but no longer in the
paper.

The panels are composed, not screenshotted: `--bar-below` (the default)
renders the model with no colour bar, crops it to the ink, and places it in
matplotlib over a horizontal bar typeset with the manuscript's own preamble, so
the bar's numerals match the caption's. The panel is written at exactly
`--panel-height` inches, which has to equal the height the `\includegraphics`
asks for (2.5 in), or the type is scaled off its 9 pt on the page. (Until
December 2026 plotstyle's `savefig.bbox = "tight"` overrode this and cropped
the panels to 2.41 in.)

The cylinder is Latorre's vessel on the 96x6x16 mesh with the planar loaded
end, one run for all its panels: `output/cyl_planar_deep`, archived as
`data/aim/cylinder_planar/` (every AIM iterate and the run's `recover.json`).
Fig. 3 equilibrates each iterate (`ladders/cylinder_planar.json`); Figs. 4A,
5 (top) and 6 (top) show iterate 23, where the floor criterion stops.
`vtu/cylinder.vtu` is written by `scripts/visualize_prestress.py --case
cylinder --npz data/aim/cylinder_planar`, and `prestretch_cylinder.npz` by
`scripts/prestretch_hist.py --extract cylinder --ladder
data/aim/cylinder_planar`. `scripts/launch_cylinder.sh fig2` reruns the whole
column with the code's planar end. `cyl_planar_deep` ran the same settings
through a wrapper that tied the end, so its `recover.json` says `end_load:
nodal`; the in-code planar end reproduces it (`docs/cylinder_vs_heart.md`,
section 5). The older cylinder (`output/cyl_v3_aim_e`, 120 mmHg, `c_e = 260`
kPa, see `docs/corrections.md` Sec. 1) is archived as
`vtu/cylinder_ce260.vtu` and `prestretch_cylinder_ce260.npz`.

The aorta panels of Figs. 4-6 come from `output/aorta_k1_p130_tight` (130
mmHg, `k = 1` kPa/mm, uniform 1.4 mm surface mesh), the heart's from
`output/heart_tight` (diastatic pressures, `k = 2` kPa/mm). Fig. 3's aorta and
heart columns (`ladders/aorta_common.json`, `ladders/heart_common.json`) come
from `aorta_a15b2` and `heart_a15b2`: the runs with stiffening fibers
(`aorta_stiff_aim`, `heart_stiff_aim`, whose stress-free configurations agree
with the runs above to within 3e-9 and 2e-10 mm), repeated with the common AIM
settings. `docs/data_release.md` lists what `data/` is unpacked from.
