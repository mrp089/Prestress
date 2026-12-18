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
| `references.bib` | the references, keys `ref01` … `ref33` = numbers [1] … [33] |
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

## Figures

`figure1.tex` is a TikZ drawing, `\input` straight into the float, so it sets
in the document's own fonts and needs no build step. It replaces the `.docx`
bitmap, which drew the formulation the paper no longer uses -- `F_in vivo`,
`F_ef`, `F_effective` and the fiber traction `t^ef`, none of which appear in
the text. The bitmap is kept in `figures/original/`.

The rest are built from the archived results in the repository root's `data/`,
by the scripts the root `Makefile` drives:

| file | command |
|---|---|
| `figure2.pdf` | `scripts/plot_convergence.py`, in full below |
| `figure3{a,b,c}.pdf`, `figure4{a,b,c}{1,2,3}.png` | `scripts/visualize_prestress.py --from-vtu data/vtu/{cylinder,aorta,heart}.vtu` |
| `figure5.pdf` | `scripts/prestretch_hist.py --root data --cases cylinder aorta heart --no-suptitle --font-scale 2.6 --title cylinder=Cylinder aorta=Aorta heart=Heart` |

```bash
python scripts/plot_convergence.py --root data --no-suptitle --font-scale 1.6 \
    --cases cylinder aorta heart \
    --ladder cylinder=ladders/cylinder_fig2_ft.json \
             aorta=ladders/aorta_stiff_aim_e.json heart=ladders/heart_stiff_aim_e.json \
    --max-iteration cylinder=44 aorta=39 heart=14 \
    --title cylinder=Cylinder aorta=Aorta heart=Heart \
    --subtitle "cylinder=104 mmHg, smooth muscle and four collagen families" \
               "aorta=130 mmHg, two diagonal families" \
               "heart=8/6 mmHg, myocyte and four collagen families" \
    --xlabel "cylinder=AIM iteration   (0 = thin-wall estimate)" \
    --labels AIM AIM-E --out manuscript/figures/figure2.pdf
```

Figures 1, 2, 3 and 5 are vector; figures 3 and 4 carry a volume rendering
inside them, which stays raster. The `figure4*` panels carry no text at all and are
labelled by the LaTeX tabular that lays them out.

`figure3{a,b,c}` are composed, not screenshotted: `--bar-below` (the default)
renders the model with no colour bar, crops it to the ink, and places it in
matplotlib over a horizontal bar typeset with the manuscript's own preamble, so
the bar's numerals match the caption's. The panel is written at exactly
`--panel-height` inches, which has to equal the height the `\includegraphics`
asks for (2.5 in), or the type is scaled off its 9 pt on the page.

All panels of one geometry come from one run: the cylinder from
`output/cyl_v3_aim_e` (120 mmHg, `c_e = 260` kPa, see `docs/corrections.md`
Sec. 1), the aorta from `output/aorta_k1_p130_tight` (130 mmHg, `k = 1`
kPa/mm, uniform 1.4 mm surface mesh), the heart from `output/heart_tight` (diastatic pressures, `k = 2`
kPa/mm). `docs/data_release.md` lists what `data/` is unpacked from.

Fig. 2 has moved ahead of that. Its aorta and heart columns come from the runs
with stiffening fibers, `output/aorta_stiff_aim` and `output/heart_stiff_aim`
(the same geometries and loads; the stress-free configurations agree with the
runs above to within 3e-9 and 2e-10 mm). Its cylinder column is Latorre's
vessel on the 96x6x16 mesh: the AIM is `output/cyl_fig2_r06`
(`scripts/launch_cylinder.sh fig2`, every iterate stored), and
`cylinder_fig2_ft.json` is `output/cyl_fig2_ft/summary.json`, each iterate
held at its forward solution and released with the plugin's full tangent
(`O=output/cyl_fig2_ft EQX="--full-tangent --release-rtol 1e-15"
scripts/launch_cylinder.sh fig2equil`). A load ramp collapses this cylinder
at sigma_h, so its column cannot be made the aorta's and heart's way.
