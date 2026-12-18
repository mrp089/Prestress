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
| `figure2.pdf`, Table 2 | `scripts/plot_cylinder_verification.py --from-json`, which reads `figure2.json` |
| `figure3.pdf` | `scripts/plot_convergence.py`, in full below |
| `figure4{a,b,c}.pdf`, `figure5{a,b,c}{1,2,3}.png` | `scripts/visualize_prestress.py --from-vtu data/vtu/{cylinder,aorta,heart}.vtu` |
| `figure6.pdf` | `scripts/prestretch_hist.py --root data --cases cylinder aorta heart --no-suptitle --font-scale 2.6 --title cylinder=Cylinder aorta=Aorta heart=Heart` |

```bash
python scripts/plot_convergence.py --root data --no-suptitle --font-scale 1.6 \
    --cases cylinder aorta heart \
    --ladder cylinder=ladders/cylinder_aim_e.json \
             aorta=ladders/aorta_p130_aim_e.json heart=ladders/heart_aim_e.json \
    --max-iteration cylinder=15 aorta=40 heart=20 \
    --title cylinder=Cylinder aorta=Aorta heart=Heart \
    --subtitle "cylinder=120 mmHg, one circumferential family" \
               "aorta=130 mmHg, two diagonal families" \
               "heart=8/6 mmHg, myocyte and four collagen families" \
    --labels AIM AIM-E --out manuscript/figures/figure3.pdf
```

Figures 1, 2, 3, 4 and 6 are vector; figures 4 and 5 carry a volume rendering
inside them, which stays raster. The `figure5*` panels carry no text at all and are
labelled by the LaTeX tabular that lays them out.

`figure4{a,b,c}` are composed, not screenshotted: `--bar-below` (the default)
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
