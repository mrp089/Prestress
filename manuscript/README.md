# Manuscript

LaTeX source of

> S. Parikh, M. R. Pfaller, S. Loerakker,
> *An augmented iterative method for establishing a homeostatic prestressed
> reference configuration for constrained mixture modeling.*

translated from `Prestress_20261112_MRP.docx` (revision 757, last modified
2026-11-09) and set in the Springer Nature journal style that *Biomechanics and
Modeling in Mechanobiology* (BMMB) uses.

```bash
make
```

builds `manuscript.pdf` (16 pages). `make help` lists the other targets.

---

## What is here

| | |
|---|---|
| `manuscript.tex` | the whole article, one file, as Springer requires |
| `references.bib` | the 29 references, keys `ref01` … `ref29` = numbers [1] … [29] |
| `figures/figure1-5.png` | the five figures, extracted from the .docx unchanged |
| `style/sn-jnl.cls` | Springer Nature class, December 2024 version |
| `style/bst/*.bst` | `sn-vancouver-num` (used), `sn-basic`, `sn-mathphys-num` |
| `Makefile` | build, watch, latexdiff, re-fetch the class |

Nothing has to be installed system-wide: the Makefile puts `style/` on
`TEXINPUTS` and `style/bst/` on `BSTINPUTS`. `make fetch-class` re-downloads the
class and the `.bst` files from
[Springer Nature's LaTeX author support page](https://www.springernature.com/gp/authors/campaigns/latex-author-support)
if you want a newer template.

## Reference style

The Word manuscript cites numerically and formats its reference list in
Vancouver style, so the class is loaded with `sn-vancouver-num`. BMMB itself
publishes author–year; to switch, change the `\documentclass` option to
`sn-basic` (that `.bst` is vendored too) and drop the `\nocite` block described
below.

`sn-vancouver-num.bst` numbers in **citation order**. The Word reference list is
*not* in citation order — reference [5], for instance, first appears in the
second paragraph of the Introduction, after [10]. To keep the published
numbering, `manuscript.tex` opens with a `\nocite{ref01,…,ref29}` that pins the
order. It has to stay the first citation-producing command in the file.

## How faithful the translation is

The body text is verbatim: every character of the Word document's running text
was diffed against the LaTeX source, and nothing was added, dropped or reworded
— typos and all (e.g. "we generalize our tissue's hyperelastic material
behavior as comprising", "This goes on to show that the method is not restricted
to tissue compositions"). All 14 numbered equations, both tables, all 5 figures
and all 61 citations carry over, with the same numbers.

What the journal format necessarily changed:

- **Cross-references.** Word spelled out "Eq. 1", "Fig. 3A", "the Table". These
  are now `\ref`s, so they renumber themselves. One wording change followed:
  "mentioned in the Table" became "mentioned in Table 1", because the table is
  now numbered.
- **The algorithm.** The Word pseudo-code was a one-column table with hand-typed
  line numbers 1–18. It is now an `algorithm` float with `algpseudocode`, which
  reproduces the same 18 numbered lines and adds the float number
  ("Algorithm 1"; Word just said "Algorithm:").
- **Headings.** The italic run-in headings (*Mouse aorta*, *Convergence and
  residuals*, …) are `\bmhead`, the class's own fourth-level heading, so they
  render bold, run into the paragraph, and pick up a trailing period. The
  "REFERENCES" heading is likewise replaced by the class's own "References".
- **Units.** `0.33 mm` was italic math in Word; it is now `0.33\,\mathrm{mm}`
  via the `\unit` macro defined in the preamble.
- **Bibliography.** Entries were recovered from the EndNote records embedded in
  the .docx, so author lists and initials are rendered by the `.bst` rather than
  copied from Word's output. A few initials therefore differ in length
  (Word: "Ramaekers MJFG", here: "Ramaekers MJ"). Five entries had no embedded
  record (`ref11`, `ref12`, `ref14`, `ref27`, `ref28`) and were reconstructed
  from the formatted list, where EndNote had already truncated two of the author
  lists with "et al."; those are marked in `references.bib`.

What the source document does not have, and neither does this: an abstract,
keywords, author e-mail addresses, and the declarations (funding, competing
interests, data availability) that BMMB requires at submission.

## Figures

`figures/figure1-5.png` are the bitmaps embedded in the .docx, at their original
resolution, unmodified.

**They cannot be regenerated from this repository.** The code here is a
*re-implementation* of the method (see the root `README.md`), and it does not
reproduce the manuscript's numbers: the manuscript reports the cylinder
converging to 3.7 × 10⁻⁹ mm after 26 iterations and the aorta to
4.2 × 10⁻⁶ mm after 67, where this repository's cylinder reaches
8.57 × 10⁻¹² mm in 11 iterations (18 on the current mesh) and its aorta in 19.
The panels `scripts/plot_convergence.py` and `scripts/visualize_prestress.py`
draw are the analogous figures for a different computation, not these.
Vector originals have to come from the authors.

At `width=\textwidth` (372 pt = 5.15 in) the embedded bitmaps land at:

| | pixels | effective |
|---|---|---|
| figure 1 (schematic) | 1604 × 944 | 312 dpi |
| figure 2 (convergence) | 2000 × 1086 | 389 dpi |
| figure 3 (residuals, 3D) | 1441 × 631 | **280 dpi** |
| figure 4 (prestretch glyphs, 3D) | 1499 × 1107 | **291 dpi** |
| figure 5 (histograms) | 11411 × 6471 | 2217 dpi |

Figures 3 and 4 fall just under Springer's 300 dpi floor for halftone and
combination art. Figures 1, 2 and 5 are line art that would be better as
vector PDF; figures 3 and 4 are volume renderings and will stay raster, so
those two want a re-render rather than a format change.
