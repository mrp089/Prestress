# Manuscript

LaTeX source of

> S. Parikh, M. R. Pfaller, S. Loerakker,
> *An augmented iterative method for establishing a homeostatic prestressed
> reference configuration for constrained mixture modeling.*

translated from `Prestress_20261112_MRP.docx` (revision 757, last modified
2026-11-09).

```bash
make
```

builds `manuscript.pdf`: letter paper, 1 in margins, 11 pt, page number centred
in the footer, 14 pages.

```bash
make submission
```

builds the same thing with line numbers in the margin, as
`manuscript-lineno.pdf`. It is the same source — the target defines
`\submission`, and the preamble turns `lineno` on when that is set — so the two
PDFs never drift apart. `make help` lists the rest.

---

## What is here

| | |
|---|---|
| `manuscript.tex` | the whole article, one file |
| `references.bib` | the 29 references, keys `ref01` … `ref29` = numbers [1] … [29] |
| `figures/figure1-5.png` | the five figures, extracted from the .docx unchanged |
| `style/bst/sn-vancouver-num.bst` | Springer's Vancouver numbered style |
| `Makefile` | build, submission build, watch, latexdiff, re-fetch the `.bst` |

The only thing vendored is the bibliography style, which the Makefile reaches
through `BSTINPUTS`, so nothing has to be installed system-wide. `make
fetch-bst` re-downloads it from
[Springer Nature's LaTeX author support page](https://www.springernature.com/gp/authors/campaigns/latex-author-support).

Everything else is stock TeX Live: `geometry`, `newtx`, `amsmath`, `booktabs`,
`array`, `caption`, `natbib`, `algorithm`/`algpseudocode`, `lineno`, `hyperref`.

### If you want the BMMB layout back

An earlier version of this folder was set in Springer Nature's `sn-jnl.cls`, the
class *Biomechanics and Modeling in Mechanobiology* uses. It is in the history:

```bash
git show 00e082c:manuscript/manuscript.tex
```

and `git checkout 00e082c -- manuscript/` restores that whole version, class
file included. Springer accepts any reasonable format at initial submission, so
the plain layout here is fine to send.

## Reference style

The Word manuscript cites numerically and formats its reference list in
Vancouver style, so this uses `natbib` in `numbers,sort&compress` mode with
Springer's `sn-vancouver-num.bst`. `natbib` rather than the lighter `cite`
package because that `.bst` writes author–year labels into `\bibitem`, which
only `natbib` knows to ignore when numbering. `sort&compress` is what turns
`\cite{ref08,ref13,ref14,ref15}` into "[8, 13–15]", as in the source.

`sn-vancouver-num.bst` numbers in **citation order**. The Word reference list is
*not* in citation order — reference [5], for instance, first appears in the
second paragraph of the Introduction, after [10]. To keep the published
numbering, `manuscript.tex` opens with a `\nocite{ref01,…,ref29}` that pins the
order. It has to stay the first citation-producing command in the file.

## The AIM-E revision

The source no longer matches `Prestress_20261112_MRP.docx`. The method it
describes is now **AIM-E**: the AIM iterates on the mixture itself instead of
on an elastin model loaded by an effective traction assembled once on the
imaged geometry. `git show c4f6643:manuscript/manuscript.tex` is the last
verbatim translation, and `make diff OLD=<that file>` renders the change.

What moved, in the source:

| | |
|---|---|
| Eq. 3 | was the body-force split `∇·σ_t^e + Σ f^ef = 0`; is now the prescribed homeostatic fiber stress `σ_t^ef = φ_ef (J_o/J) σ_h^ef n⊗n`, with `n = G_e m / ‖G_e m‖` |
| old Eq. 7 | **deleted** — it lumped the fiber stress into a surface traction. 14 numbered equations became 13, and everything after it renumbered |
| Eq. 8 (was 8) | discretizes Eq. 6 with both stresses in the volume integral |
| Eq. 9 (was 9) | `T_a` now carries the fiber stress; `F_a` is the *in vivo* traction alone |
| Algorithm 1 | a new line updates `J_o = det(∂x/∂X^k)` each iteration; the solve takes `t_ivo` and the mixture, not `t_effective` |

Text changed where it asserted the elastin-only forward model: one paragraph of
the Introduction, the Methods lead, §2.3 (which gained two paragraphs
explaining why the operator being iterated has to be the one that defines
mechanobiological equilibrium), four sentences of the Discussion, the
Conclusion, and the Figure 1 caption. Everything else is untouched.

**Results §3 and Figures 2–5 have not been rerun.** They are still the numbers
of the elastin-load AIM, and a `%% TODO` in the source says so.

Figure 1 is also unchanged. Its decomposition still holds — elastin carries the
difference between the *in vivo* nodal force and the fiber nodal force — but
the figure gives no hint that under AIM-E that difference is re-formed on the
current configuration at every iteration, which the caption now states.

## How faithful the translation is

*This section describes the translation as it stood before the AIM-E revision
above.*

The body text was verbatim: every character of the Word document's running text
was diffed against the LaTeX source, and the built PDF was diffed against it
again. Nothing was added, dropped or reworded — typos and all (e.g. "we
generalize our tissue's hyperelastic material behavior as comprising", "This
goes on to show that the method is not restricted to tissue compositions"). All
14 numbered equations, both tables, all 5 figures and all 61 citations carried
over, with the same numbers.

What differs from the Word document:

- **Cross-references.** Word spelled out "Eq. 1", "Fig. 3A", "the Table". These
  are now `\ref`s, so they renumber themselves. One wording change followed:
  "mentioned in the Table" became "mentioned in Table 1", because the table is
  now numbered.
- **The algorithm.** The Word pseudo-code was a one-column table with hand-typed
  line numbers 1–18. It is now an `algorithm` float with `algpseudocode`, which
  reproduces the same 18 numbered lines and adds the float number
  ("Algorithm 1"; Word just said "Algorithm:").
- **The references heading.** Word's "REFERENCES" is LaTeX's "References".
- **Units.** `0.33 mm` was italic math in Word; it is now `0.33\,\mathrm{mm}`
  via the `\unit` macro defined in the preamble.
- **Notation.** Word set tensors in bold *italic* and the differential of an
  integral in italic. Both are upright here; see below.
- **Bibliography.** Entries were recovered from the EndNote records embedded in
  the .docx, so author lists and initials are rendered by the `.bst` rather than
  copied from Word's output. A few initials therefore differ in length
  (Word: "Ramaekers MJFG", here: "Ramaekers MJ"). Five entries had no embedded
  record (`ref11`, `ref12`, `ref14`, `ref27`, `ref28`) and were reconstructed
  from the formatted list, where EndNote had already truncated two of the author
  lists with "et al."; those are marked in `references.bib`.

Section numbering ("1. Introduction", "2.1 Governing equations"), the italic
fourth-level headings (*Mouse aorta*, *Convergence and residuals*, …) and the
"Figure 1." caption prefix all match the source.

What the source document does not have, and neither does this: an abstract,
keywords, author e-mail addresses, and the declarations (funding, competing
interests, data availability) that BMMB asks for at submission.

## Notation

Tensors and vectors are **bold upright**, scalars italic, and the differential
of an integral upright:

| | |
|---|---|
| `\tens{F}` | `\mathbf{F}` — Latin tensors and vectors |
| `\tsigma`, `\tvarepsilon` | `\bm{\upsigma}`, `\bm{\upvarepsilon}` — the two Greek ones |
| `\dd` | `\mathrm{d}`, for `\dd v`, `\dd s`, `\dd v^{el}`, `\dd s^{el}` |

`\mathbf` does not reach the Greek alphabet, which is why the Greek tensors go
through `upgreek` for the upright shape and `bm` to embolden it. Use `\tens`
rather than `\mathbf` directly, so a change of convention is one line.

`\dd` is only for differentials. The `d` in `d = \theta`, `\lambda_d^\alpha`
and `\sigma_{dd}` is an index and stays italic.

The conversion from the Word document's bold italic was mechanical and
checked: 145 Latin tensors, 19 `\sigma`, 4 `\varepsilon`, 17 differentials, and
one subscript `e` that Word had bolded by accident and is now a plain index.
Diffing the PDF's text layer before and after leaves exactly that subscript.

**The figures still use the old notation.** They are bitmaps from Word, so
figure 1 shows bold *italic* **F** and **t** against the bold upright ones in
the text. Nothing can be done about that short of redrawing it.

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

At `width=\textwidth`, now 6.50 in on letter paper with 1 in margins, the
embedded bitmaps land at:

| | pixels | effective |
|---|---|---|
| figure 1 (schematic) | 1604 × 944 | **247 dpi** |
| figure 2 (convergence) | 2000 × 1086 | 308 dpi |
| figure 3 (residuals, 3D) | 1441 × 631 | **222 dpi** |
| figure 4 (prestretch glyphs, 3D) | 1499 × 1107 | **231 dpi** |
| figure 5 (histograms) | 11411 × 6471 | 1756 dpi |

The wider text block costs about 50 dpi against the old journal layout, so
figures 1, 3 and 4 are now under the 300 dpi that Springer asks for. Figures 1,
2 and 5 are line art and want vector PDF; figures 3 and 4 are volume renderings
and will stay raster, so those two want a re-render at print size.
