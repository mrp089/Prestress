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
| `figures/` | figure 1 as extracted from the .docx; figures 2-5 regenerated from this repository's own results |
| `figures/original/` | figures 2-5 as extracted from the .docx, kept for reference |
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

## The mixture revision

The source no longer matches `Prestress_20261112_MRP.docx`. The AIM now
iterates on the mixture itself instead of on an elastin model loaded by an
effective traction assembled once on the imaged geometry.

**A note on the name.** This variant was called AIM-E while both were in the
manuscript. The manuscript now reports only this one and calls it the AIM, so
the name has gone from the text. It survives in the repository as a run label
-- `output/*_aim_e`, `data/ladders/*_aim_e.json` -- because the earlier
fiber-load runs are still in `output/` beside it and the two have to be told
apart. `git show c4f6643:manuscript/manuscript.tex` is the last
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

Results §3 and Figures 2-5 were then rerun from this repository's mixture
results; see **Figures** below for which run each panel comes from. The
fiber-load comparison that the first revision carried in Figs. 2 and 3 and in
four paragraphs of §3 and §4 has since been dropped: the manuscript reports
one method. The argument for why the operator being iterated has to be the one
that defines mechanobiological equilibrium stays, without numbers from the
variant that is no longer reported.

Figure 1 is also unchanged. Its decomposition still holds — elastin carries the
difference between the *in vivo* nodal force and the fiber nodal force — but
the figure gives no hint that the difference is re-formed on the current
configuration at every iteration, which the caption now states.

## How faithful the translation is

*This section describes the translation as it stood before the mixture revision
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

`figures/figure1.png` is the bitmap embedded in the .docx, at its original
resolution, unmodified. **It cannot be regenerated from this repository**, and
it still draws the additive split of the elastin-load AIM; see the `%% NOTE`
above the float in `manuscript.tex`. The originals of figures 2-5 are kept in
`figures/original/`.

Figures 2-5 are regenerated from the archived results in the repository root's
`data/`, by the same scripts the root `Makefile` drives:

| file | script | source |
|---|---|---|
| `figure2.pdf` | `scripts/plot_convergence.py --no-suptitle --cases cylinder aorta heart` | `data/ladders/{cylinder,aorta_p130,heart}_aim_e.json`. Pass the matching `_aim.json` to `--ladder2` to put the fiber-load runs back as open symbols |
| `figure3a.pdf`, `figure4a{1,2,3}.png` | `scripts/visualize_prestress.py --from-vtu data/vtu/cylinder.vtu` | the mixture fixed point of the cylinder run |
| `figure3b.pdf`, `figure4b{1,2,3}.png` | `scripts/visualize_prestress.py --from-vtu data/vtu/aorta.vtu` | the mixture fixed point of the 130 mmHg aorta run |
| `figure3c.pdf`, `figure4c{1,2,3}.png` | `scripts/visualize_prestress.py --from-vtu data/vtu/heart.vtu` | the mixture fixed point of the heart run |
| `figure5.pdf` | `scripts/prestretch_hist.py --cases cylinder aorta heart --no-suptitle --font-scale 2.6 --xlim 0.85 1.20` | `data/prestretch_{cylinder,aorta,heart}.npz` |

The 3D panels are cropped to the ink before they go in. `figure4*` carry no
text at all and are labelled by the LaTeX tabular that lays them out.

`figure3{a,b,c}` are PDFs, not PNGs, and the colour bar under each model is
not VTK's. `--bar-below` (on by default) renders the model with no bar, crops
it, and composes it in matplotlib over a horizontal bar drawn under the
manuscript's own preamble, so the bar's numerals are the caption's numerals
and the whole panel is vector except the shaded surface itself. The panel is
written at exactly `--panel-height` inches -- 2.5, which is the height the
`\includegraphics` in `manuscript.tex` asks for -- so the type lands on the
page at the 9 pt it was set at; change one and change the other. The top of
each scale is rounded up to a round multiple of a 1/2/2.5/5 step just above
the 99th percentile, and the bar carries an arrow where values run past it.
`--bar-right` puts VTK's old vertical bar back.

### Which run each panel comes from

The cylinder is consistent throughout: ladder, displacement, glyphs and
histograms are all the mixture run at `c_e = 260 kPa` and 120 mmHg,
`output/cyl_v3_aim_e`. The published archive carries that run too; until
December 2026 it carried the `c_e = 1000 kPa` cylinder instead, so it could
not redraw 3A or 4A. Both are packed now, the 1000 kPa one as
`vtu/cylinder_ce1000.vtu`.

So are the aorta and the heart. Every aortic panel -- the ladder in 2, the
displacement in 3B, the glyphs in the middle row of 4 and the histograms in
the middle row of 5 -- comes from the same 130 mmHg mixture run,
`output/aorta_k1_p130_tight`, at `c_e = 1000 kPa` with the Robin support
`k = 1 kPa/mm`. `scripts/pull_aorta_p130.sh` brings its `iterates.npz` down
from the cluster and redraws all of it; only that one file has to travel,
because the wall rebuilds locally from the VMR surface and the cached ray-cast
radius node for node.

The heart is the same arrangement one geometry over: ladder, displacement in
3C, glyphs and histograms all come from `output/heart_tight`, the mixture run at
diastatic pressures with the pericardial support `k = 2 kPa/mm`. Its
`iterates.npz` is 154 MB and also lives on the cluster; `aim_e_final.npz` is
all that has to travel, and `eva.vtu` is already in the repository root.

It was not always so. Until December 2026 the three aortic panel groups were the
97 mmHg configuration of the earlier elastin-load AIM -- `data/vtu/aorta.vtu`,
built from `output/p97/aim_nodal.npz` -- which was then the only aortic field
archived on this machine. That archive is still there, and
`--from-vtu data/vtu/aorta.vtu` still replays it. The prestretch medians it
gives (1.024, 0.998, 0.978) are the 97 mmHg values the manuscript used to
quote; the 130 mmHg run gives 1.033, 0.998, 0.970.

### Elastin modulus

Table 1 now lists two values of `c_e`. Table 1 of the Word manuscript lists
only `1000 kPa`, cited to a study of the human ascending aorta, while `c1` and
`c2` come from the mouse descending thoracic aorta -- the vessel the cylinder
models. At `1000 kPa` the analytical solution does not return the unloaded
dimensions the manuscript itself reports; at `260 kPa` it does, to three
figures. The cylinder here therefore runs at `260 kPa` and the aorta at
`1000 kPa`. See `docs/corrections.md` §1.

### Resolution

Figures 2 and 5 are now vector PDF. Figure 1 is still the .docx bitmap, and
figures 3 and 4 are volume renderings, so those stay raster:

| | pixels | placed at | effective |
|---|---|---|---|
| figure 1 (schematic) | 1604 x 944 | 6.50 in wide | **247 dpi** |
| figure 3a (cylinder) | 1183 x 1696 | 2.50 in tall | 678 dpi |
| figure 3b (aorta) | 1303 x 2067 | 2.50 in tall | 827 dpi |
| figure 4a* (cylinder) | 864 x 2107 | 2.10 in tall | 1003 dpi |
| figure 4b* (aorta) | ~920 x 2055 | 2.10 in tall | 979 dpi |
| figure 3c (heart) | 1350 x 1297 | 2.50 in tall | 519 dpi |
| figure 4c* (heart) | ~1040 x 1428 | 2.10 in tall | 680 dpi |

Only figure 1 is now under the 300 dpi Springer asks for, and it is the one
panel that has to be redrawn anyway.
