"""One matplotlib style for every figure in the paper.

Import and call :func:`use` before plotting.  Figures are saved with
:func:`save`, which always writes a PDF -- vector text, vector lines, and
the same fonts as the manuscript -- and a PNG alongside only when asked for
one to look at.

LaTeX rendering is on when a working ``latex`` is on PATH and off otherwise,
because a missing TeX installation makes matplotlib fail at draw time rather
than at import, which is a confusing way to lose a long run.  The fallback
is mathtext with the same Computer Modern faces, so the two differ in
kerning and nothing else.  :func:`use` reports which one it picked.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

# The manuscript is a Word document in Times; matplotlib's newtxtext gives
# the same shapes under LaTeX, and stix is the closest mathtext face.
PREAMBLE = r"""
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\let\Bbbk\relax
\usepackage{newtxtext,newtxmath}
\usepackage{siunitx}
\usepackage{bm}
\usepackage{upgreek}
%% The manuscript's notation, verbatim from manuscript/manuscript.tex, so a
%% figure axis and the equation it refers to set the same glyphs: tensors and
%% vectors bold upright, an upright differential, upright units after a thin
%% space.  \mathbf does not reach Greek, hence upgreek + bm for sigma.
\newcommand{\tens}[1]{\mathbf{#1}}
\newcommand{\tsigma}{\bm{\upsigma}}
\newcommand{\tvarepsilon}{\bm{\upvarepsilon}}
\newcommand{\dd}{\mathrm{d}}
%% siunitx defines \unit too, and its version is not the manuscript's.
%% Define ours either way, so the preamble does not depend on load order.
\makeatletter
\@ifundefined{unit}%
  {\newcommand{\unit}[1]{\,\mathrm{#1}}}%
  {\renewcommand{\unit}[1]{\,\mathrm{#1}}}
\makeatother
"""

#: one column of a two-column page, in inches
COLUMN_WIDTH = 3.5
#: full text width
TEXT_WIDTH = 7.16

_state = {"latex": None}


def latex_available() -> bool:
    """True when matplotlib's usetex path will actually work.

    Checks that ``latex`` runs *and* that the packages the preamble asks for
    are installed, since a TeX Live without newtx fails only at draw time.
    """
    if _state["latex"] is not None:
        return bool(_state["latex"])
    ok = False
    if shutil.which("latex") and shutil.which("dvipng"):
        try:
            r = subprocess.run(["kpsewhich", "newtxtext.sty"],
                               capture_output=True, text=True, timeout=20)
            ok = r.returncode == 0 and bool(r.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            ok = False
    _state["latex"] = ok
    return ok


def _embed_whole_type1_fonts() -> None:
    """Undo matplotlib 3.11's subsetting of Type 1 fonts under usetex.

    The subset loses the glyph at character code 0, which in the symbol font
    of newtxmath is the minus sign: every ``10^{-8}`` on a log axis prints as
    ``10^{8}`` with a gap, and nothing warns about it.  Version 3.10 embedded
    the fonts whole; this goes back to that, for a few tens of kilobytes.
    """
    try:
        from matplotlib import _type1font
        if hasattr(_type1font.Type1Font, "subset"):
            _type1font.Type1Font.subset = lambda self, *_: self
    except ImportError:                                 # moved or renamed
        print("  plot style: cannot turn off Type 1 subsetting; check the "
              "minus signs on log axes")


def use(latex: bool | None = None, quiet: bool = False) -> bool:
    """Apply the paper style.  Returns whether LaTeX rendering is on."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tex = latex_available() if latex is None else bool(latex)
    plt.rcParams.update({
        "text.usetex": tex,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 10,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "0.8",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    if tex:
        plt.rcParams["text.latex.preamble"] = PREAMBLE
        _embed_whole_type1_fonts()
    if not quiet:
        print(f"  plot style: {'LaTeX' if tex else 'mathtext (no usable latex)'}")
    return tex


_TEX_SPECIAL = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
                "{": r"\{", "}": r"\}",
                "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def txt(s: str) -> str:
    """Plain prose that survives either renderer.

    Under usetex an unescaped ``&`` is an alignment tab and LaTeX stops with
    "Misplaced alignment tab character", which matplotlib surfaces only as
    "No pages of output" at draw time -- long after the run started.  ``$``
    is deliberately *not* escaped, so math can be concatenated on:

        ax.set_ylabel(txt("after equilibrated G&R: ") + r"$\\max|u|$")
    """
    import matplotlib.pyplot as plt
    if not plt.rcParams.get("text.usetex"):
        return s
    return "".join(_TEX_SPECIAL.get(c, c) for c in s)


def emph(s: str) -> str:
    """``@...@`` spans to italics, after the rest of the string is escaped.

    :func:`txt` escapes TeX specials, so the markup cannot be written as
    \\textit directly -- the backslash would survive and the braces would be
    escaped.  Under mathtext, where \\textit is not a thing, the markers are
    simply dropped.
    """
    import matplotlib.pyplot as plt
    if "@" not in s:
        return s
    parts = s.split("@")
    if not plt.rcParams.get("text.usetex"):
        return "".join(parts)
    return "".join(p if i % 2 == 0 else r"\textit{" + p + "}"
                   for i, p in enumerate(parts))


def save(fig, path, png: bool = False, dpi: int = 300) -> Path:
    """Write ``path`` as PDF, and a PNG beside it only if asked.

    The paper takes vector figures; a PNG is for looking at in a terminal or
    a chat, so it is opt-in rather than something every run leaves behind.
    """
    path = Path(path).with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    if png:
        fig.savefig(path.with_suffix(".png"), dpi=dpi)
    return path
