# The manuscript: letter paper, 1 in margins, page numbers.
#
#   make              build manuscript.pdf
#   make submission   the same with line numbers, as manuscript-lineno.pdf
#   make watch        rebuild on every save (latexmk -pvc)
#   make diff OLD=... word-level diff against another .tex (needs latexdiff)
#   make fetch-bst    re-download sn-vancouver-num.bst from Springer
#   make clean        remove build products, keep the PDFs
#   make distclean    remove build products and the PDFs

LATEXMK ?= latexmk
PDFLATEX ?= pdflatex
BIBTEX   ?= bibtex

MAIN   := manuscript
BUILD  := build
STYLE  := style
FIGS   := $(wildcard figures/*.png) $(wildcard figures/*.pdf) \
          $(wildcard figures/*.tex)

# The Vancouver bibliography style lives in style/bst/, so nothing has to be
# installed system-wide.
export BSTINPUTS := $(CURDIR)/$(STYLE)/bst:$(BSTINPUTS)

# Springer Nature journal article template (December 2024), from
# https://www.springernature.com/gp/authors/campaigns/latex-author-support
SN_URL ?= https://cms-resources.apps.public.k8s.springernature.io/springer-cms/rest/v1/content/18782940/data/v12

.PHONY: all submission watch diff fetch-bst clean distclean help

all: $(MAIN).pdf

help:
	@sed -n '3,9p' Makefile

$(MAIN).pdf: $(MAIN).tex references.bib $(FIGS)
	$(LATEXMK) -pdf -bibtex -interaction=nonstopmode -halt-on-error \
		-outdir=$(BUILD) $(MAIN).tex
	@cp $(BUILD)/$(MAIN).pdf $@
	@echo "\n--> $@"

# Same source, built with \submission defined, so lineno numbers the margin.
submission: $(MAIN).tex references.bib $(FIGS)
	$(LATEXMK) -pdf -bibtex -interaction=nonstopmode -halt-on-error \
		-usepretex='\def\submission{}' \
		-outdir=$(BUILD)/lineno -jobname=$(MAIN) $(MAIN).tex
	@cp $(BUILD)/lineno/$(MAIN).pdf $(MAIN)-lineno.pdf
	@echo "\n--> $(MAIN)-lineno.pdf"

watch:
	$(LATEXMK) -pdf -bibtex -pvc -interaction=nonstopmode -outdir=$(BUILD) $(MAIN).tex

# make diff OLD=../some/older/manuscript.tex
diff:
	@test -n "$(OLD)" || { echo "usage: make diff OLD=<old .tex>"; exit 1; }
	latexdiff $(OLD) $(MAIN).tex > $(BUILD)/$(MAIN)-diff.tex
	$(LATEXMK) -pdf -bibtex -interaction=nonstopmode -outdir=$(BUILD) \
		$(BUILD)/$(MAIN)-diff.tex
	@cp $(BUILD)/$(MAIN)-diff.pdf $(MAIN)-diff.pdf
	@echo "\n--> $(MAIN)-diff.pdf"

# Refresh the vendored bibliography style from Springer Nature.
fetch-bst:
	@tmp=$$(mktemp -d) && \
	curl -fsSL -o $$tmp/sn.zip "$(SN_URL)" && \
	unzip -qo $$tmp/sn.zip -d $$tmp && \
	cp $$tmp/sn-article-template/bst/sn-vancouver-num.bst $(STYLE)/bst/ && \
	rm -rf $$tmp && \
	echo "updated $(STYLE)/bst/sn-vancouver-num.bst"

clean:
	rm -rf $(BUILD)

distclean: clean
	rm -f $(MAIN).pdf $(MAIN)-lineno.pdf $(MAIN)-diff.pdf
