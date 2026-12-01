# The manuscript, in the Springer Nature journal style used by BMMB.
#
#   make              build manuscript.pdf
#   make watch        rebuild on every save (latexmk -pvc)
#   make diff OLD=... word-level diff against another .tex (needs latexdiff)
#   make fetch-class  re-download sn-jnl.cls and the .bst files from Springer
#   make clean        remove build products, keep the PDF
#   make distclean    remove build products and the PDF

LATEXMK ?= latexmk
PDFLATEX ?= pdflatex
BIBTEX   ?= bibtex

MAIN   := manuscript
BUILD  := build
STYLE  := style
FIGS   := $(wildcard figures/*.png)

# sn-jnl.cls lives in style/, the .bst files in style/bst/; TEXINPUTS and
# BSTINPUTS point there so nothing has to be installed system-wide.
export TEXINPUTS := $(CURDIR)/$(STYLE):$(TEXINPUTS)
export BSTINPUTS := $(CURDIR)/$(STYLE)/bst:$(BSTINPUTS)

# Springer Nature journal article template (December 2024), from
# https://www.springernature.com/gp/authors/campaigns/latex-author-support
SN_URL ?= https://cms-resources.apps.public.k8s.springernature.io/springer-cms/rest/v1/content/18782940/data/v12

.PHONY: all watch diff fetch-class clean distclean help

all: $(MAIN).pdf

help:
	@sed -n '3,8p' Makefile

$(MAIN).pdf: $(MAIN).tex references.bib $(FIGS) $(STYLE)/sn-jnl.cls
	$(LATEXMK) -pdf -bibtex -interaction=nonstopmode -halt-on-error \
		-outdir=$(BUILD) $(MAIN).tex
	@cp $(BUILD)/$(MAIN).pdf $@
	@echo "\n--> $@"

watch: $(STYLE)/sn-jnl.cls
	$(LATEXMK) -pdf -bibtex -pvc -interaction=nonstopmode -outdir=$(BUILD) $(MAIN).tex

# make diff OLD=../some/older/manuscript.tex
diff:
	@test -n "$(OLD)" || { echo "usage: make diff OLD=<old .tex>"; exit 1; }
	latexdiff $(OLD) $(MAIN).tex > $(BUILD)/$(MAIN)-diff.tex
	$(LATEXMK) -pdf -bibtex -interaction=nonstopmode -outdir=$(BUILD) \
		$(BUILD)/$(MAIN)-diff.tex
	@cp $(BUILD)/$(MAIN)-diff.pdf $(MAIN)-diff.pdf
	@echo "\n--> $(MAIN)-diff.pdf"

# Refresh the vendored class and bibliography styles from Springer Nature.
fetch-class:
	@tmp=$$(mktemp -d) && \
	curl -fsSL -o $$tmp/sn.zip "$(SN_URL)" && \
	unzip -qo $$tmp/sn.zip -d $$tmp && \
	cp $$tmp/sn-article-template/sn-jnl.cls $(STYLE)/ && \
	cp $$tmp/sn-article-template/bst/sn-vancouver-num.bst \
	   $$tmp/sn-article-template/bst/sn-basic.bst \
	   $$tmp/sn-article-template/bst/sn-mathphys-num.bst $(STYLE)/bst/ && \
	rm -rf $$tmp && \
	echo "updated $(STYLE)/sn-jnl.cls and $(STYLE)/bst/*.bst"

clean:
	rm -rf $(BUILD)

distclean: clean
	rm -f $(MAIN).pdf $(MAIN)-diff.pdf
