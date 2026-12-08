# Figures for the augmented iterative method paper.
#
#   make figures          regenerate every figure from the archived results
#   make fetch            download that archive (set URL=... or PRESTRESS_DATA_URL)
#   make archive          rebuild the archive from a local output/ tree
#   make test             the checks that do not need FEBio
#
# "make figures" needs no FEBio, no cluster and none of the source geometry:
# each .vtu carries its own mesh, displacement, principal stretches and
# directions.  See docs/data_release.md.

PYTHON ?= python3
DATA   ?= data
FIGDIR ?= figures
# The ladders run past the point where the residual settles -- 48 iterates
# on the cylinder and the aorta -- so the flat tail is measured rather than
# assumed.  The figures are cut back to the part that carries information,
# and the three settle at very different iterates: the cylinder by 12 and
# the heart by 11, but the aorta not until 31.  One cut for all three would
# have to carry the aorta's, leaving the other two with twenty iterates of
# flat line.  So they are cut separately and get their own x axis.
MAXIT  ?= --max-iteration cylinder=15 heart=15 aorta=35
# Publication type: these run the full text width, so the labels can carry
# more than the one-column default plotstyle sets.
FONTSC ?= --font-scale 2.0
# the frame Fig. 5 is printed with; a handful of folded wedges at the
# aortic branch junctions otherwise stretch it to 3.1
XLIM  ?= --xlim 0.85 1.20
URL    ?=

CASES := cylinder aorta heart

.PHONY: figures fetch archive test clean help

help:
	@sed -n '3,6p' Makefile

fetch:
	$(PYTHON) scripts/fetch_results.py $(if $(URL),--url $(URL),) --dest $(DATA)

figures:
	@mkdir -p $(FIGDIR)
	@for c in $(CASES); do \
		echo "--- $$c ---"; \
		$(PYTHON) scripts/visualize_prestress.py \
			--from-vtu $(DATA)/vtu/$$c.vtu \
			--out $(FIGDIR)/prestress_$$c || exit 1; \
	done
	$(PYTHON) scripts/plot_convergence.py --root $(DATA) $(MAXIT) $(FONTSC) \
		--cases cylinder aorta heart \
		--ladder cylinder=ladders/cylinder_aim.json \
			 aorta=ladders/aorta_p130_aim.json \
			 heart=ladders/heart_aim.json \
		--ladder2 cylinder=ladders/cylinder_aim_e.json \
			  aorta=ladders/aorta_p130_aim_e.json \
			  heart=ladders/heart_aim_e.json \
		--out $(FIGDIR)/variants.pdf --png
	$(PYTHON) scripts/prestretch_hist.py --root $(DATA) $(XLIM) \
		--out-fig $(FIGDIR)/prestretch.pdf --png
	$(PYTHON) scripts/plot_convergence.py --root $(DATA) --bare \
		$(MAXIT) $(FONTSC) \
		--cases cylinder aorta heart \
		--ladder cylinder=ladders/cylinder_aim.json \
			 aorta=ladders/aorta_p130_aim.json \
			 heart=ladders/heart_aim.json \
		--frame-from cylinder=ladders/cylinder_aim_e.json \
			     aorta=ladders/aorta_p130_aim_e.json \
			     heart=ladders/heart_aim_e.json \
		--out $(FIGDIR)/fig_aim.pdf --png
	$(PYTHON) scripts/plot_convergence.py --root $(DATA) --bare \
		$(MAXIT) $(FONTSC) \
		--cases cylinder aorta heart \
		--ladder cylinder=ladders/cylinder_aim_e.json \
			 aorta=ladders/aorta_p130_aim_e.json \
			 heart=ladders/heart_aim_e.json \
		--frame-from cylinder=ladders/cylinder_aim.json \
			     aorta=ladders/aorta_p130_aim.json \
			     heart=ladders/heart_aim.json \
		--out $(FIGDIR)/fig_aim_e.pdf --png
	@echo "\nfigures in $(FIGDIR)/"

archive:
	$(PYTHON) scripts/package_results.py

test:
	$(PYTHON) tests/test_basics.py

clean:
	rm -rf $(FIGDIR) dist
