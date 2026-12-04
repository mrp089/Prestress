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
	$(PYTHON) scripts/plot_convergence.py --root $(DATA) \
		--cases cylinder aorta heart \
		--ladder cylinder=ladders/cylinder_aim.json \
			 aorta=ladders/aorta_p130_aim.json \
			 heart=ladders/heart_aim.json \
		--ladder2 cylinder=ladders/cylinder_aim_e.json \
			  aorta=ladders/aorta_p130_aim_e.json \
			  heart=ladders/heart_aim_e.json \
		--out $(FIGDIR)/variants.pdf --png
	$(PYTHON) scripts/plot_convergence.py --root $(DATA) \
		--cases aorta@97 aorta@130 \
		--ladder aorta@97=ladders/aorta_p97_aim.json \
			 aorta@130=ladders/aorta_p130_aim.json \
		--ladder2 aorta@97=ladders/aorta_p97_aim_e.json \
			  aorta@130=ladders/aorta_p130_aim_e.json \
		--subtitle "aorta@97=97 mmHg, external tissue support 1 kPa/mm" \
			   "aorta@130=130 mmHg, external tissue support 1 kPa/mm" \
		--out $(FIGDIR)/aorta_variants.pdf --png
	$(PYTHON) scripts/prestretch_hist.py --root $(DATA) \
		--out-fig $(FIGDIR)/prestretch.pdf --png
	$(PYTHON) scripts/plot_convergence.py --root $(DATA) --bare \
		--cases cylinder aorta heart \
		--ladder cylinder=ladders/cylinder_aim.json \
			 aorta=ladders/aorta_p130_aim.json \
			 heart=ladders/heart_aim.json \
		--frame-from cylinder=ladders/cylinder_aim_e.json \
			     aorta=ladders/aorta_p130_aim_e.json \
			     heart=ladders/heart_aim_e.json \
		--out $(FIGDIR)/fig_aim.pdf --png
	$(PYTHON) scripts/plot_convergence.py --root $(DATA) --bare \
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
