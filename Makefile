.PHONY: install test figures audit verify site

PYTHON ?= python3
SITE_DIR ?= outputs/site

install:
	$(PYTHON) -m pip install -r requirements-pinned.txt
	$(PYTHON) -m pip install -e . --no-deps

test:
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:$(PYTHONPATH) $(PYTHON) -m pytest -q -p no:cacheprovider

figures:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/render_paper_figures.py

audit:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/audit_release.py

verify: test audit

# Static project page: site/ plus the README figures, published by .github/workflows/pages.yml.
site:
	mkdir -p $(SITE_DIR)/figures
	cp -R site/. $(SITE_DIR)/
	cp assets/figures/*.png $(SITE_DIR)/figures/
