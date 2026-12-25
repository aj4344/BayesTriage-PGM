PYTHON ?= python

.PHONY: install test reproduce audit report clean

install:
	$(PYTHON) -m pip install -e .

test:
	$(PYTHON) -m pytest

reproduce:
	$(PYTHON) experiments/run_all.py

audit:
	$(PYTHON) experiments/audit.py

report:
	cd report && pdflatex -interaction=nonstopmode -halt-on-error report.tex && pdflatex -interaction=nonstopmode -halt-on-error report.tex
	rm -f report/*.aux report/*.log report/*.out

# Build artefacts and caches only. Results, figures and the downloaded survey file are kept.
clean:
	rm -f report/*.aux report/*.log report/*.out
	rm -rf .pytest_cache build dist src/*.egg-info
	find src experiments tests -name __pycache__ -type d -prune -exec rm -rf {} +
