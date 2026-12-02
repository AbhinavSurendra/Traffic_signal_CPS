PY ?= python

.PHONY: setup test lint e1 e2 results proposal report all clean

setup:            ## install the package and dev tools (run inside a virtualenv)
	$(PY) -m pip install -e ".[dev]"

test:             ## unit tests, including embedding soundness
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests experiments

e1:               ## D1: baselines on the toy line -> results/E1_baselines
	$(PY) experiments/e1_baselines.py

e2:               ## D3: embedding and estimator -> results/E2_embedding
	$(PY) experiments/e2_embedding.py

results: e1 e2

proposal:         ## D0 one-pager (needs latexmk)
	cd reports/proposal && latexmk -pdf -quiet proposal.tex

report:           ## D6 final report (needs latexmk)
	cd reports/final && latexmk -pdf -quiet main.tex

all: test results proposal report

clean:
	rm -rf .pytest_cache build *.egg-info src/*.egg-info
	cd reports/proposal && latexmk -C -quiet || true
	cd reports/final && latexmk -C -quiet || true
