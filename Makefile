PYTHON ?= python

.PHONY: all install logs results figures paper test clean

all: logs results

install:
	$(PYTHON) -m pip install -e ".[analysis,dev]"

# Unpack the episode logs into logs/runs/ (about 1.1 GB unpacked).
logs: logs/runs/.unpacked
logs/runs/.unpacked: logs/runs_llm.tar.xz logs/runs_llm_v2b.tar.xz logs/runs_tinker_distill.tar.xz
	for f in $^; do tar -xJf $$f; done
	touch $@

# Rescore the logs and redraw every figure (writes results/ and paper/figs/).
results: logs
	$(PYTHON) analysis/reproduce.py

# Redraw the figures from the tables already in results/ (no rescoring).
figures:
	$(PYTHON) analysis/reproduce.py --figures

paper:
	cd paper && latexmk -pdf main.tex

test:
	$(PYTHON) -m pytest -q tests

clean:
	rm -rf logs/runs
