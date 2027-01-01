.PHONY: run build math
ROOT := ../..
PYTHON ?= python3
build:
	@echo 'No standalone compiled CUDA binaries in this lesson'
run:
	$(PYTHON) scheduler.py
	$(PYTHON) benchmark.py --help

math:
	$(PYTHON) math_lab.py
