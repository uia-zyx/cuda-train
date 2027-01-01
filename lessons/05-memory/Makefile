.PHONY: run build math
ROOT := ../..
PYTHON ?= python3
build:
	$(MAKE) -C $(ROOT) build/cuda/04_transpose
run: build
	$(ROOT)/build/cuda/04_transpose

math:
	$(PYTHON) math_lab.py
