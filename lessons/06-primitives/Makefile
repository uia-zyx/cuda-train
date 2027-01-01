.PHONY: run build math
ROOT := ../..
PYTHON ?= python3
build:
	$(MAKE) -C $(ROOT) build/cuda/05_reduce build/cuda/06_histogram build/cuda/07_scan
run: build
	$(ROOT)/build/cuda/05_reduce
	$(ROOT)/build/cuda/06_histogram
	$(ROOT)/build/cuda/07_scan

math:
	$(PYTHON) math_lab.py
