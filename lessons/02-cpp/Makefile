.PHONY: run build math
ROOT := ../..
PYTHON ?= python3
build:
	$(MAKE) -C $(ROOT) build/cpu/01_raii build/cpu/02_parallel build/cpu/03_layout
run: build
	$(ROOT)/build/cpu/01_raii
	$(ROOT)/build/cpu/02_parallel
	$(ROOT)/build/cpu/03_layout

math:
	$(PYTHON) math_lab.py
