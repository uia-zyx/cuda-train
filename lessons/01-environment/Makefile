.PHONY: run build math
ROOT := ../..
PYTHON ?= python3
build:
	$(MAKE) -C $(ROOT) build/cpu/00_hello
run: build
	$(ROOT)/build/cpu/00_hello

math:
	$(PYTHON) math_lab.py
