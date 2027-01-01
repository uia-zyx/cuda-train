.PHONY: run build
ROOT := ../..
PYTHON ?= python3
build:
	$(MAKE) -C $(ROOT) build/cuda/04_transpose
run: build
	$(ROOT)/build/cuda/04_transpose
