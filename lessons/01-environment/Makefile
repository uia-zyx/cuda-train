.PHONY: run build
ROOT := ../..
PYTHON ?= python3
build:
	$(MAKE) -C $(ROOT) build/cpu/00_hello
run: build
	$(ROOT)/build/cpu/00_hello
