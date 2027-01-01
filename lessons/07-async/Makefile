.PHONY: run build
ROOT := ../..
PYTHON ?= python3
build:
	$(MAKE) -C $(ROOT) build/cuda/08_streams build/cuda/09_graph
run: build
	$(ROOT)/build/cuda/08_streams
	$(ROOT)/build/cuda/09_graph
