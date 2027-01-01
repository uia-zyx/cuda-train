.PHONY: run build math
ROOT := ../..
PYTHON ?= python3
build:
	$(MAKE) -C $(ROOT) build/cuda/12_softmax build/cuda/13_rmsnorm build/cuda/14_online_attention
run: build
	$(ROOT)/build/cuda/12_softmax
	$(ROOT)/build/cuda/13_rmsnorm
	$(ROOT)/build/cuda/14_online_attention
	$(PYTHON) paged_cache.py

math:
	$(PYTHON) math_lab.py
