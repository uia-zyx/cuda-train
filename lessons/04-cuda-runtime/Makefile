.PHONY: run build math
ROOT := ../..
PYTHON ?= python3
build:
	$(MAKE) -C $(ROOT) build/cuda/00_first_kernel build/cuda/01_index build/cuda/02_vector build/cuda/03_fusion
run: build
	$(ROOT)/build/cuda/00_first_kernel
	$(ROOT)/build/cuda/01_index
	$(ROOT)/build/cuda/02_vector
	$(ROOT)/build/cuda/03_fusion

math:
	$(PYTHON) math_lab.py
