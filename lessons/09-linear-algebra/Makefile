.PHONY: run build math
ROOT := ../..
PYTHON ?= python3
build:
	$(MAKE) -C $(ROOT) build/cuda/10_gemm build/cuda/11_fp16 build/cuda/15_int8
run: build
	$(ROOT)/build/cuda/10_gemm
	$(ROOT)/build/cuda/11_fp16
	$(ROOT)/build/cuda/15_int8

math:
	$(PYTHON) math_lab.py
