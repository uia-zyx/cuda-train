.PHONY: run build math
ROOT := ../..
PYTHON ?= python3
build:
	@echo 'No standalone compiled CUDA binaries in this lesson'
run:
	torchrun --standalone --nproc-per-node=2 collectives.py --backend gloo

math:
	$(PYTHON) math_lab.py
