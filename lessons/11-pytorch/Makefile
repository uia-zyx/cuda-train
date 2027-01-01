.PHONY: run build math
ROOT := ../..
PYTHON ?= python3
build:
	@echo 'No standalone compiled CUDA binaries in this lesson'
run:
	$(PYTHON) tiny_train.py --device cpu --steps 3

math:
	$(PYTHON) math_lab.py
