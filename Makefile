CXX ?= g++
NVCC ?= nvcc
ARCH ?= native
CXXFLAGS ?= -O2 -g -std=c++17 -Wall -Wextra -Wpedantic
NVFLAGS ?= -O3 -std=c++17 -lineinfo -arch=$(if $(filter native,$(ARCH)),native,sm_$(ARCH))
CPP := $(wildcard lessons/*/[0-9][0-9]_*.cpp)
CUDA := $(wildcard lessons/*/[0-9][0-9]_*.cu)
CPUBIN := $(addprefix build/cpu/,$(notdir $(CPP:.cpp=)))
GPUBIN := $(addprefix build/cuda/,$(notdir $(CUDA:.cu=)))
vpath %.cpp $(sort $(dir $(CPP)))
vpath %.cu $(sort $(dir $(CUDA)))

.PHONY: cpu-build cpu-test python-test cuda-build cuda-test sanitize clean
cpu-build: $(CPUBIN)
build/cpu/%: %.cpp
	@mkdir -p build/cpu
	$(CXX) $(CXXFLAGS) -pthread $< -o $@
cpu-test: cpu-build
	@set -e; for x in $(CPUBIN); do echo "=== $$x"; $$x; done
python-test:
	python3 -m unittest discover -s tests -v
	python3 scripts/check_course.py
cuda-build: $(GPUBIN)
build/cuda/%: %.cu include/lab.cuh
	@mkdir -p build/cuda
	$(NVCC) $(NVFLAGS) -Iinclude $< -lcublas -o $@
cuda-test: cuda-build
	@set -e; for x in $(GPUBIN); do echo "=== $$x"; $$x; done
sanitize: cuda-build
	compute-sanitizer --tool memcheck --error-exitcode 99 build/cuda/02_vector
	compute-sanitizer --tool memcheck --error-exitcode 99 build/cuda/04_transpose
	compute-sanitizer --tool racecheck --error-exitcode 99 build/cuda/05_reduce
clean:
	rm -rf build
