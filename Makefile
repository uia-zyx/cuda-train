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

# Advanced C++ labs use explicit separate translation units, not the CUDA
# examples' per-file main pattern.
.PHONY: cpu-depth-test
build/cpu/cpp_depth_lab: lessons/02-cpp/cpp_depth_lab.cpp
	@mkdir -p build/cpu
	$(CXX) $(CXXFLAGS) -pthread $< -o $@
build/cpu/cpp_depth_abi: lessons/02-cpp/cpp_depth_abi_main.cpp lessons/02-cpp/cpp_depth_api.cpp lessons/02-cpp/cpp_depth_api.hpp
	@mkdir -p build/cpu
	$(CXX) $(CXXFLAGS) lessons/02-cpp/cpp_depth_abi_main.cpp lessons/02-cpp/cpp_depth_api.cpp -o $@
cpu-depth-test: build/cpu/cpp_depth_lab build/cpu/cpp_depth_abi
	build/cpu/cpp_depth_lab
	build/cpu/cpp_depth_abi
cpu-test: cpu-depth-test

.PHONY: cuda-depth-build
build/cuda/hardware_depth_cuda: lessons/05-memory/hardware_depth_cuda.cu
	@mkdir -p build/cuda
	$(NVCC) $(NVFLAGS) $< -o $@
cuda-depth-build: build/cuda/hardware_depth_cuda
cuda-build: cuda-depth-build

# Optional advanced CUB lab. The CUDA Dev image (12.8 by default) compiles
# this target too. Keep the introductory cuda-build independent of this lab.
.PHONY: cuda-kernel-depth-build
build/cuda/gpu_kernels_depth: lessons/06-primitives/gpu_kernels_depth_cuda.cu
	@mkdir -p build/cuda
	$(NVCC) $(NVFLAGS) $< -o $@
cuda-kernel-depth-build: build/cuda/gpu_kernels_depth
