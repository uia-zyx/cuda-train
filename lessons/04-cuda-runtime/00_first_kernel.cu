#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

void check(cudaError_t status, const char* action) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", action, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void add_one(int* d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        d[i] = d[i] + 1;
    }
}

int main() {
    constexpr int n = 10;
    constexpr int threads = 4;
    constexpr int blocks = (n + threads - 1) / threads;
    int h[n] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    int* d = nullptr;
    const size_t bytes = sizeof(h);

    check(cudaMalloc(reinterpret_cast<void**>(&d), bytes), "cudaMalloc");
    check(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice), "H2D");

    add_one<<<blocks, threads, 0, 0>>>(d, n);
    check(cudaGetLastError(), "kernel launch");
    check(cudaDeviceSynchronize(), "kernel execution");

    check(cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost), "D2H");
    check(cudaFree(d), "cudaFree");

    for (int i = 0; i < n; ++i) {
        std::printf("%d ", h[i]);
        if (h[i] != i + 1) {
            std::fprintf(stderr, "wrong value at index %d\n", i);
            return EXIT_FAILURE;
        }
    }
    std::printf("\n");
    return EXIT_SUCCESS;
}
