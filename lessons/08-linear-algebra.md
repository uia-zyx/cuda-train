# 08 · GEMM, библиотечный baseline, Tensor Cores
[← Profiling](07-profile.md) · [Transformer →](09-transformers.md)

GEMM C[M,N]=A[M,K]B[K,N], примерно 2MNK FLOPs. Naive one-thread per element читает одни и те же операнды заново; tiling в shared повторно использует A/B. FP16/BF16 уменьшают трафик и подходят Tensor Cores; накопление часто FP32, TF32 имеет другой формат точности. SM-specific warp matrix instructions, register tiles, Tensor Cores требуют знания размеров, data layout и hardware. Для production сначала cuBLAS/cuBLASLt или CUTLASS baseline, не самописный GEMM по умолчанию.

## Практика
```bash
./build/cuda/10_gemm
./build/cuda/11_fp16
./build/cuda/15_int8
```
[10_gemm](../examples/cuda/10_gemm.cu) CPU oracle, naive, shared tile, cuBLAS. Row-major mapping Cᵀ=BᵀAᵀ для column-major cuBLAS. [11_fp16](../examples/cuda/11_fp16.cu) FP16 inputs, FP32 output/compute. Только Nsight/instruction evidence может доказать Tensor Core path. [15_int8](../examples/cuda/15_int8.cu) symmetric scalar-scale quantization — не INT8 GEMM ускорение.

**Упражнения:** M=123 K=67 N=131 проверить tails; увеличить M/K/N и сравнить GFLOPS=2MNK/(ms*1e6). Сравни FP32/FP16 при одинаковом допустимом error. Добавь FP16 non-aligned shapes и per-channel scale. Используй [CUTLASS](https://github.com/NVIDIA/cutlass) примеры и сравни с собственным kernel. 
**Gate:** сравниваешь с cuBLAS корректно, можешь объяснить layouts, FP16 range, overflow и почему naive kernel медленнее для крупных матриц.
