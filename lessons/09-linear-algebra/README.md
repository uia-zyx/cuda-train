# Урок 09 · GEMM, библиотечный baseline, Tensor Cores

**Начни здесь:** [объяснение простыми словами](START_HERE.md). Не пропускай вводный этап.

[← Profiling](../08-profiling/README.md) · [Transformer →](../10-transformers/README.md)


**Полный урок:** [подробное объяснение и математика](DEEP_DIVE.md) · [математический пример](math_lab.py) · [вопросы собеседования](QUESTIONS.md) · [ответы](ANSWERS.md).

[Наглядные схемы](VISUAL.md) · [Термины по-русски](TERMS.md) · [Подробный разбор исходников](CODE_GUIDE.md) · [Практика и самопроверка](PRACTICE.md) · [Общий маршрут](../../PLAN.md)

Команды в теории запускай из корня репозитория. Чтобы запускать только этот урок из его папки, используй `make run`.

GEMM C[M,N]=A[M,K]B[K,N], примерно 2MNK FLOPs. Naive one-thread per element читает одни и те же операнды заново; tiling в shared повторно использует A/B. FP16/BF16 уменьшают трафик и подходят Tensor Cores; накопление часто FP32, TF32 имеет другой формат точности. SM-specific warp matrix instructions, register tiles, Tensor Cores требуют знания размеров, data layout и hardware. Для production сначала cuBLAS/cuBLASLt или CUTLASS baseline, не самописный GEMM по умолчанию.

## Практика
```bash
./build/cuda/10_gemm
./build/cuda/11_fp16
./build/cuda/15_int8
```
[10_gemm](10_gemm.cu) CPU oracle, naive, shared tile, cuBLAS. Row-major mapping Cᵀ=BᵀAᵀ для column-major cuBLAS. [11_fp16](11_fp16.cu) FP16 inputs, FP32 output/compute. Только Nsight/instruction evidence может доказать Tensor Core path. [15_int8](15_int8.cu) symmetric scalar-scale quantization — не INT8 GEMM ускорение.

**Упражнения:** M=123 K=67 N=131 проверить tails; увеличить M/K/N и сравнить GFLOPS=2MNK/(ms*1e6). Сравни FP32/FP16 при одинаковом допустимом error. Добавь FP16 non-aligned shapes и per-channel scale. Используй [CUTLASS](https://github.com/NVIDIA/cutlass) примеры и сравни с собственным kernel. 
**Gate:** сравниваешь с cuBLAS корректно, можешь объяснить layouts, FP16 range, overflow и почему naive kernel медленнее для крупных матриц.

## Углубление

[Квантизация и современные форматы](../../QUANTIZATION.md)
