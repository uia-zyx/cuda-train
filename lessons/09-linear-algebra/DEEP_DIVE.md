# Урок 09. Подробный учебник

[Краткое содержание](README.md) · [Практикум](PRACTICE.md) · [Вопросы](QUESTIONS.md)

## 1. Что такое GEMM
General matrix multiply обычно C=αAB+βC, A=M×K, B=K×N, output M×N. На каждый элемент C K multiply и примерно K add; принято считать 2MNK FLOPs, FMA=2 FLOPs. M=37,K=19,N=23 →2×37×19×23=32338 FLOPs (convention). Naive thread один C[i,j], читает K элементов A и B. Без reuse суммарные reads≈2MNK FP32 words, интенсивность примерно 0.25 FLOP/B при большом K. Tiling: block загружает portions A/B в shared, каждый элемент переиспользуется T раз, вычисляет C tile и накапливает partial dot в register. Barrier перед reading и после вычисления, tail guards и zero fill важны.

## 2. Математика reuse
В идеальном GEMM читаем A=MK и B=KN, пишем C=MN элементов. Если M=N=K=1024, FP32 inputs/output, β=0: ~12 MiB минимального логического трафика, 2×1024³≈2.147e9 FLOPs, I≈170.67 FLOP/B. На реальном железе не все A/B прочитаются только один раз из DRAM; кеш/padding, register tiling, block shape меняют traffic. Для отдельного T×T ×T tile 2T³ FLOPs, 2T² FP32 read + output traffic — reuse растёт с T, но shared/register budget ограничивает T.

## 3. Precision и Tensor Cores
FP32 (24 значащих бита включая hidden bit), FP16 (~11), BF16 (~8), TF32 (10 fraction bits с FP32-range, аппаратный путь/режим), INT8 signed. FP16×FP16 с accumulation FP32 обычно уменьшает roundoff relative half accumulation; FP32 accumulation не восстанавливает precision потерянную при conversion. Tensor Cores — специализированные matrix instructions, доступность dtype/shape/architecture различна. Warp-level WMMA, PTX mma, CUTLASS/CuTe tiling — продвинутые пути; библиотечный cuBLAS/cuBLASLt выбирает алгоритм и workspace. Подтверди Tensor Core use profiler/SASS, не просто half dtype. Для production используем vendor baseline, сравни warmup, alignment, shapes, transposes, math modes, epilogue fusion.

INT8 symmetric q=clip(round(x/s),−127,127), s=max|x|/127 если nonzero. Для x=[−1,0,1] scale1/127, q=[−127,0,127], dequant=sq; при отсутствии clipping error≤s/2. Нулевой input special scale (например1). Per-channel scales улучшают dynamic range; asymmetric zero point и groupwise quant; weight-only INT4 не означает всё вычисление INT4. Calibration, outliers, quantization-aware training vs PTQ, compare perplexity/task quality. Пример 15_int8.cu показывает quant/dequant, не INT8 matmul.

## 4. Разбор 10_gemm, 11_fp16
Naive/shared kernels с CPU oracle, row-major input передаёт column-major cuBLAS через Cᵀ=BᵀAᵀ (переставить A/B и правильные leading dimensions). Для M=2,K=3,N=4 C row-major memory эквивалентна Cᵀ column-major 4×2. Ошибка ld рушит результат; тест прямоугольных матриц исключает скрытую ошибку квадратного случая. 11_fp16 использует half inputs и FP32 compute/output; CPU reference сравнивает FP tolerances. Работай с M=37,K=19,N=23, M=1, большие batch, tail. Анализ memory+compute ceiling.

## 5. Senior lab
Построй benchmark matrix shapes: square compute-bound, skinny decode GEMV, batched small, rectangular prefill. Измерь GFLOP/s=2MNK/(seconds×1e9), error tolerance, effective bandwidth. Сравни cuBLAS, cuBLASLt epilogue, CUTLASS examples, свой kernel. Если сторонняя библиотека быстрее, объясни. Изучи tensor layout, vector loads, split-K reduction, double buffering, persistent CTAs/async pipeline на подходящей архитектуре; не называй эксперимент production до bounds, stream, numerical tests и OOM handling.

## Лабораторная по математике

Выполни `python3 math_lab.py` из этой папки. Программа проверяет вычисления на CPU; она не измеряет CUDA. Предскажи ответ на бумаге до запуска, затем измени числа и добавь проверку.

[Исходник](math_lab.py)
