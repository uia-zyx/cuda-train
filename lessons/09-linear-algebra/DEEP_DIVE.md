# Урок 09. Подробный учебник

[Краткое содержание](README.md) · [Практикум](PRACTICE.md) · [Вопросы](QUESTIONS.md)

## 1. Что такое GEMM
General matrix multiply обычно C=αAB+βC, A=M×K, B=K×N, output M×N. На каждый элемент C K multiply и примерно K add; принято считать 2MNK FLOPs, FMA=2 FLOPs. M=37,K=19,N=23 →2×37×19×23=32338 FLOPs (convention). Naive thread один C[i,j], читает K элементов A и B. Без reuse суммарные reads≈2MNK FP32 words, интенсивность примерно 0.25 FLOP/B при большом K. Tiling: block загружает portions A/B в shared, каждый элемент переиспользуется T раз, вычисляет C tile и накапливает partial dot в register. Barrier перед reading и после вычисления, tail guards и zero fill важны.

## 2. Математика reuse

### Посчитаем не время, а обращение к памяти

Reuse (риюз, повторное использование) — когда одно прочитанное число участвует в нескольких вычислениях. Вспомни [пример с покупателями](START_HERE.md): четыре клетки выхода, каждая требует двух произведений. Простая реализация без совместного использования выполняет 16 запросов входных чисел (4×2×2). Совместно загрузив все 8 входных чисел, блок может использовать их несколько раз. Это сравнение *логических загрузок*, а не физического трафика из памяти видеокарты: кэш тоже способен уменьшить физические чтения.

### Сколько арифметики в матрице

#### Одна клетка

В строке K=3 значения: 1×4+2×5+3×6=32. Здесь ровно три умножения и два сложения, если считать сумму без первоначального нуля. В бенчмарках GEMM используют соглашение 2K действий на клетку: каждое умножение и прибавление к накопителю. FMA (fused multiply-add, совмещённое умножение-сложение) может быть одной машинной инструкцией, но считается двумя FLOP. FLOP — одна арифметическая операция с числом с плавающей точкой, FLOP/s — операций в секунду.

#### Вся таблица

Для M=2, N=4, K=3 получается 2×2×4×3=48 FLOP по этому соглашению. Величина FLOP не измеряет время, и число инструкций необязательно равно 48. Например, если на расчёт действительно ушло 0.002 секунды, скорость равна 48/0.002=24 000 FLOP/s. Это условное число для объяснения, не замер GPU.

### Сколько байтов понадобится в идеальном случае

FP32 — число занимает 32 бита, то есть 4 байта (8 бит на байт). При β=0 (старый C не нужен) в идеальной схеме прочитаем A из M×K чисел, B из K×N, запишем C из M×N. Формула `4*(M*K + K*N + M*N)` считает минимальный логический объём при однократной загрузке входов и записи выхода.

Например M=2, K=3, N=4: 6+12+8=26 чисел, 26×4=104 байта. Отношение 48/104≈0.462 FLOP на байт называется arithmetic intensity (арифметическая интенсивность). Это ответ на вопрос: сколько вычислений приходится на один байт данных в выбранной модели. Чем больше повторно используем данные, тем выше интенсивность. Это не гарантия скорости и не результат профилирования.

```python
m, k, n = 2, 3, 4
flop = 2 * m * k * n
bytes_once = 4 * (m*k + k*n + m*n)
print(flop, bytes_once, flop / bytes_once)
assert flop == 48 and bytes_once == 104
```

`m,k,n` — размеры, `flop` — расчётное число операций, `bytes_once` — байты при однократных чтениях и записи. `and` соединяет два утверждения: оба должны быть истинными. Замени размеры на 1024. Для квадрата 1024² на каждой матрице 4×1024²=4 MiB (мебибайт, 1 MiB=1024² байт), все три — 12 MiB. Всего 2×1024³=2 147 483 648 FLOP, отношение примерно 170.667 FLOP/B.

### Почему нельзя бесконечно увеличивать тайл

Для квадрата стороны T один шаг выполняет T² клеток по T умножений-сложений, всего 2T³ FLOP условно. Входные тайлы содержат 2T² чисел FP32, то есть 8T² байт, не считая записи выхода и других расходов. Для T=2 это 16 FLOP на 32 входных байта, для T=4 — 128 на 128. Увеличение T даёт больший повтор использования, но требует больше shared memory и регистров. Позже сравним разные размеры на реальном GPU; цифры логической модели не учитывают кэш, обмены, границы и физические транзакции.

**Самопроверка:** при m=1, k=3, n=2 сколько байтов в идеальной схеме FP32? Ответ: 4×(3+6+2)=44; 12 FLOP по соглашению.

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
