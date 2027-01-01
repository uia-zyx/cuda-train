# Урок 12. Подробный учебник

[Краткое содержание](README.md) · [Практикум](PRACTICE.md) · [Вопросы](QUESTIONS.md)

## 1. Triton — иной уровень абстракции
CUDA C++ описывает threads/blocks explicit, Triton program instance обычно оперирует целым block of elements. tl.program_id(0) идентификатор program, tl.arange(0,BLOCK) создаёт вектор offsets, tl.load(ptr+offsets,mask,other) читает valid lanes, tl.store с mask пишет только существующее. Компилятор подбирает layout, warps и instructions, но программист всё равно отвечает за правильную память, цели, численную стабильность и shapes. Triton не заменяет понимание CUDA и PTX. Для JIT нужен поддерживаемый Python, Triton и GPU/runtime, сверяй официальную матрицу. Некоторые конфигурации требуют Linux/WSL.

## 2. Маски и арифметика
N=513, BLOCK=256, programs=ceil(513/256)=3. Последний program имеет offsets512…767, только 512 valid. mask offsets<N защищает memory. Для sum masked values other=0, max other=−∞; выбрать 0 для max отрицательных значений меняет результат. Для softmax padded lanes должны получить −∞ перед max/exp; all-masked row требует отдельного контракта (нет валидного normalizer). tl.sum/max выполняют reduction по оси; keep_dims для broadcasting. FP16 input может превращаться в FP32 для вычислений. Если меняешь layout, учти strides; offsets = row*stride0+col*stride1.

## 3. GEMM tiling в Triton
Program обрабатывает C tile BLOCK_M×BLOCK_N. Для каждого k tile загружает A[BM,BK], B[BK,BN], tl.dot accumulates FP32. Masks по M,N,K отдельно; недействующие K inputs нулями. M=37,N=23,K=19, BM=16,BN=16,BK=16 → grid ceil(37/16)×ceil(23/16)=3×2=6 programs, K loop ceil(19/16)=2. В последнем M tile valid5 rows, N tile valid7 cols, K tile valid3. Tile choice влияет registers, shared, occupancy, arithmetic intensity; autotune ключи shape/dtype/hardware. Недостаточно проверить квадратную shape.

## 4. Разбор примеров
kernels.py: vector addition, stable softmax, RMSNorm; входы 33/513/1027 проверяют tails. tl.load masks, exp shifted and sum, norm using FP32. matmul.py: blocked fp16 dot with FP32 accumulator, сравнение torch; rectangular shapes. Прогони сначала маленькие inputs, распечатай reference. Затем torch.cuda.Event и warmup, compile time отдельно. Изучи triton.testing.do_bench, autotune configs num_warps, num_stages, grid mapping. Tune по reproducible workloads, не выбирай результат по шумному одиночному измерению; cache compiled kernels по versions/device/shape.

## 5. Когда не следует писать свой kernel
Vendor library часто лучше. TorchInductor может fuse операции; сравни eager, torch.compile и ручной. Triton подходит для memory-bound fusion, normalization, attention, specialized matmul; для novel hardware проверь поддерживаемые dtypes/instructions. Узнай software pipelining, persistent kernels, grouped GEMM, block pointers, split-K и epilogue (продвинутые). На собеседовании объясни masks, accuracy, shape specialization, register pressure, portability, fallback. Не утверждай, что Triton всегда быстрее CUDA C++; это инструмент инженера.

## Лабораторная по математике

Выполни `python3 math_lab.py` из этой папки. Программа проверяет вычисления на CPU; она не измеряет CUDA. Предскажи ответ на бумаге до запуска, затем измени числа и добавь проверку.

[Исходник](math_lab.py)
