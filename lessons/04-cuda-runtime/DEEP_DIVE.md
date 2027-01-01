# Урок 04. Подробный учебник

[Краткое содержание](README.md) · [Практикум](PRACTICE.md) · [Вопросы](QUESTIONS.md)

## 1. GPU изнутри: от одной задачи к миллионам
Kernel — функция, исполняемая GPU. CPU (host) запускает grid, который состоит из blocks; block — группа threads на одном SM. Warp обычно 32 threads; инструкции выполняются по lanes с active mask. SIMT не означает, что все threads всегда достигают одной строкы одновременно: divergence, независимое планирование и барьеры важны. Блоки могут выполняться в любом порядке, нельзя передавать данные между ними только через __syncthreads. Различай thread, warp, block, SM, device. Функции __global__ запускаются с host, __device__ — device функции, __host__ — host; некоторые квалификаторы можно комбинировать.

## 2. Индексация и арифметика
Пусть N=1000, block size B=256. Нужно ceil(N/B)=floor((N+B−1)/B)=4 блока. Threads=1024, 24 лишних. Индекс i=blockIdx.x*blockDim.x+threadIdx.x. Block=2, thread=17 означает 529. Guard i<N обязателен. Для N=0 пропусти kernel, grid zero недопустим. В реальном C++ избегай overflow N+B−1, используй N/B+bool(N%B). Grid-stride: for(i=first;i<N;i+=gridDim.x*blockDim.x). При N=13, B=4, G=2 stride=8. Thread0 обрабатывает 0,8; thread5 — 5,13 (13 вне границы, пропустить). Индексы каждого класса остатка уникальны. Для больших массивов используй size_t или корректный 64-битный индекс — произведение 32-bit может переполниться ещё до присваивания.

## 3. Построчный разбор 01_index.cu
#include lab.cuh даёт Device и CUDA error checking; __global__ void index_kernel(int* y,int n) — каждый поток видит device pointer. int i=... вычисляет уникальный глобальный индекс. if(i<n)y[i]=i не даёт выйти за границу. gpu_info() выводит параметры реального GPU. for(int n:{...}) обходит хвосты, Device<int> y(n) выделяет device memory, <<<divup(n,128),128>>> задаёт grid/block, cudaGetLastError проверяет launch, y.to() копирует обратно, CPU oracle сверяет все значения. Лог PASS — корректность именно этого набора размеров.

02_vector.cu применяет grid-stride; 03_fusion.cu сравнивает два kernels и fused. Если промежуточный FP32 массив размера N, раздельный pipeline пишет и читает его =8N B дополнительного глобального трафика (логические обращения, фактические могут попасть в кеш). Fusion сокращает launches/traffic, но может увеличить регистры и ухудшить occupancy.

## 4. Runtime, ошибки и отладка
cudaMalloc выделяет VRAM; cudaMemcpy H2D/D2H копирует данные; kernel launch async, проверяй ошибку enqueue, затем execution при synchronize/copy. CUDA Runtime API управляет устройством, streams и памяти; Driver API использует explicit contexts/modules, PTX JIT, lower-level loading. Не путай указатель CPU с device pointer; UVA унифицирует адреса, не гарантирует доступность/миграцию. Unified Memory может мигрировать страницы и при нехватке VRAM давать faults. pinned memory помогает async transfer, но ресурс ограничен. После illegal access надёжно перезапусти тестовый процесс. Compute Sanitizer memcheck, racecheck, synccheck, initcheck — разные классы ошибок.

## 5. Собеседование сильного инженера
Объясни compute capability vs Toolkit, PTX (виртуальная ISA) vs SASS (машинный код), fatbin, launch overhead, warp divergence, block scheduling, memory consistency. Прочитай -Xptxas=-v (registers/spills), cuobjdump/nvdisasm только для учебного бинарника. Покажи, что программа проходит хвосты, не зависит от мощности GPU и не обещает воспроизводимый порядок блоков.

## Лабораторная по математике

Выполни `python3 math_lab.py` из этой папки. Программа проверяет вычисления на CPU; она не измеряет CUDA. Предскажи ответ на бумаге до запуска, затем измени числа и добавь проверку.

[Исходник](math_lab.py)
