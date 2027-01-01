# Урок 05. Подробный учебник

[Краткое содержание](README.md) · [Практикум](PRACTICE.md) · [Вопросы](QUESTIONS.md)

## 1. Иерархия памяти
Регистры принадлежат thread; shared memory — блок, управляется программистом; global VRAM доступна устройству. L1/L2 — аппаратные кеши, их размер/политика зависят от архитектуры. Constant memory подходит когда lanes читают один адрес, texture/read-only пути важны для spatial access. Local memory в CUDA не значит «быстрая локальная»: spills могут находиться в device memory. Не выбирай память по названию, измеряй.

Coalescing: warp из 32 lanes читает contiguous FP32 =128 B логического трафика; hardware делит обращения на транзакции/сектора в зависимости от alignment/архитектуры. При stride 32 элемента адреса соседних lanes разнесены на 128B, полезных данных 128B, затрагивается гораздо больше секторов. Если условный размер сектора 32 B и адрес base выровнен, contiguous занимает четыре сектора, stride32 — 32 сектора. Эффективность 128/(32×32)=12.5% в упрощённой модели. Реальные кеши и transaction rules измеряй в Nsight.

## 2. Shared banks и transpose
Для учебной модели 32 banks, FP32 word index mod32. Массив tile[32][32], lane k читает tile[k][0]: индекс32k, bank0 для всех 32 различных адресов. Добавь один padding столбец tile[32][33]: индекс33k, bank=k mod32, конфликты исчезают для этого паттерна. Broadcast одного и того же адреса — не 32-way conflict. Это не универсальный рецепт: dtype, wide load, архитектура и warps влияют.

Математика 2D: block=T×T, grid ceil(cols/T)×ceil(rows/T). В naive чтение coalesced, запись transpose strided. tiled сначала stores s[ty][tx], barrier, затем чтение s[tx][ty] и запись с переставленными индексами блока. При T32 shared 32×33×4=4224 B на блок. На частичном tile все threads обязаны дойти до барьера. Guard записывает только существующие элементы; соответствующий read должен быть инициализирован тем thread, который его загружал. В коде 04_transpose.cu rows37,cols65 выбираются чтобы проверить и последние неполные tiles.

## 3. Occupancy и ресурсы
Максимум active warps ограничен registers, shared memory, threads/blocks per SM. Условный SM имеет 65536 регистров, блок256 threads×64 registers=16384, получается не более 4 таких блоков по этому ограничению; 4×8=32 warps. Если лимит 64 warps, это 50% occupancy, но реальные allocation granularity и другие лимиты могут уменьшить значение. Более высокая occupancy не гарантирует больший throughput: ILP, memory latency, instructions, cache hit различны. Снижение registers ради occupancy может вызвать spills. Поддерживаемые значения смотри DeviceProp/occupancy API и профилировщик.

## 4. Диагностика
Сравни transpose naive, padded, unpadded по одинаковым sizes. Для N×M FP32 transpose минимум read+write=8NM B. 1024²: 8 MiB. Если kernel 0.1ms, effective bandwidth 83.89 GB/s в десятичных единицах. Это расчёт логического трафика, не обязательно DRAM bytes. Nsight Compute: DRAM throughput, L2 hit, shared bank conflicts, occupancy, warp stalls. Nsight Systems показывает timeline. Размер tile влияет и на block limits: T32×32=1024 threads; некоторые конфигурации не допускают много таких blocks. Для production рассмотрим tile32×8 с несколькими элементами на thread, vectorized loads при выравнивании, async copy на поддерживаемом hardware.

## 5. Самостоятельная проверка
Задача: построить coalescing/stride microbench и проверять tail. Отвечать на вопрос «почему» числами из profiler, не общими словами. Избегай повторного тестирования одного кешированного маленького массива, сравни warm/cold и размеры больше L2. Проверяй boundary и корректное освобождение.

## Лабораторная по математике

Выполни `python3 math_lab.py` из этой папки. Программа проверяет вычисления на CPU; она не измеряет CUDA. Предскажи ответ на бумаге до запуска, затем измени числа и добавь проверку.

[Исходник](math_lab.py)
