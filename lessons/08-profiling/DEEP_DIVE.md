# Урок 08. Подробный учебник

[Краткое содержание](README.md) · [Практикум](PRACTICE.md) · [Вопросы](QUESTIONS.md)

## 1. Научный подход к производительности
Latency — сколько занимает один запрос; throughput — сколько единиц работы за секунду. Среднее не описывает tail. Для отсортированных 100 latencies p95 nearest-rank — элемент ceil(.95×100)=95 (позиция с 1). Для [1,2,3,4,100] p50=3, p95=100. Median устойчив к одному outlier, p99 на 5 measurements бесполезен как стабильная оценка. Повторяй достаточное число measurements, разные run, анализируй variance и систематические ошибки. Confidence intervals описывают неопределённость выборки, не гарантируют отсутствие bias. При шуме сравни чередующиеся A/B/ B/A прогоны, фиксируй seed, GPU clocks, power/thermal, versions, input, CPU and NUMA placement.

## 2. Формулы
Speedup=T_baseline/T_candidate; percentage decrease=(T_base−T_new)/T_base×100%. 10→6ms:1.667×, −40%, не «+66% latency». Throughput N/T. Если два входа и output N FP32, logical traffic 12N B. При N=10⁶,T=0.1ms:120 GB/s. FLOPs: vector add =N, SAXPY≈2N. Arithmetic intensity I=FLOPs/bytes. SAXPY 2/12≈0.167 FLOP/B. Roofline P≤min(P_peak,I×BW). При BW=600GB/s, peak20TFLOP/s ceiling≈0.1TFLOP/s, memory bound в модели. Ridge point =20e12/600e9 ≈33.3 FLOP/B. GEMM может быть compute-bound благодаря reuse; roofline оценивается по фактическому уровню памяти, не любой DRAM traffic. Amdahl: 10% времени на kernel; улучшение 2× даёт только 1/(.9+.1/2)=1.0526× whole request.

## 3. Практика Nsight
nsys profile --trace=cuda,nvtx собирает system timeline; ищи CPU gaps, H2D/D2H, sync, overlap. ncu --set basic собирает kernel metrics; может replay и изменять runtime, не измеряй end-to-end под ncu. Выбери один kernel, counters DRAM/L2 throughput, shared conflicts, SM active, warp stalls, occupancy и spills; смотри relative to peak. Compute Sanitizer memcheck — out of bounds/invalid; racecheck shared-memory hazards, synccheck barriers, initcheck uninitialized global accesses. Они медленные, не бенчмарки.

## 4. Разбор типичной истории
02_vector получает высокую logical BW при большом N, маленький N launch-bound. 04_transpose — stride vs tile. 03_fusion уменьшает логический traffic. Профилируй по уроку 08 и выполни roofline_demo.py. Тот пример использует гипотетический пик, не выдаёт реальный GPU. Сохрани сырые CSV и команды, median/p95, интервалы, все failures. GPU events для kernel; host wall включает launch и sync; измеряй одинаковые boundaries. Не выбирай лучший одиночный run и не сравнивай чужие публикации на другой видеокарте.

## 5. Отладка в production
Если p99 вырос, сначала разделить очередь и работу; correlation ID, traces, Prometheus histogram buckets, GPU memory/thermal metrics. OOM — выяснить weights, KV/cache, activations, fragmentation, concurrent batches. Проверить correctness, reproducible regression и minimal repro. Поддерживать baseline performance suite без чувствительных данных. Формулируй «на таком hardware, shape, dtype, методе» и не гарантируй масштабирование заранее.

## Лабораторная по математике

Выполни `python3 math_lab.py` из этой папки. Программа проверяет вычисления на CPU; она не измеряет CUDA. Предскажи ответ на бумаге до запуска, затем измени числа и добавь проверку.

[Исходник](math_lab.py)
