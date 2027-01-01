# Урок 07. Подробный учебник

[Краткое содержание](README.md) · [Практикум](PRACTICE.md) · [Вопросы](QUESTIONS.md)

## 1. Время, очереди и зависимости
Синхронно: CPU ждёт окончания операции, прежде чем продолжать. Асинхронно: CPU ставит команду в очередь и может продолжать работу. CUDA stream — упорядоченная последовательность GPU операций, разные streams могут выполняться одновременно, но не обязаны. Операции в одном stream упорядочены; между потоками нужна явно заданная зависимость, например cudaEventRecord / cudaStreamWaitEvent. CUDA event является отметкой в очереди; cudaEventSynchronize ждёт её. Не синхронизируй всё устройство, если достаточно event или отдельного stream. Legacy default stream может иметь более широкие implicit dependencies; per-thread default stream другая семантика.

## 2. Математика конвейера
Предположим H2D=3ms, kernel=5ms, D2H=2ms на batch. Без перекрытия 4 batches займут 4×(3+5+2)=40ms. Идеальный pipeline с независимыми engines и buffers: первый 10ms, затем по max(3,5,2)=5ms: 10+3×5=25ms. Steady state throughput 1/5ms=200 batches/s, speedup 1.6× для 4, предел 2×. Это теоретическая модель с нулевыми накладными, физический GPU может иметь общий transfer engine, ограничение PCIe, contention, зависимость. Проверяем timeline. Если input 256 MB и bandwidth 16 GB/s, baseline transfer 16ms. Pinned memory позволяет чаще реально асинхронный copy; pageable может потребовать staging/sync. Pin не отменяет доступную RAM.

## 3. CUDA Graphs и lifetime
При тысячах малых kernels host launch overhead может быть сравним с вычислением. Graph capture записывает структуру операций, instantiate создаёт executable, replay запускает. Отделяй capture/instantiate от replay; граф не ускоряет сам kernel, он сокращает submission и dispatch overhead. Pointer lifetime: при replay адреса должны оставаться валидными; меняй данные в тех же buffers или используй поддерживаемые graph update APIs. Не освобождай pinned/device buffer до окончания операций. cudaMallocAsync/cudaFreeAsync и memory pools требуют правильного stream ordering. Отладь минимальный граф прежде сложного dynamic batching.

## 4. Разбор лабораторных
08_streams.cu использует независимые buffers, два streams; следи за порядком H2D → kernel → D2H в каждом. Вторая очередь не должна читать output первой до event. Сравни pageable/pinned, 1/2 streams, маленькие/большие chunks. 09_graph.cu отделяет capture и replay; сначала CPU oracle, затем события. Не включай initial allocations в один вариант и исключай их из другого. Nsight Systems timeline: отдельно CPU runtime calls, kernels и copies. Видно перекрытие реально, а не только предположение.

## 5. Production-диагностика
Используй stream priorities осторожно: не гарантия preemption. Device contexts, multi-thread host, current stream PyTorch; связывай tensor lifetime и stream с allocator. Для latency-sensitive запросов ограничь concurrency и queue. Замер p50/p95/p99, throughput, CPU wall-clock и GPU events. Если GPU utilization низок, причины: CPU feeding, synchronization, маленькие kernels, ожидание I/O, data dependencies. Разбери single-stream timeline перед добавлением десяти новых streams.

## Лабораторная по математике

Выполни `python3 math_lab.py` из этой папки. Программа проверяет вычисления на CPU; она не измеряет CUDA. Предскажи ответ на бумаге до запуска, затем измени числа и добавь проверку.

[Исходник](math_lab.py)
