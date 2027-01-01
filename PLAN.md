# План: базовые 24 недели, 240–360 часов направленной практики

Продолжение до 52 недель и профессиональная матрица: [ROADMAP.md](ROADMAP.md).

Нагрузка 10–15 ч/неделя: 2–3 часа теория, 5–7 код, 2–3 измерения/отладка, 1–2 повторение. Если опыта программирования нет, увеличь первые 4 недели до 8–12 недель. Не пропускай контрольные задания. В конце каждого этапа напиши краткий отчёт с командой воспроизведения, входными данными, ошибками, ограничениями.

| Неделя | Изучить | Практика | Критерий перехода |
|---:|---|---|---|
| 1 | Терминал, Git, компилятор, драйвер/Toolkit | Локальные CPU тесты, определение GPU и Toolkit | объяснить отличие runtime/driver; собрать программу |
| 2 | Типы, ссылки, указатели, vector, RAII | 01_raii; самостоятельно написать безопасный buffer | нет утечек/UB, копирование и move объяснены |
| 3 | Алгоритмы, сложность, кеш CPU, потоки | 02_parallel, 03_layout, CPU GEMM | корректность хвостов, таблица измерений |
| 4 | Матрицы, скалярное произведение, float, Python | reference.py, тесты | вручную вычислить softmax и GEMM |
| 5 | CUDA runtime, индексы, launch, ошибки | 01_index и 02_vector | физический GPU, 8 граничных размеров |
| 6 | Grid-stride, fusion, latency vs throughput | 03_fusion | CPU oracle, сравнение времени |
| 7 | Global/shared/registers, coalescing | 04_transpose | прямоугольные матрицы, граничные блоки |
| 8 | Warp, divergence, банки, occupancy | варианты transpose с padding и без, ncu | объяснить сделку регистры ↔ occupancy |
| 9 | Reduction, атомики, синхронизация | 05_reduce и 06_histogram | uniform/skew данные, racecheck |
| 10 | Scan, compaction, CUB | 07_scan, расширение на N блоков | reference parity; no invalid access |
| 11 | Streams, pinned memory, events, CUDA graphs | 08_streams, 09_graph | показать timeline, сравнить capture vs replay |
| 12 | Profiling, roofline, sanitizer | 02–07 через nsys/ncu | доказать bottleneck, предложить один фикс |
| 13 | GEMM, tiles, register reuse | 10_gemm | сравнение cuBLAS, прямоугольные размеры |
| 14 | FP16/BF16/TF32/INT8, Tensor Cores | 11_fp16, 15_int8 | отчёт о скорости и погрешности, профиль |
| 15 | Transformer, softmax, RMSNorm, RoPE | 12_softmax, 13_rmsnorm, reference.py | стабильность больших логитов |
| 16 | Attention, prefill/decode, KV cache | 14_online_attention, paged_cache.py | сравнение CPU, доказать causal и cache parity |
| 17 | PyTorch dispatch, extension, backward, fake | custom_op.py, tiny_train.py | opcheck, сравнение градиента и stream |
| 18 | Triton indexing, masks, reduction | kernels.py | хвосты, FP32 и FP16, измерения |
| 19 | Triton GEMM, autotuning, fusion | matmul.py, sweeps | сравнение с torch/cuBLAS, без фальшивых speedups |
| 20 | Multi-GPU, PCIe/NVLink, NCCL | collectives.py | Gloo vs NCCL, аллредьюс и all-gather |
| 21 | DP/TP/PP/EP, NCCL traces, memory budget | Tensor parallel пример, 1/2 GPU | доказать parity; измерить communication |
| 22 | Serving, vLLM/SGLang, batching, TTFT, TPOT, tokens/s | scheduler.py, benchmark.py | реальные запросы, 1/2/4/8/16 клиентов, p95 |
| 23 | Capstone, OOM, отказ клиента, безопасность | проект GPU LLM Lab | воспроизводимый репозиторий, контроль версий и восстановление |
| 24 | Собеседование | timed задания, ревью, whiteboard | защита 2–3 экспериментов, 45–60 мин интервью |

**Необязательный продвинутый семестр (12–24 недели):** write a Triton/CUDA contribution; изучить аппаратные инструкции Tensor Core; воспроизвести идею FlashAttention (block online softmax, не копия всего проекта); сравнить paged KV и contiguous cache; fine-tune маленькую модель; distributed training/checkpoint/recovery. Уровень Senior требует реальных production задач, а не только прохождения курса.

## Папки по порядку

- [01-environment](lessons/01-environment/README.md)
- [02-cpp](lessons/02-cpp/README.md)
- [03-math](lessons/03-math/README.md)
- [04-cuda-runtime](lessons/04-cuda-runtime/README.md)
- [05-memory](lessons/05-memory/README.md)
- [06-primitives](lessons/06-primitives/README.md)
- [07-async](lessons/07-async/README.md)
- [08-profiling](lessons/08-profiling/README.md)
- [09-linear-algebra](lessons/09-linear-algebra/README.md)
- [10-transformers](lessons/10-transformers/README.md)
- [11-pytorch](lessons/11-pytorch/README.md)
- [12-triton](lessons/12-triton/README.md)
- [13-distributed](lessons/13-distributed/README.md)
- [14-serving](lessons/14-serving/README.md)
- [15-capstone](lessons/15-capstone/README.md)
