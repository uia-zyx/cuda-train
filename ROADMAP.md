# Полная дорожная карта CUDA / GPU / LLM Engineer

Цель: не привязаться к одному движку или версии CUDA, а научиться решать незнакомые вычислительные и инфраструктурные задачи. Маршрут рассчитан на 52 учебные недели (приблизительно 520–780 часов при 10–15 ч/неделю); с нуля может занять больше года. Уровень Senior/Lead требует реального промышленного опыта, а не только чтения. Продвигайся по доказательствам, не по календарю.

## Как заниматься каждую неделю

1. **Объясни** на бумаге термины и математическую формулу; реши пример вручную.
2. **Запусти** простой пример и предскажи результат. Прочитай каждую строку.
3. **Измени** минимум один parameter, придумай edge case, самостоятельно напиши тест.
4. **Измерь** корректность, latency и ресурс; если нет оборудования, отметь, что проверена лишь модель/CPU.
5. **Защити** решение устно, потом прочитай ключи. Для нового ядра — независимый CPU oracle, sanitizer и baseline библиотеки.
6. Веди журнал: команда, версия, shape/dtype, hardware, median/p95, погрешность, что сломалось, что исправил. Не копируй готовый ответ до самостоятельной попытки.

## Базовая программа — недели 1–24

| Недели | Материалы | Результат своими руками |
|---|---|---|
| 1 | [01 Среда](lessons/01-environment/README.md) | hello без IDE, терминал, Git, driver/Toolkit, units; CPU/GPU distinction |
| 2–3 | [02 C++](lessons/02-cpp/README.md) | память, указатели, RAII, move, safe Buffer, threads и CPU GEMM |
| 4 | [03 Математика](lessons/03-math/README.md) | arithmetic, матрицы, нормы, derivatives, softmax, probabilities, float |
| 5–6 | [04 CUDA](lessons/04-cuda-runtime/README.md) | indexing, SIMT, API, vector add, SAXPY/fusion, guard, errors |
| 7–8 | [05 Память](lessons/05-memory/README.md) | coalescing, banks, occupancy, transpose, profiler |
| 9–10 | [06 Примитивы](lessons/06-primitives/README.md) | reduction, scan, histogram, compaction, CUB baseline |
| 11 | [07 Асинхронность](lessons/07-async/README.md) | streams, events, pinned, graphs, overlap trace |
| 12 | [08 Профилирование](lessons/08-profiling/README.md) | Nsight, error tools, roofline, latency, throughput, A/B |
| 13–14 | [09 GEMM](lessons/09-linear-algebra/README.md) | tiled GEMM, FP16/BF16/TF32/INT8, cuBLAS and quality |
| 15–16 | [10 Transformers](lessons/10-transformers/README.md) | QKV, causal, online softmax, RMSNorm/RoPE, KV/paged cache |
| 17 | [11 PyTorch](lessons/11-pytorch/README.md) | custom op, training, gradients, dispatcher, fake, opcheck |
| 18–19 | [12 Triton](lessons/12-triton/README.md) | masks, matmul, fusion/autotune, compare libraries |
| 20–21 | [13 Distributed](lessons/13-distributed/README.md) | Gloo/NCCL collectives, TP/DP/PP/EP, resource budget |
| 22 | [14 Serving](lessons/14-serving/README.md) | actual streaming benchmark, admission, SLO, production failure |
| 23–24 | [15 Capstone](lessons/15-capstone/README.md) | 2 finished projects, review, interview, honest evidence |

Подробный [календарь](PLAN.md) разбивает первые 24 недели. Если нет опыта программирования, растяни первые четыре на 8–12 недель; не перескакивай через gate.

## Углублённая программа — недели 25–52

| Неделя | Тема | Обязательный артефакт и критерий |
|---:|---|---|
| 25 | C++ templates, value categories, exceptions, RAII, resource safety | move-only allocator/Buffer с тестами capacity, empty, overflow, ASan/UBSan |
| 26 | Linux processes, threads, virtual memory, cache, NUMA, locks/atomics | CPU memory-bandwidth/false-sharing benchmark, pinning and locality evidence |
| 27 | Compiler/linker, CMake/Ninja, ABI, Python packaging | маленькая native library, debug/release, symbol inspection; packaging без привязки к контейнерам |
| 28 | CUDA architecture, SM scheduler, PTX/SASS, fatbin, Driver API | compare two target architectures where supported; explain instructions and register/spill report |
| 29 | Linear algebra deeper: matrix factorization, orthogonality, eigen/SVD, conditioning | small NumPy/SciPy compare singular values and perturbed solves, explain condition number |
| 30 | Calculus, multivariable gradients, Jacobian, Hessian, finite differences | derive softmax Jacobian, verify analytic gradient with float64 central differences |
| 31 | Probability/statistics, distributions, sampling, confidence intervals, entropy | repeated benchmark with fixed seed, percentiles and bootstrap interval; distinguish bias/variance |
| 32 | Numerical analysis, overflow, cancellation, mixed precision, deterministic reduction | compare naive vs pairwise/Kahan on multiscale vectors; error against high-precision reference |
| 33 | CUDA warp primitives, cooperative groups, block scans, CUB/Thrust | full global scan + compaction benchmark, independent correctness and arbitrary tails |
| 34 | Memory pools, pinned/UVA/unified memory, async copy/pipeline, lifecycle | compare allocator reuse and transfer in actual GPU trace, measured end-to-end overhead |
| 35 | Tensor Cores, WMMA, PTX mma, CUTLASS/CuTe tiling | supported dtype/shape and real Tensor Core evidence; compare vendor baseline, no assumed speed |
| 36 | cuBLASLt, epilogue, batched GEMM/GEMV, sparse workloads | shape sweep and dtype/accuracy/workspace report; prove best algorithm per workload |
| 37 | Deep learning optimization: SGD, momentum, AdamW, initialization, clipping, schedulers | small model training curves, validation split, reproducible LR and seed ablation |
| 38 | PyTorch internals, autograd, dispatch keys, compiler/export, AMP | custom operator with fake/backward, gradient check, compile/eager/stream guard, error contract |
| 39 | Attention internals/IO-aware tiling, FlashAttention paper | derive online softmax and implement blocked causal attention; compare reference, memory and profile |
| 40 | GQA/MQA, RoPE scaling, long context, sparse/sliding attention, embeddings | shape/quality tests and KV capacity calculations; evaluate actual semantics, no approximation without label |
| 41 | MoE/expert routing, grouped GEMM, imbalance; quantization INT8/4-bit, KV | experiment with open model/weights, calibration, perplexity/task quality, VRAM and throughput |
| 42 | Triton advanced tuning and layouts, persistent CTAs/epilogues, compiler IR | two kernel variants and autotune validation over unseen shapes |
| 43 | Data parallel training, gradient accumulation, DDP, FSDP/ZeRO, checkpoint | reproduce same effective batch/quality, fault recovery, communication breakdown (CPU if no GPU only correctness) |
| 44 | TP/PP/EP, sequence/context parallel, collective algorithms, NCCL topology | actual multi-GPU when available; compare NCCL tests and app communication; derive memory+network model |
| 45 | Serving scheduler: paged KV, prefix cache, continuous/chunked prefill, speculative decode | build bounded scheduling simulator, verify cancellation, then actual runtime benchmark/quality |
| 46 | High-load system design: rate limit, load balance, tenant isolation, idempotency, async I/O | API with request budget, streaming and cancellation; per-user limits and error/retry semantics |
| 47 | Deployment: Linux service, container optional, K8s GPU workers, topology, readiness/drain | local deployment and manifest for controlled lab; verify readiness and graceful shutdown; CI optional |
| 48 | Metrics/traces/logs, OpenTelemetry/Prometheus, GPU utilization/VRAM, alerts | dashboard with real local metrics and reproducible controlled timeout/OOM fault; no sensitive logs |
| 49 | Benchmark methodology, load patterns, tails, regression suite, reproducible paper replication | report with raw baseline/candidate measurements and confidence estimates; accept negative results |
| 50 | Open-source code reading: NVIDIA CCCL/CUTLASS, PyTorch, Triton, runtime | trace a real operator from frontend to kernel, build from tag, local patch/change and independent review |
| 51 | Interview drills / portfolio review | 3 timed kernels without AI first, explain errors, 2 design exercises, review 2 real reproductions |
| 52 | Final defence | one independent capstone from scratch, correctness+profiling+system design, mock interview and gap list |

## Три лабораторные контрольные точки

После основ нейросетей, токенизации и PyTorch пройди [собственный маленький decoder-only Transformer](TINY_TRANSFORMER_DEPTH.md): обучи модель без чужих весов, проверь причинную маску, остановку генерации и повторяемость. Затем [дообучение и выравнивание](FINETUNING_ALIGNMENT_DEPTH.md): от масок SFT до LoRA и предпочтений на маленьких CPU-экспериментах. После профилирования, распределённых систем и GPU-кластера вернись к [инженерному практикуму для работы и собеседования](PERFORMANCE_INTERVIEW_LABS.md), реши задания сначала без ключа, затем проверь расчёт кодом.

Это контрольные точки к неделям 37–41, 45–51, а не повод перескакивать вводные уроки. 52 недели — ориентир, а не ограничение времени: при 100% прочитанных страниц, но неспособности повторить лабораторную без подсказки, возвращайся к ней.

## Матрица компетенций

| Профиль | Зачем | Как доказать |
|---|---|---|
| C++ GPU Engineer | ядра, memory safety, compiler/ISA, algorithms | 3 independent kernels, CUB/cuBLAS baseline, sanitizer, PTX/SASS evidence |
| ML Systems Engineer | PyTorch/Triton/AI runtime | own op, forward/backward, shape/dtype/stream tests, real profile |
| Inference Engineer | attention, KV, quantization, serving | tiny runnable runtime/reference, quality report, actual streaming benchmark and bounded resources |
| Distributed ML | topology, collective, sharding, training | real 2+ GPU test when available, communication model, deterministic recovery and error handling |
| Research Engineer | math, experimentation, training/evaluation | reproduce one paper idea, fixed dataset split, baselines, ablations, report uncertainty |
| Production Engineer | deployment, reliability, system design | health/readiness, metrics/traces, failures, versioning/rollback, security review |

### Ещё не готов, если…
- Не можешь без подсказки выбрать индексы/guards, написать CPU oracle и проверить хвост.
- Путаешь bytes/GB/s/FLOPs, latency/throughput, CUDA compiler/driver, queue/active.
- Не можешь вывести dot product, softmax, chain rule, norm, attention shape и KV capacity.
- Не знаешь, как найти race, OOB, shared conflict, divergence, spills, synchronous launch overhead.
- Заявляешь performance win без same workload, warmup/reps, correctness и профиля.
- Не можешь объяснить design choice, альтернативы, failure recovery и privacy.
- Никогда сам не изменял незнакомый проект, не писал tests и не делал review.

Выполняй сам, затем используй коллегу/AI как reviewer, не замену навыку. Перед каждым собеседованием перечитай [вопросы](INTERVIEW.md), реши упражнения уровня Middle/Senior в папках, проговори проект с конкретными измеренными фактами. Источники и реальные проекты: [официальный список](SOURCES.md).
