# Профессиональный трек CUDA Engineer / LLM Systems Engineer

Требования, на которые направлен курс: **низкоуровневая оптимизация работы с железом; инфраструктура нагрузок на кластеры и балансировки запросов; вывод новых архитектур в продуктив; глубокое обучение и LLM; глубокое знание CUDA и Python.** Это подготовка навыков, а не утверждение, что курс автоматически заменяет опыт. Опирайся на реальные проекты, независимую проверку и измерения.

## 1. Как каждое требование превращается в рабочие навыки

| Требование | Что понимать | Что уметь показать |
|---|---|---|
| Низкоуровневая оптимизация | SM/warp, память, кеш, coalescing, банки, occupancy, PTX/SASS, async, Tensor Cores | 3 CUDA kernels, correctness oracle, реальные профили Nsight и сравнение cuBLAS/CUB |
| Инфраструктура нагрузок | CPU/GPU/memory/network budgets, GPU topology, NCCL, DP/TP/PP/EP | real workload benchmark, topology/transfers, расчёт capacity, повторяемый distributed test |
| Балансировка запросов | admission, token/KV budgets, queue fairness, continuous batching, backpressure, routing | работающий scheduler simulator + живой LLM endpoint, latency/throughput/SLO/errors/cancel |
| Вывод архитектуры в продуктив | checkpoint/config/weight shapes, tokenizer, norm, attention, cache, precision, backend fallback, rollout | свой небольшой adapter, сравнение logits/cached decode, versioning, staging/canary/rollback |
| Глубокое обучение | линейная алгебра, backprop, optimization, loss, tokenization, data split, AMP, LoRA/DPO, quality | маленькое реальное обучение, loss curve, независимый eval, custom op forward/backward |
| CUDA и Python | C++ lifetime, memory/error safety, API, compiler, runtime, PyTorch dispatcher, vectorized Python, profiling | самостоятельные задачи с хвостами, tests, readable code, reproduction instructions |

[Полная дорожная карта](ROADMAP.md) · [Информатика](CS_FOUNDATIONS.md) · [Языковые модели](LLM_ENGINEERING.md) · [Справочник метрик](METRICS.md).

## 2. Проект A — Kernel Lab (низкий уровень)

**Материалы:** уроки [CUDA](lessons/04-cuda-runtime/README.md), [память](lessons/05-memory/README.md), [примитивы](lessons/06-primitives/README.md), [асинхронность](lessons/07-async/README.md), [GEMM](lessons/09-linear-algebra/README.md).

1. С нуля напиши vector add/SAXPY, reduction, transpose, tiled GEMM. Каждый принимает shape/dtype, включая пустой вход и хвосты; проверяет CUDA error и device/current stream. Сравни с CPU oracle.
2. Разбери naive/optimized: vector fusion, shared memory tiled transpose (banks), register reuse, reductions (warp/block/device scope), scans/atomics and skew. Замерь logical vs DRAM traffic. Докажи, что новая версия корректна.
3. Освой Nsight Systems (CPU timeline, launch gaps, transfer, sync) и Nsight Compute (DRAM/L2, shared bank conflicts, occupancy, register/spill, warp stalls). Compute Sanitizer memcheck/racecheck/synccheck. Умей сделать минимальный воспроизводимый пример OOB.
4. На поддерживаемой GPU проверь PTX/SASS, CUDA compiler flags, ptxas регистры, Tensor Core paths FP16/BF16/TF32/FP8/INT8 только если доступны на данном hardware. Вендорные возможности и dtype/shape различаются.
5. Сравни cuBLAS/cuBLASLt/CUTLASS и CUB; shape sweep square/rectangular/skinny, cold and steady states. Отдельно kernel time and total request. Если сильная библиотека быстрее, это нормальный результат: объясни.

### Acceptance
- CPU reference & randomized tails, errors/empty/NaN contract, sanitizer.
- Reproducible benchmark (GPU model, C++/Toolkit/driver, dtype, shape, reps, warmup, raw CSV, median/p95).
- Теоретическая нижняя граница/roofline, счётчики и обоснованный выбор оптимизации.
- Нет требований «быстрее всех» без доказательств, нет выдуманных замеров.
- Напиши README с командами запуска из локальной среды или Docker Dev. Защити вывод за 15 минут.

## 3. Проект B — управление нагрузкой кластера

### Полная архитектура

Gateway принимает auth+API, проверяет input/max tokens, request_id/idempotency. Admission controller проверяет модель, контекст, бюджет VRAM и queue slots. Router выбирает здоровую replica по estimated workload/queue, token memory capacity, compatible model revision and cache locality (с соблюдением tenant isolation). Worker содержит tokenizer, scheduler, GPU engine, page allocator, streaming output. Observability: queue wait, p95 TTFT/TPOT, tok/s, requests/s, goodput, memory, OOM, errors, traces. Не использовать CPU utilization как единственный сигнал масштабирования GPU. 
   
![Сервис LLM](docs/diagrams/14-serving.svg)

### Математика и инженерные алгоритмы

- KV bytes = 2×L×Hkv×d×tokens×bytes. Для 32L,8heads,128d,FP16: 128KiB/token. 4096 token context =512MiB/seq. 16 sequences=8GiB. Условные 6GiB после weights+workspace допускают максимум12 таких sequences до overhead. Dynamic context reserve учитывает prompt+max generation или продуманную политику per-step admission.
- Если arrivals 20 req/s и средняя latency .5s, Little's law даёт mean 10 in-system при steady state. Это не число active GPU; часть может ждать. Если service10/s, arrivals20/s, queue растёт, ограничь.
- Round-robin распределяет число запросов, а не их длину. Least outstanding выбирает по количеству активных; weighted token work — по оценке pending tokens / worker processing rate. Capacity guard имеет приоритет; cache affinity снижает повторный prefill, но нельзя пересиливать overload/tenant isolation. Проверяй starvation и fairness short/long.
- Continuous batching: admit/finish между tokens; prefill can be chunked, decode critical. Prefill/decode disaggregation требует KV transfer и отдельного scaling; измерь goodput within both TTFT and TPOT goals.
- SLO пример (исключительно учебное условие): TTFT p95≤400ms, TPOT p95≤60ms, failed<=1%; тестируй на конкретной модели/кластере, не обещай эти цифры.
- DP для независимых реплик, TP для модели, не помещающейся на одном GPU; PP/chunk pipeline, EP для MoE; FSDP/ZeRO для обучения. При ring allreduce send per rank≈2(p−1)S/p. На 4 ranks for 256MB ~384MB transfer; измерь NCCL tests algorithm & bus bandwidth, topology/NUMA.
- В Kubernetes GPU device plugin resources и node placement, health/readiness, graceful drain, rolling/canary, multiple workers, scale using queue tokens and TTFT, resource quotas. [Официальная русская документация](https://kubernetes.io/ru/docs/concepts/). Не запускай production cluster ради обучения: disposable local namespace/authorized machines only.

### Практика, которую можно сделать прямо сейчас

1. [cluster_lab.py](lessons/14-serving/cluster_lab.py) — CPU model 2 workers, different rates/capacities, FIFO admission reservations, cancellation, round-robin vs token-aware route, invariants. Единицы ticks, не ms. Измени rate/requests и объясни ухудшение некоторых запросов.
2. [scheduler.py](lessons/14-serving/scheduler.py) и [paged_cache.py](lessons/10-transformers/paged_cache.py) — allocation/free/cancel, очередь.
3. [collectives.py](lessons/13-distributed/collectives.py) Gloo CPU correctness, NCCL actual 2+ GPU если доступны.
4. [benchmark.py](lessons/14-serving/benchmark.py) живой OpenAI-compatible runtime на localhost, fixed prompts, 1/2/4/8/16 clients, warmup, collect p50/p95/TTFT/usage/tokens/live errors. Сравни serving frameworks на одном hardware и workload; не путай simulated ticks with real latency.
5. Fault injection локально: worker становится unhealthy, request timeout, disconnect, memory budget exhaustion, invalid input, saturation; никаких безграничных повторов/выделений. Проверь release reservations и bounded queue.

### Acceptance
No hidden OOM, invalid/cancel requests release reservations, route only compatible healthy worker, no private prompts in metrics, real load test with successes/failures & actual queued/active counts. Отчёт о масштабировании: 1/2 GPU при наличии оборудования, обязательно отдельно hardware limit, communication overhead, fallback/scaling. Никаких обещаний про большой production cluster без фактического тестирования.

## 4. Проект C — новая архитектура модели в продуктив

### Что значит вывести архитектуру в эксплуатацию

Это не «включить новый checkpoint». Нужно реализовать вычислительный контракт новой модели и убедиться, что он верен и работает под нагрузкой.

1. **Исследование:** model card, weights licence, config (hidden size, num layers, head_dim, Hq/Hkv, norm, rotary base/scaling, sliding window, MoE expert count/top-k, vocabulary, max context), supported dtype, tokenizer/special tokens/chat template. Проверить конкретную ревизию и expected tensors; никаких неизвестных удалённых исполняемых кодов без review.
2. **Контракт:** таблица shapes и names весов, row/column sharding, attention mask causal/padding, position ids, cache format/page strides, EOS behavior, numerical error. Выбрать supported operations и fallback для неизвестных.
3. **Reference implementation:** tiny forward на CPU/PyTorch, compare per-layer outputs against авторскую reference. Не пытаться сразу писать optimized GPU. Cached decode parity with full causal; same logits, same position order; compare distributions, not just generated text (random sampling may differ).
4. **Интеграция GPU:** operator registration/schema, device/current stream, contiguous/strides, kernels, PyTorch/Triton/CUDA/CUTLASS/cuBLAS baseline. Tails, unsupported dtype, memory budget, model config validation, malformed checkpoint errors.
5. **Метрическая проверка:** perplexity/exact tasks on same tokenizer/test corpus, FP tolerances, tok/s/TTFT/TPOT/p95, VRAM and OOM, actual 1/2/4/8 clients. Compare quantization quality; separate precision differences from wrong positions/masks.
6. **Staging:** load checkpoint safe revision/hash/licence, scoped private request data, test rollback/health/state. Separate cache by model revision, tokenizer, config, precision and scope. Подготовить reproducible artefacts, release notes, guarded rollout.
7. **Canary:** отправить ограниченную долю разрешённой нагрузки новой версии, сравнить SLO, quality on offline test and controlled online metrics; abort/rollback при расхождении. Смена модели не сохраняет автоматически KV старой версии. Drain active requests before unloading old weights.
8. **Поддержка:** monitor regressions, collect minimal reproduction and revert unsafe candidate; документировать limitations and incident timeline.

### Учебный адаптер GQA

[model_adapter_lab.py](lessons/15-capstone/model_adapter_lab.py) реализует небольшой структурный контракт attention с группировкой query heads на KV heads. Входы — детерминированные выдуманные числа, не pretrained model. Assert Hq divisible by Hkv, deterministic shape, cached step parity full causal, actual probabilities. Добавь RoPE и RMSNorm независимо, сравни с PyTorch. Затем выбери поддерживаемый открытый малый checkpoint с documented config, выполни per-layer reference and actual runtime; CPU synthetic тест не заменяет GPU model equivalence.

### Рубрика готовности (не официальный критерий работодателя)
- Correctness 30: shapes, numerical reference, causal/cache, errors, edge cases, no leaks.
- Hardware & math 20: profile, memory/token budget, correct gradients and performance metrics.
- Measurement 20: raw repeatable workloads, true physical GPU evidence, measurement limitations.
- System design 15: workload routing, overload, cancellation, lifecycle, canary/rollback.
- Code/review 10: clear ownership, contracts, style, tests.
- Communication 5: объяснить простыми словами и показывать факты.

Не указывай чужой performance как свой; сравнивай цифры только на одинаковых settings. Не называй staged example продуктивной системой. Отработай [самопроверку](INTERVIEW.md) и [Capstone](lessons/15-capstone/README.md).
