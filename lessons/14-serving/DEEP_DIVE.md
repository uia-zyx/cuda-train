# Урок 14. Подробный учебник

[Краткое содержание](README.md) · [Практикум](PRACTICE.md) · [Вопросы](QUESTIONS.md)

## 1. Сервис, а не только kernel
Путь запроса: HTTP → auth/validation → tokenize → admission queue → prefill → decode steps → detokenization → SSE/WebSocket → клиент. Worker GPU должен ограничить memory budget, in-flight tokens, max prompt, max output, очередь и deadlines. Backpressure: при overload отклонить или поставить в bounded queue, не безгранично аллоцировать. Cancel при disconnect и освобождение KV. Separate auth/tenant isolation/cache keys. Prefix cache не должен возвращать private user context другому tenant без разрешённого shared scope. Logs не должны хранить приватные prompts, tokens/secrets. Observability: latency histograms, traces, GPU mem/util, errors/OOM, queue length, active requests, token counts, model revision, healthy replicas.

## 2. Математика сервера
TTFT = first-token time − arrival (client first nonempty SSE text chunk proxy, не точный server token timestamp). TPOT ≈ (last token time−first token time)/(output tokens−1) для tokens>1; chunks могут содержать несколько tokens. Throughput aggregate output_tokens/wall_seconds, p95 nearest-rank. Например 4 завершённых запроса по 50 output tokens за 2s →100 tok/s aggregate. Individual 25 tok/s при 2s каждый; нельзя складывать TTFT с total throughput. Little's law L=λW для стабильного long-run system: λ=20 req/s,W=0.5s, в системе в среднем L=10. Queue capacity и admission не равны этим числам — tails depend on burst, service time. При arrivals 10/s и service max8/s очередь растёт примерно2/s до admission limit.

## 3. Memory budget и scheduling
7B FP16 weights минимально ≈14GB; при 24GB VRAM оставшиеся 10GB не все KV: runtime, activations, workspace, reserve, fragmentation. KV formula из урока 10. Условные 32L/8Kv/128d FP16: 128KiB/token? 2×32×8×128×2=131072 bytes/token =128KiB. 4096 tokens=512 MiB/sequence; 16 sequences=8GiB. Если memory reserve после weights/workspace 6GiB, предел 12 таких sequences в идеале, меньше с overhead. Continuous batching admits/finishes between decode steps; chunked prefill limits interference with decode; prefill/decode disaggregation separate hardware & transfer tradeoff; speculative decoding needs correctness of verifier and acceptance; quantization decreases weight/activation/KV but may harm quality/requires suitable kernels.

## 4. Реальные примеры
scheduler.py моделирует очередь ticks (not milliseconds), сравни capacity1 vs2. paged_cache.py из урока 10 показывает allocate/release, no partial mutation on OOM. benchmark.py отправляет streaming HTTP в OpenAI-compatible endpoint, concurrency bounded, captures errors and first visible text chunk, usage if server provided. Отсутствие usage → tokens/s=null, не считать words tokens. Используй localhost small model on authorized GPU, vLLM/SGLang/TensorRT-LLM/llama.cpp официальные docs; version-specific commands изменяются, проверь model card и licence. Запускать weights download только с разрешённым storage. Для reproducibility: fixed model+revision, temperature/max_tokens/input length, warmup, scenarios 1/2/4/8/16 clients, report successes/error/queued vs active and TTFT percentiles.

## 5. Production architecture и интервью
API stateless replicas vs stateful GPU workers; routing by queue/cache locality, load balancer, retry idempotent and only before streaming or client needs resumable protocol. Rate control per user, Kubernetes GPU resource requests, node labels/affinity, readiness vs liveness, graceful drain, rolling release/model version, autoscale based on queue/TTFT/VRAM, not CPU only. Metrics Prometheus, traces OpenTelemetry, dashboard Grafana, logs correlation IDs, no secrets. Artifact registry/version/rollback, model format safetensors, reproducible package. Validate quality against fixed eval (perplexity/task outputs), compare latency, memory, throughput/quality tradeoff. Plan failure injection on disposable local env: worker OOM, timeout, disconnect, unavailable GPU, dependency failures. No claims of production readiness from a toy.

## Лабораторная по математике

Выполни `python3 math_lab.py` из этой папки. Программа проверяет вычисления на CPU; она не измеряет CUDA. Предскажи ответ на бумаге до запуска, затем измени числа и добавь проверку.

[Исходник](math_lab.py)
