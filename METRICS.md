# Справочник метрик: формулы, единицы, смысл и практика

Сначала определяем границы эксперимента (hardware/model/tokenizer/revision/dtype/input/seed/cache warm or cold; queue/copy/kernel/end-to-end), затем измеряем. Слова по-английски нужны для инструментов, но смысл указан по-русски. Не подменяй реальные цифры учебными: все числа ниже — арифметические примеры.

## 1. Время и производительность

| Метрика | По-русски и единицы | Как вычислить | Пример |
|---|---|---|---|
| Latency | задержка на единицу, ms | end−start | 25→15ms = снижение40% |
| Throughput | пропускная способность, req/s или tok/s | успешные единицы / wall seconds | 300 tokens/3s=100 tok/s |
| Goodput | полезные успешные запросы/с в заданной цели SLO | count(success & latency criteria)/wall | 90 из 100 за10s соблюли SLO →9 req/s |
| Speedup | во сколько раз быстрее | old/new | 25/15=1.667× |
| p50/p95/p99 | процентили времени | nearest rank ceil(p×N), явно указать estimator | [1,2,3,4,100] p50=3,p95=100 |
| Mean / stddev | среднее и разброс | μ=Σx/N, σ=√(Σ(x−μ)²/N) для популяции | [2,4] μ3,σ1 |
| CI | доверительный интервал | повторные выборки/bootstrapping, уровень явно | не заменяет проверку систематической ошибки |
| Amdahl | предел ускорения части системы | 1/((1−p)+p/s) | p=.6,s=4→1.818× |

Для p99 нужны достаточно большие выборки, одно малое N делает tail ненадёжным. Не сравнивай CI компиляции и runtime. Warmup excludes compile/initial alloc for steady measurement; отдельно first use latency.

## 2. Аппаратные CUDA метрики

| Метрика | Смысл | Как получить / формула | Замечание |
|---|---|---|---|
| Kernel time | время ядра в stream, ms | CUDA events, synchronized | ncu replay не для end-to-end времени |
| End-to-end | от входа до завершения, ms | monotonic CPU clock + sync | queue/copy/CPU included |
| Effective BW | логическая пропускная способность, GB/s | bytes read/write / sec /1e9 | 12e6/.0001/1e9=120 GB/s; не обязательно DRAM |
| DRAM throughput | фактический обмен с VRAM | ncu device metrics | cache/reuse влияют |
| L2 hit rate | доля попаданий в L2 | ncu | interpretation по типу доступа |
| FLOP/s | операции в секунду | GEMM ~2MNK / sec | FMA принято считать за 2 |
| Arithmetic intensity | FLOP на байт | FLOP / bytes at selected level | указать logical vs DRAM |
| Roofline | верхняя граница | min(peak_FLOP/s,I×BW) | ограничение, не runtime prediction |
| Occupancy | доля активных warps | active/max warps на SM | не равно utilization и не надо всегда 100% |
| SM/utilization | активность вычислительных блоков | ncu/DCGM/nvidia-smi | способ измерения и интервал важны |
| Registers/thread | регистры на thread | ptxas/ncu | ограничивает occupancy |
| Local/spills | обращения из-за нехватки регистров | ptxas/ncu | local не равно shared |
| Bank conflicts | конкуренция shared banks | ncu counters | broadcast не конфликт разных адресов |
| Warp divergence/stalls | эффективность lanes и причины ожидания | ncu | определение counter зависит от GPU |
| PCIe/NVLink | обмен CPU↔GPU/GPU↔GPU | events/NCCL tests/topology | payload units, algbw vs busbw |
| Memory allocated/reserved | выделенное/зарезервированное | torch.cuda.memory_allocated/reserved, nvidia-smi | allocator не обязан вернуть кеш ОС |
| Peak VRAM / OOM | максимальное потребление и отказ памяти | reset peak stats, max_memory_allocated, service error | дополнительно process-level memory |
| Power/energy | ватты, джоули | telemetry integration P(t) dt | tokens/J, не по фиктивному TDP |
| Temperature/clock | температура/частота | nvidia-smi/DCGM | throttling меняет сравнение |

[Официальный CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html), [Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html), [NCCL tests metrics](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md).

## 3. Обучение и качество модели

| Метрика | Формула / смысл | Интерпретация |
|---|---|---|
| MSE | Σ(y−ŷ)²/N | квадрат ошибки регрессии |
| MAE | Σabs(y−ŷ)/N | линейная ошибка регрессии |
| Cross entropy / NLL | −mean(log p(correct token)) | только валидные target токены, не padding |
| Perplexity | exp(mean NLL) | ниже обычно лучше на том же корпусе/tokenizer; 0.693→2 |
| Accuracy | правильные / все | для классификации несбалансированных классов может обмануть |
| Precision | TP/(TP+FP) | из предсказанных положительных сколько верны |
| Recall | TP/(TP+FN) | сколько настоящих положительных найдено |
| F1 | 2PR/(P+R) | баланс precision/recall, определить macro/micro |
| Exact match | exact correct / all | заранее определить нормализацию текста и failure |
| Token F1 | overlap predicted vs target tokens | счёт именно выбранной токенизации и обработка дублей |
| Pass@k | вероятность хотя бы одного правильного из k | при n samples,c correct: несмещ. оценка 1−C(n−c,k)/C(n,k), если k≤n; код исполнять в sandbox |
| BLEU/ROUGE | совпадение n-грамм, разные направления сравнения | дополнительные метрики перевода/суммаризации, не универсальная истина |
| Preference win rate | wins/(wins+losses), ties отдельно | model/human judge, bias и контроль независимой выборки |
| Gradient norm | √Σg² | exploding / vanishing symptoms |
| Train vs val loss | расхождение кривых | overfit/underfit, corpus split и evaluation frequency |
| Learning rate | величина шага | schedule и warmup; не метрика качества сама по себе |
| Tokens/sec training | обработанные валидные tokens / sec | batch padding/accumulation/distributed accounting |
| MFU | оценка model FLOPs / theoretical peak за время | model FLOP estimator и hardware assumptions обязательны |
| Quality degradation (quant) | delta quality base vs quant | фикс. model/data/seed; storage bits не равно accuracy |

Пример F1: TP8,FP2,FN4 → precision .8, recall 2/3≈.667, F1≈.727. Zero denominators требуют заданного контракта, а не division by zero. Perplexity разных tokenizer не сравнивай напрямую без корректной нормализации.

## 4. Инференс и кластеры

### Почему среднее время не показывает, кто ждёт долго

Мы уже вычисляли задержку одного запроса. Для серверной системы обычно собирают сотни или тысячи измерений. Пусть в учебном примере пять запросов завершились с задержками 100, 120, 150, 180 и 1800 мс (миллисекунд). Среднее — сумма, делённая на количество: (100 + 120 + 150 + 180 + 1800) / 5 = 470 мс. Это число не говорит, что большинство клиентов ждало 470 мс: четверо получили результат за время до 180 мс, один ждал 1800 мс.

**Перцентиль (percentile)** — граница, помогающая описать распределение измерений. Например, p50 — 50-й перцентиль; p95 — 95-й. Для учебного расчёта используем способ ближайшего ранга (nearest rank): отсортировать задержки по возрастанию, вычислить позицию `ceil(p×N)` и взять элемент на этой позиции, нумеруя позиции от 1. `p` — доля, например 95% = 95/100 = 0.95; `N` — количество значений; `ceil` округляет число вверх до целого. У 5 значений для p50 получаем ceil(0.5×5)=3, третье значение 150. Для p95 получаем ceil(0.95×5)=5, пятое значение 1800. Из-за малой выборки p95 и p99 здесь совпадают с максимумом. Для реальных высоких перцентилей собери достаточно большую выборку, не делай вывод по пяти значениям.

![Пять задержек: среднее, p50 и p95 по правилу ближайшего ранга](docs/diagrams/clarity-serving-percentiles.svg)

```python
import math
latencies = [100, 120, 150, 180, 1800]

ordered = sorted(latencies)
n = len(ordered)
mean = sum(ordered) / n
p50 = ordered[math.ceil(0.50 * n) - 1]
p95 = ordered[math.ceil(0.95 * n) - 1]
print(mean, p50, p95)
assert (p50, p95) == (150, 1800)
```

`latencies` — исходные измерения в миллисекундах; `sorted` возвращает новый отсортированный список `ordered`. `len` считает элементы, `sum` складывает их. `math` — стандартный модуль математических функций, `math.ceil` округляет вверх. Python считает индексы с нуля, поэтому позицию 3 записывают как индекс 2; именно поэтому вычитается 1 в квадратных скобках. `0.50 * n` умножает долю на число наблюдений. `print` показывает числа, `assert` проверяет равенство пары (кортежа) ожидаемым значениям. Вывод: `470.0 150 1800`. У других методов расчёта перцентилей возможна интерполяция (вычисление промежуточного значения между соседними измерениями), поэтому явно указывай метод. Не усредняй p95 отдельных реплик: агрегируй сами наблюдения или совместимые гистограммы распределения.

### Скорость должна быть полезной для клиента

**SLO** (Service Level Objective) — измеримая цель качества сервиса. Например, «в выбранном тесте TTFT не больше 200 мс и TPOT не больше 50 мс/токен не менее чем у 95% всех попыток; ошибка считается несоблюдением цели». В реальной системе договорись о периоде измерения, доле, длинах запросов и правилах для ответов короче двух токенов. Это не универсальные цели для любой модели.

**Throughput** (пропускная способность) — число успешных завершённых запросов за фактическое общее время. **Goodput** (полезная пропускная способность) — число успешных запросов, одновременно соблюдающих выбранные требования по времени, за то же время. Термин особенно важен в LLM serving, потому что можно увеличить общий tok/s, одновременно ухудшив ожидание части пользователей. [DistServe, 2024](https://arxiv.org/abs/2401.09670) изучает обслуживание, при котором ограничения задержки обработки входа и продолжения учитываются раздельно.

Представим пять запросов за общее время 10 секунд. Четыре из них успешны, один отказал. Среди успешных A,B,C соблюли обе цели; D получил поздний первый токен (400 мс), поэтому нарушил TTFT. Получается throughput 4/10=0.4 req/s, goodput 3/10=0.3 req/s. Доля выполнивших цель среди всех попыток 3/5=60%, что меньше выбранных 95%. Если считать только успешные, получится 3/4=75% и потеряется отказ, поэтому правила надо определить заранее.

![Из пяти попыток четыре успешны, только три удовлетворяют обеим целям](docs/diagrams/clarity-serving-goodput.svg)

```python
results = [
    (100, 30, True), (120, 40, True), (170, 45, True),
    (400, 40, True), (None, None, False),
]
seconds = 10
successes = sum(1 for ttft, tpot, ok in results if ok)
good = sum(1 for ttft, tpot, ok in results
           if ok and ttft <= 200 and tpot <= 50)
print(successes / seconds, good / seconds, good / len(results))
assert good == 3
```

Каждый кортеж `results` содержит TTFT, TPOT и признак успеха `ok`: `True` — успех, `False` — ошибка. `None` означает отсутствующее измерение для отказа. `for ttft, tpot, ok in results` присваивает переменным три значения каждой строки; `sum(1 for ... if ok)` прибавляет единицу за каждый успех. `and` требует истинности всех условий; Python проверяет их слева направо, поэтому при `ok=False` сравнения с `None` не выполняются. `<=` означает «меньше или равно». `seconds` — общее время опыта, а `len(results)` — пять всех попыток. Вывод `0.4 0.3 0.6`. Это учебные числа, не нагрузочный замер GPU. Дополнительно считай общее количество выходных токенов за реальное время, квантиль задержки по классам длины и процент ошибок.

### Справочник остальных метрик после этих примеров

| Метрика | Определение / единица | Пример или ограничение |
|---|---|---|
| TTFT | конец первого токена − arrival, ms | SSE first visible chunk proxy; не точно токен |
| TPOT | средняя задержка после первого токена, (last-first)/(N-1) | при N<2 undefined; chunks могут содержать >1 token |
| ITL | межтокеновая задержка дистрибуции | p50/p95/p99 по actual token timestamps |
| E2E latency | completion−arrival | включает очередь и передачу |
| Input/output tok/s | prompt/генерированные токены за общие секунды | отдельно prefill/decode; usage missing → null, не слова |
| Request rate | завершённые requests/s и arrivals/s | отдельно successful/failed/cancelled |
| Queue wait | admission→start или arrival→admission (указать границы) | очередь не есть GPU active |
| Active concurrency | реально обрабатываемые requests | отдельно queued and admitted |
| KV bytes / cache utilization | выделенные страницы и полезные токены | capacity−free, internal waste, page size |
| Prefix cache hit rate | eligible hits / eligible requests | scoped cache/version/token ids |
| Speculative acceptance | accepted draft / proposed draft | отдельно verified output/token, overhead, speedup |
| Error/OOM rate | failed / attempted, typed reason | не исключать таймауты из denominator |
| Cancellation cleanup | released after cancel / cancellations | lease memory/output streams закрыты |
| Goodput/SLO | throughput в границах TTFT/TPOT and success | важен не рекорд total tok/s |
| Fairness | распределение latency/throughput по tenant/length | не сравнивать short/long без разбивки |
| Cost per token/request | измеренная цена/плата / количество успешных единиц | не выдумывать реальные тарифы |
| Replica utilization/queue | активность, VRAM reserve, backpressure | baseline под одинаковый workload |
| NCCL algbw/busbw | sample bytes/timing и нормализованная collective BW | не фактическая ширина каждой линии |
| Availability | доступные запросы/ожидаемые успешные, период | SLI зависит от договора |
| MTTR | среднее время восстановления | tagged incident start/end, не рекламное число |

Little's law для устойчивой системы L=λW: при 20 req/s и W=.5s средние 10 запросов в системе. Не используем это как обещание GPU concurrency; нужна фактическая очередь, память и распределение длительности. Goodput оценивает обе цели TTFT и TPOT одновременно. При 10 req/s arrival и max8 req/s service очередь растёт, без bounded admission будет отказ.

## 5. RAG и инструменты

Precision@k=количество релевантных в первых k/k; Recall@k=relevant found / all relevant (для query с известной разметкой). MRR=среднее 1/rank первого релевантного; nDCG — ранжирование с учётом позиции и graded relevance, нормированное идеальным DCG. Answer exact match/F1, groundedness/source verification по разметке; автоматический judge валидируется вручную. Citation accuracy — доля citations, реально подтверждающих claim; missing source засчитывай отдельно. Tool success = успешно выполненные разрешённые вызовы / попытки; schema validation errors, unsafe action rejected, idempotency, latency. При отсутствии разметки нельзя честно вычислить recall и groundedness.

## 6. Практика с графиками и реальными результатами

[Пример CPU вычислений метрик](lessons/08-profiling/metrics_lab.py) проверяет формулы, не имитирует GPU. На компьютере [benchmark.py](lessons/14-serving/benchmark.py) выполняет реальный SSE запрос к выбранному разрешённому runtime. Сохрани сырые latency, usage, errors, wall time, qps, GPU memory. Используй [шаблон](projects/BENCHMARK.md) и отметь отсутствующие метрики null. Нарисуй p95-vs-throughput, TTFT-vs-input tokens, TPOT-vs-active sequences, VRAM-vs-context, accuracy-vs-bits. Для связанного сравнения модели запускай одну и ту же workload и фиксируй версии.
