# Практикум собеседования GPU/LLM Engineer: диагноз по данным

Это не ещё одна теория. Здесь 14 независимых кейсов, которые можно решать как на техническом собеседовании и на рабочем месте. Сначала прочитайте условие, закройте решение, посчитайте и сформулируйте эксперимент. Затем запустите `python3 lessons/15-capstone/performance_interview_labs.py`: тесты проверяют арифметику и CPU-алгоритмы на маленьких синтетических данных. Команда `python3 lessons/15-capstone/performance_interview_labs.py --cpu-copy` отдельно замеряет копирование памяти CPU на вашей машине. Все таблицы GPU/LLM ниже — придуманные fixtures (входные данные задания), не результаты измерений реального GPU, LLM или сети. Для аппаратных экспериментов нужны собственный разрешённый стенд, совместимый CUDA Toolkit, драйвер и GPU. Ответ на собеседовании должен разделять измеренную величину, вывод и гипотезу.

## 01. Находим bottleneck: GPU kernel быстрый, приложение медленное

**Условие.** Синтетическая запись последовательных этапов запроса. Обрабатываем 64 MiB изображения/матрицы. CPU reference занимает 18 ms целиком. GPU-вариант:

| Этап | Длительность |
|---|---:|
| H2D (host→device, CPU RAM в GPU VRAM), 64 MiB | 8 ms |
| Kernel (вычисление) | 2 ms |
| D2H (device→host), 64 MiB | 8 ms |
| CPU orchestration | 1 ms |

Сумма только потому допустима, что этапы не перекрываются. Bottleneck — этап, ограничивающий общую производительность. Задачи: вычислите end-to-end speedup, долю передач и эффективную скорость H2D в GiB/s. Предложите два эксперимента и ожидаемое ограничение.

**Пошаговое решение.** GPU 19 ms, speedup CPU/GPU=18/19≈0.947: нет ускорения. Transfer занимает 16/19≈84.2%. 64 MiB=64/1024 GiB; 0.008 s. Эффективная пропускная способность=(64/1024)/0.008=7.8125 GiB/s. Если идеализированно ускорить только kernel в 2 раза, станет 18 ms, speedup относительно текущего GPU 19/18≈1.056. Начните не с шейдеров или Tensor Cores: (1) держите данные на GPU между операциями, копируйте наружу только конечный результат, (2) сравните pageable/pinned буферы на вашем стенде с одинаковыми размерами, повторите малые/большие размеры, измерьте end-to-end и отдельно transfers. Проверьте стоимость pinned allocation, не выделяйте бездумно всю RAM.

```python
gpu_ms=8+2+8+1
assert gpu_ms==19
assert (64/1024)/(8/1000)==7.8125
```

**Аппаратная проверка:** запустите подходящий CUDA sample bandwidthTest, если он собран, или собственный существующий copy benchmark. CUDA events внутри подходящего stream дают device timeline; wall-clock вокруг операции плюс синхронизация учитывает host overhead. Не меряйте только время постановки асинхронного cudaMemcpyAsync. Nsight Systems поможет увидеть overlap, ожидание и простои. Локальный CPU-copy из вводной команды не подтверждает PCIe throughput.

Источник: [CUDA Best Practices — data transfer](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html).

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)

## 02. Coalescing: какие байты читает один warp

**Условие.** Для учебной модели cc≥6.0 возьмём 32-byte aligned sectors. Warp из 32 lane, каждый читает float=4 bytes. Base byte address=0. Вариант A: index=lane; B: index=lane*8; C: index=lane+1. Сколько уникальных 32-байтных секторов затронуто, сколько полезных и переданных байтов?

**Решение.** A адреса 0,4,…,124; сектор = address//32; четыре сектора, 128 байт, все полезны. B: адреса 0,32,…,992; 32 сектора, 1024 байта, полезно 128, эффективность 12.5%. C: 4,8,…,128; пять секторов, 160 байт, 80%.

```python
for stride,offset in [(1,0),(8,0),(1,1)]:
    sectors={4*(lane*stride+offset)//32 for lane in range(32)}
    print(len(sectors))
# 4, 32, 5
```

Это оценка запроса одного warp без учёта повторного использования L1/L2, write policies, других warp и hardware counters. SM (streaming multiprocessor) может обслуживать много warp. Реальная DRAM traffic не обязана равняться этому числу.

**Практика:** предложите изменить итерирование по последней contiguous оси, транспонировать или подготовить layout при наличии выгоды, сравните выигрыш kernel и затраты подготовки. Для матриц проверяйте leading dimension. Сделайте профилирование Nsight Compute по global memory sectors/requests согласно версии инструмента, фиксируя одинаковую численную задачу и одну и ту же форму памяти.

Источник: [CUDA Best Practices — coalesced access](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html), [CUDA Programming Guide 13.4.3 SIMT](https://docs.nvidia.com/cuda/archive/13.4.3/cuda-programming-guide/02-basics/writing-cuda-kernels.html).

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)

## 03. Численная нестабильность: NaN при здоровых входах

**Условие.** Синтетические logits [1000,1001,1002] для softmax, вычисление exp(x)/sum(exp(x)) в Python float переполняется. Другой пример суммирования: [1e16, 1, -1e16]. Программа получает 0, а математически сумма 1. Как воспроизвести оба дефекта и исправить?

**Решение 1.** Для softmax вычитаем максимальное значение m:

```python
from math import exp
x=[1000,1001,1002]
m=max(x)
weights=[exp(v-m) for v in x]
p=[w/sum(weights) for w in weights]
assert abs(sum(p)-1)<1e-12
print(p)  # примерно 0.0900,0.2447,0.6652
```

Вероятности математически не меняются, потому что общий множитель exp(-m) сокращается. Экспоненты теперь ≤1. Обрабатывайте пустую маску/all-masked заранее: max=-inf приводит к неопределённому -inf-(-inf). Не «лечите» любые NaN заменой на ноль, пока не выяснили причину.

**Решение 2.** Limited precision (ограниченная точность) и порядок операций влияют на сумму. `(1e16+1)-1e16` теряет единицу. `math.fsum([1e16,1,-1e16])` на CPU возвращает 1 для этого примера. На GPU варианты: accumulation FP32 для низкоточных входов в пределах возможностей kernel, pairwise/compensated reduction, устойчивые softmax algorithms.

**Тест:** сравните CPU эталон до и после, finite check для всех результатов, суммы вероятностей, большие/малые значения, полностью закрытые маски и нулевую длину. Допуски абсолютной/относительной погрешности обосновывают через масштаб задачи, а не произвольное число. При параллельной редукции требовать одинаковых битов не всегда разумно, но числовая точность должна соответствовать заранее заданному пределу.

Источник: [PyTorch Numerical Accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)

## 04. CUDA illegal memory access: диагностируем на безопасном CPU fixture

**Условие.** N=1000 float элементов, blockDim=256, gridDim=4. Условный kernel считает i=blockIdx.x*blockDim.x+threadIdx.x и пишет out[i] без bounds check. Ошибка появляется при синхронизации, а строка запуска kernel не сообщает об этом сразу. Не запускайте дефектный GPU-код: найдите нарушение математически.

**Решение.** 4*256=1024 потоков. Допустимые индексы 0..999. Недопустимые 1000..1023, то есть 24. Первый неверный — block=3, thread=232; 3*256+232=1000.

```cpp
// Исправленный учебный фрагмент CUDA.
__global__ void copy_values(const float* in,float* out,std::size_t n) {
    std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) out[i]=in[i];
}
```

Проверяйте выделенный размер для обоих буферов, тип, lifetime, strides и целевые индексы. Для N=0 пропускайте запуск (grid=0 недопустим). Вычисляйте grid через n/block+(n%block!=0), не допускайте overflow индекса и превышение ограничений решётки.

**Воспроизводимый CPU тест:** перечислите ожидаемые индексы и сравните с числом обработанных элементов. Для реального проверенного CUDA примера на разрешённом устройстве проверяйте cudaGetLastError после запуска и cudaStreamSynchronize по нужному stream; асинхронность может выявить runtime fault позже. Инструмент Compute Sanitizer memcheck с line info показывает ошибочные чтения/записи; например `compute-sanitizer --tool memcheck --error-exitcode 1 ./cuda_example` для уже собранного локального учебного executable. После серьёзной device fault процесс может требовать перезапуск, не считайте дальнейшие вычисления достоверными. Локальный тест не моделирует CUDA context и не заменяет memcheck.

Источник: [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html).

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)

## 05. Latency distribution и warmup: среднее скрывает проблему

**Условие.** Холодные запросы старой версии [900,700] ms, новой [400,300] ms. Steady state (после заранее фиксированного warmup) по 20 запросов: A — 19×100 и один 900 ms; B — 18×110 и два 500 ms. Сравните mean, p50, p95 и максимум nearest-rank (nearest-rank percentile: элемент ceil(p*n) в отсортированном массиве).

**Решение.** Steady A mean=(1900+900)/20=140, p50=100, p95=100, max=900. B mean=(1980+1000)/20=149, p50=110, p95=500, max=500. B улучшает worst observed request и холодный старт, но хуже стабильного p95, медианы и среднего в fixture. На 20 запросах даже p99 по nearest-rank равен максимуму, это слишком мало для выводов о редком хвосте.

```python
from math import ceil
def percentile(values,p):
    return sorted(values)[ceil(len(values)*p)-1]
assert percentile([100]*19+[900],.95)==100
assert percentile([110]*18+[500]*2,.95)==500
```

**Рабочая проверка:** отдельно отчёт cold/warm, фиксировать warmup count до замера, randomize A/B порядок, повторить много раз одинаковым workload на том же оборудовании, записать p50/p95/p99 с количеством наблюдений. Не удалять неудобные outliers после просмотра и не прогревать только одну версию. В LLM разделить TTFT и TPOT/ITL, полную latency по классам длины. Если пользовательский SLO p95<300 ms, A проходит fixture, B нет; для cold отдельная цель. Сделайте вывод с оговоркой про малый объём.

Источник: [vLLM 0.15.0 benchmark serving](https://docs.vllm.ai/en/v0.15.0/cli/bench/serve/).

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)

## 06. Concurrency sweep: найдите точку насыщения и рост очереди

![Отдельные участки задержки](docs/diagrams/queue-latency.svg)


**Условие.** Синтетический 10-second benchmark одинаковой длины ответов, один GPU pool, increasing concurrent clients (одновременные клиенты). Все данные ниже — специально заданные числа, не аппаратный замер.

| Concurrency | completed | good (p-request TTFT≤300 ms и TPOT≤80 ms) | p95 TTFT ms |
|---:|---:|---:|---:|
| 1 | 20 | 20 | 90 |
| 4 | 65 | 64 | 140 |
| 8 | 100 | 96 | 250 |
| 16 | 110 | 60 | 600 |
| 32 | 112 | 35 | 1700 |

Throughput=completed/time, goodput=good/time (подходящие под индивидуальный SLO запросы/сек). Выберите настройку при цели p95 TTFT≤300 ms.

**Решение.** Throughput [2,6.5,10,11,11.2] req/s. Goodput [2,6.4,9.6,6,3.5]. Лучшее сочетание — concurrency=8: throughput 10, goodput 9.6; дальше график насыщается, очередь разрушает latency. У 32 throughput всего на 12% больше, чем у 8, goodput падает более чем вдвое. Не обещайте, что реальный GPU поддерживает 8: это результат конкретной таблицы.

**Практика:** open-loop (задаём arrival rate независимо от завершения) показывает накопление очереди при превышении мощности; closed-loop (фиксированное количество клиентов, каждый ждёт ответ) меняет offered load при замедлении. Не сравнивайте эти режимы как одинаковые. Фиксируйте offered, admitted, completed, rejected/timeout, latency и реальные длины токенов. Учитывайте незавершённые запросы на границе окна; plain throughput завершений может занизить/исказить картину. В реальном vLLM bench serve выбирайте version-specific параметры concurrency/request-rate, фиксируйте workload и SLO goodput.

Источник: [vLLM 0.15.0 online serving benchmark](https://docs.vllm.ai/en/v0.15.0/cli/bench/serve/).

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)

## 07. Load balancing skew: почему один worker тормозит

**Условие.** Два одинаковых worker, каждая секунда работы оценивается по synthetic cost запроса. Запросы A..F с затратами [8,1,7,1,6,1]. Round-robin распределяет A,C,E на первый, B,D,F на второй. Посчитайте load и makespan (время завершения последнего) в идеальной последовательной очереди на worker, без overhead и поступления во времени. Сравните greedy least-work routing (следующий запрос отправить туда, где накопленная стоимость меньше; ties — первая машина).

**Решение.** Round-robin: 21 и 3, makespan=21. Greedy: A→w0 (8,0), B→w1(8,1), C→w1(8,8), D→w0(9,8), E→w1(9,14), F→w0(10,14), makespan=14. Идеальная нижняя граница max(max cost,sum/2)=max(8,24/2)=12. Greedy лучше RR на данном порядке, но не гарантирует оптимум.

```python
costs=[8,1,7,1,6,1]
loads=[0,0]
for cost in costs:
    k=min(range(2),key=lambda i:loads[i])
    loads[k]+=cost
assert loads==[10,14]
```

В LLM raw token count не полностью равен work: prompt prefill и output decode имеют разные особенности, cache hit может менять оценку, длительность заранее неизвестна. Least-connections тоже не гарантирует равную нагрузку. Используйте измеренный cost estimator, обрабатывайте перегрузку и QoS, оценивайте skew по каждому worker, не только общий throughput. Инженерный ответ: не переписывать scheduler по одной таблице; A/B на replay обезличенных workload с нагрузочным временем и per-tenant fairness, проверка sticky sessions/cache.

Источник: [Google SRE — Load Balancing in the Datacenter](https://sre.google/sre-book/load-balancing-datacenter/).

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)

## 08. OOM diagnosis: веса поместились, контекст нет

**Условие.** GPU capacity 24 GiB. Весы и runtime вместе потребляют 18 GiB, activation peak 2 GiB, reserve 1 GiB. Остаётся память под KV-cache. Модель: 24 слоя, 8 KV-heads, head_dim=64, BF16=2 bytes. 8 активных запросов по 8192 токенов (prompt+output capacity). Используйте формулу self-attention KV: множитель 2 означает K и V; формула bytes/token = 2*layers*kv_heads*head_dim*element_bytes.

**Решение.** 2*24*8*64*2=49 152 B/token. 8192 токена=402 653 184 B=384 MiB. 8×384=3072 MiB=3 GiB. Остаётся ровно 3 GiB после резерва. Это пограничный идеализированный расчёт: блоки аллокатора/метаданные/временные peaks могут превысить его, поэтому обещать 8 нельзя. Девятый потребует 3.375 GiB, уже выше простого бюджета. При 6144 токенах один запрос требует 288 MiB, восемь — 2.25 GiB.

```python
kv_per_token=2*24*8*64*2
full=8*8192*kv_per_token
assert full==3*1024**3
```

**Диагноз реального OOM:** различайте CPU RSS/cgroup OOMKilled и CUDA device allocation OOM; посмотрите allocated/reserved/peak, загруженный dtype, GPU adapter, число активных vs queued и реальные lengths. Сравните фиксированное снижение context/output и concurrency, не уменьшайте reserve наугад. Варианты: совместимые KV quantization/offload, уменьшение активных запросов, модель с меньшим KV, multi-GPU по проверенному распределению. Нельзя считать все 24 GiB доступными работе или игнорировать другие процессы.

Источник: [vLLM 0.15.1 — Conserving Memory](https://docs.vllm.ai/en/v0.15.1/configuration/conserving_memory/), [GQA paper](https://arxiv.org/abs/2305.13245).

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)

## 09. Quantization accuracy против скорости: выберите по ограничениям

**Условие.** Таблица кандидатов для одинаковых 1000 задач (синтетическая). Требование: accuracy не хуже baseline более чем на 1 процентный пункт, p95 TTFT≤400 ms и память≤24 GiB.

| Вариант | верных | p95 TTFT ms | output tok/s | peak GiB |
|---|---:|---:|---:|---:|
| BF16 baseline | 920 | 430 | 84 | 28 |
| Q8 | 916 | 340 | 96 | 22 |
| Q4-A | 900 | 250 | 142 | 17 |
| Q4-B | 912 | 450 | 150 | 16 |

Выберите допустимого. Не делайте вывод «Q4 всегда быстрее».

**Решение.** Baseline accuracy=92%; порог 91%=910 верных. Q8 имеет 91.6% (падение 0.4 п.п.), 340 ms, 22 GiB — единственный допустимый. Q4-A 90% не проходит качество, Q4-B 91.2% проходит точность, но 450 ms не проходит latency. Q8 throughput speedup 96/84≈1.143 относительно baseline при заданных данных, но baseline на устройстве с 24 GiB не помещается — сравнивать его на том же железе можно только при рабочем режиме, явно описывая различия. Не выдавайте эти числа за эксперимент.

**Инженерный эксперимент:** фиксируйте revision weights/tokenizer, scheme/group size/scale, dtype накопления, engine/kernels, устройство, одинаковый workload и scoring. Проверьте качества отдельно на math/code/длинном контексте. В парном тесте разные 916 и 920 правильных не доказывают значимое ухудшение без учёта per-example disagreement и uncertainty. BF16/Q8/Q4 не говорят о наличии ускоренного kernel на конкретной архитектуре, dequantization overhead может съесть экономию памяти.

Источник: [PyTorch Numerical Accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html), [vLLM Quantization](https://docs.vllm.ai/en/v0.15.0/features/quantization/index.html).

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)

## 10. Выбор архитектуры модели: GQA, MHA и MoE без магических обещаний

**Условие.** Два совместимых hypothetical decoder: A использует 32 KV-heads (Multi-Head Attention), B использует 8 KV-heads (Grouped Query Attention, GQA), у обеих 24 слоя, head_dim=64, BF16, 4096 токенов. Несколько пользователей имеют длинный контекст, поэтому память — главный риск. Посчитайте KV и объясните: можно ли просто выставить kv_heads=8 в конфиге модели A?

**Решение.** MHA bytes/token=2*24*32*64*2=196608 B. 4096 токенов → 805306368 B=768 MiB. GQA 8 heads → 49 152 B/token → 192 MiB. В четыре раза меньше KV-cache при этих предпосылках. Это не «в четыре раза быстрее» и не гарантирует одинаковое качество. GQA объединяет группы query heads с общими K,V; архитектура checkpoint, матрицы весов, attention kernel должны соответствовать. Нельзя произвольно уменьшать количество KV heads после обучения.

Если третий вариант MoE (Mixture of Experts) имеет 40B total, 5B active, weights BF16 идеальная нижняя оценка 80 GB (decimal), а не 10 GB. Активные эксперты уменьшают часть вычислений на токен, но для доступности всех экспертов нужны weights storage, память или контролируемый offload, routing/communication. Dense smaller model может быть лучше на одном слабом GPU.

**Практика:** подбирайте требования по длине контекста, памяти, качеству, latency; сравните кандидат A/B на одном workload. Для MoE отдельно измерьте routing skew и стоимость межGPU обмена. При конфликте предложите ограничить context или выбрать совместимый меньший checkpoint, а не верить имени архитектуры.

Источник: [Ainslie et al. GQA](https://arxiv.org/abs/2305.13245), [Switch Transformers](https://jmlr.org/papers/v23/21-0998.html).

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)

## 11. Reproducing regression: сделайте диагноз, а не переписывайте всё

**Условие.** Synthetic regression: старый renderer/LLM worker median 100 ms; новый 130. Три замера одной машины/одного workload после фиксированного warmup: old [99,100,101], new [128,130,132]. Между версиями одновременно изменились tokenizer revision, batching policy и scheduling implementation. Есть результаты однофакторных replay (медианы) на pinned old environment:

| Включено | median ms |
|---|---:|
| старое всё | 100 |
| только новый tokenizer | 100 |
| только новая batching policy | 125 |
| только новый scheduler | 101 |

**Решение.** Регрессия 30%. Batching policy наиболее сильный изолированный кандидат (+25%). Но отдельные замеры не доказывают, что именно он один объясняет все 30%: взаимодействия могут быть нелинейными. Следующий replay: old+new batching+new scheduler и затем полный new с возвратом batching к old, сохранять неизменные входы и длины токенов. Воспроизвести quality/latency по срезам, сохранить raw metrics, manifest, commit, среду. Если tokenizer меняет actual input token counts, одинаковый текст не означает одинаковое число операций.

**Практическое задание:** оформите issue в своём локальном отчёте: observed vs expected, минимальная команда и fixture, окружение, гипотеза, результаты bisect или ablation, guardrails и предлагаемый patch. Например исходный regression criterion median new/old>1.10 и одинаковые correctness outputs. Выполняйте `git bisect` в отдельном локальном checkout, а не на рабочем production.

```python
from statistics import median
assert median([128,130,132])/median([99,100,101]) == 1.3
```

Порог должен быть выбран до итогового сравнения; три запуска — лишь сигнал для triage, не статистический сертификат. После исправления повторите baseline/new и негативные проверки.

Источник: [Git bisect](https://git-scm.com/docs/git-bisect), [PyTorch Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html).

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)

## 12. Capacity planning: сколько worker нужно и где предел

**Условие.** Один worker в синтетическом измерении устойчиво выполняет 5 req/s при SLO (не максимальные 9 без SLO); peak offered workload 18 req/s с таким же распределением prompt/output. Требуется пережить потерю одного worker, держать target utilization≤80% от подтверждённой SLO-capacity остальных. Один worker = 1 GPU. Два физических node по 4 GPU, другие workloads не учитываются в fixture. Посчитайте минимальный replicas и проверьте N+1, а затем отказ целого узла.

**Решение.** Safe per-worker 5*0.8=4 req/s. После потери одного нужно ceil(18/4)=5 работающих worker. Итого 6 replicas. 6 GPU помещаются на 8 свободных, но это не доказывает размещение: требования CPU/RAM, routing, model load и rollout surge отдельно. При распределении 3+3 после падения узла остаётся 3 worker ⇒ safe capacity 12 req/s, не выполняет 18. Нужен другой fault-domain plan (например больше GPU на каждом из двух независимых node или третий node с подходящим распределением), либо согласованное снижение SLO/нагрузки на отказ.

```python
from math import ceil
replicas=ceil(18/(5*.8))+1
assert replicas==6
```

**Инженерный эксперимент:** построить load curve per-worker, verify goodput и latency, получить реальную startup duration и VRAM, учесть burst, HPA delay и канареечный резерв, проверить node failure. Для запросов с разными lengths вместо одинаковой request capacity оценивать token-weighted workload и разные классы. Не считать линейный scale гарантированным: gateway, CPU и storage/network могут стать общим bottleneck.

Источник: [Google SRE — Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/), [Kubernetes 1.34 Deployment](https://v1-34.docs.kubernetes.io/docs/concepts/workloads/controllers/deployment/).

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)

## 13. Canary rollback: решение по заранее указанному gate

**Условие.** Выпуск кандидата обслуживает 5% traffic. За окно baseline 9500 запросов, 19 ошибок, canary 500 запросов, 100 ошибок. Gate: minimum 200 запросов кандидата, rollback при candidate error rate>1% или подтверждённой критической проблеме. p95 candidate TTFT 700 ms против baseline 200, SLO ≤300. Что делать и почему общий error rate недостаточен?

**Решение.** Baseline 19/9500=0.2%. Canary 100/500=20%, достаточно наблюдений по заданному gate, rollback. Общая доля 119/10000=1.19%, маскирует 20% ошибочных canary запросов. Также нарушен TTFT. Это решение по заранее утверждённому operational gate, а не вывод статистической значимости.

```python
baseline_bad,canary_bad=19,100
assert round((baseline_bad+canary_bad)/10000*100,2)==1.19
assert 100/500>.01
```

**Рабочая последовательность:** прекратить дальнейший rollout; направить новые запросы на предыдущую готовую ревизию, drain незавершённые, сохранить безопасные trace metadata, manifest и симптомы. Проверить, что старая revision соответствует модели/схеме/кэшу и достаточно capacity при нагрузке; затем подтвердить восстановление per-version success и tail latency. Если rollback не поддерживает изменённую схему, нужна заранее проверенная стратегия forward fix или обратной совместимости — не выполнять случайный undo. При 0 ошибок на 20 запросах gate minimum не выполнен, не объявлять успех. Для реальных маленьких canaries требуются независимая оценка качества и достаточно данных.

Источник: [Google SRE Workbook — Canarying Releases](https://sre.google/workbook/canarying-releases/).

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)

## 14. System design interview: спроектируйте LLM сервис и защитите решение

**Условие.** Клиентское API: потоковые текстовые ответы, tenant isolation, peak 8 req/s, класс коротких/длинных запросов, запросы должны начинать вывод ≤300 ms на p95, завершаться согласно своему классу. Синтетическая capacity одного GPU worker при таком SLO из нагрузочного отчёта 4 req/s, target utilization 75%; нужны N+1 и rolling update без недоступности. Всего 3 failure domains (узла), каждый по 2 GPU. Один worker требует 1 GPU. Предложите end-to-end design и проверьте ресурсные ограничения.

**Расчёт.** Safe capacity 4*0.75=3 req/s. Нужны ceil(8/3)=3 ready workers после потери одного worker. Разворачиваем 4 реплики: на узлах 2+1+1. Потеря node с двумя worker оставляет только 2×3=6 req/s, не хватает для заявленного 8 peak. Если нужно переживать именно node failure, 5 реплик 2+2+1 оставят минимум 3, target 9 req/s. Тогда 6-й GPU можно временно отдать rollout surge, если остальная ёмкость свободна; при падении узла и одновременном rollout гарантия не следует автоматически, режимы отказа проверяют явно.

**Архитектура для обсуждения:**

```text
клиент -> TLS/auth gateway -> admission + bounded queue -> routing
            | tenant quota                     | workload class
            +------------------------------> GPU workers
                 tokenized request -> prefill -> decode -> SSE ответ
model storage/pinned revisions -> GPU workers
metrics/traces (без prompt) -> monitoring -> HPA + operational runbook
```

SSE (Server-Sent Events) — поток событий сервер→клиент по HTTP. У клиента есть disconnect, который передаём backend как cancellation; queue учитывает deadline, token budget и overload. Cache изолирован tenant/ACL/revision; secret/user data не логируются; tool calls требуют независимой авторизации. На worker readiness после warmup, drain при SIGTERM, gateway проверяет готовность; version-based canary, rollback и SLO по классам длины.

**Проверка проекта:** задайте вопросы о пиковом и sustained workload, input/output lengths, допустимых отказах и стоимости. Объясните, где bottleneck и как измерите: queue delay, TTFT, TPOT, end-to-end latency, goodput, VRAM, errors и content quality. Составьте минимальный тест: обычная нагрузка, burst, долгий запрос, cache invalidation, отказ worker/node, отмена stream и rollback; для числовых утверждений используйте только действительные измерения. В нашем fixture ответ — 5 реплик при отказе узла и один запас для surge, но реальный cloud cost и capacity требуют согласованного sizing.

Источники: [Google SRE — Load Balancing](https://sre.google/sre-book/load-balancing-datacenter/), [Kubernetes 1.34 Deployments](https://v1-34.docs.kubernetes.io/docs/concepts/workloads/controllers/deployment/), [vLLM serving benchmark](https://docs.vllm.ai/en/v0.15.0/cli/bench/serve/).

---

При разборе любого кейса на собеседовании говорите: «Вот входная нагрузка и ограничения. Вот расчёт или результаты. Вот гипотеза об узком месте. Вот контролируемое изменение, проверка корректности и критерий успеха. Вот границы доказательства». Это навык работы, а не запоминание названий оптимизаций.

[Открыть полную лабораторную в редакторе кода](lessons/15-capstone/performance_interview_labs.py)
