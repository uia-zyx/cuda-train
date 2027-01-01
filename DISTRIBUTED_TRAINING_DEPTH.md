# Распределённое обучение и память: 14 инженерных уроков

Продолжение уроков по CUDA, нейросетям и базовым коллективным операциям. Здесь уже обучаем модель, а не только выполняем готовую LLM: важно доказать, что несколько процессов вычисляют правильный **общий градиент**, обновляют одну и ту же логическую модель, укладываются в память и восстанавливаются после сбоя. Опорная версия документации — PyTorch 2.10 (соответствует LLM Dev курса), NCCL 2.27.5 как версия NCCL, поставляемая указанным CUDA PyTorch, и отдельно обозначенные Megatron Core/DeepSpeed. Перед применением команд проверяйте фактические версии и device capability. Числа производительности ниже — условные расчёты; они не являются замерами A40, RTX 4060 или кластера. [distributed_training_depth_lab.py](lessons/13-distributed/distributed_training_depth_lab.py) — исполняемая CPU-лаборатория (Python standard library, без GPU и torch); дополнительно она предоставляет отдельный режим настоящего DDP smoke через PyTorch/Gloo на CPU либо NCCL на CUDA, только при наличии соответствующего окружения. Не путать успешный CPU результат с аппаратной проверкой. Дополнительно `python lessons/13-distributed/distributed_training_depth_lab.py --torch-local` выполняет настоящую CPU autograd проверку с PyTorch. В ходе подготовки курса официальная CPU wheel PyTorch 2.10.0+cpu была установлена в отдельное окружение: PASS для weighted-gradient reference и совпадения output/input-grad/parameter-grad при activation checkpointing с dropout и фиксированным seed. Gloo multi-process smoke не завершился в данной изолированной среде: стандартный rendezvous через hostname получил `Network is unreachable`, а один повтор с loopback остановился на инициализации ProcessGroupGloo (`Operation not permitted`). Не представляем это как пройденный коллективный тест. На своей машине с разрешённым loopback/IPC используйте приведённые команды; NCCL и физические GPU не запускались.

## 01. Карта ranks и групп: какие GPU учат разные данные, а какие одну модель

**Идея.** Rank (ранг) — уникальный номер процесса в группе, world size (размер мира) — число процессов. Local rank — номер процесса на конкретной машине, используется для выбора локально видимой GPU. Process group (группа процессов) — точный набор участников согласованной коллективной операции. Backend — библиотека передачи: Gloo для CPU smoke, NCCL для NVIDIA GPU. Если процессов больше GPU, это не означает автоматически корректное распределение работы. Программа должна связать каждый GPU rank с собственной GPU через `LOCAL_RANK`, с учётом `CUDA_VISIBLE_DEVICES` (локально видимые GPU перенумеровываются).

В распределённом обучении роли GPU различаются: DP (data parallel, параллельность по данным) — независимые порции обучающих примеров; TP (tensor parallel, параллельность по тензорам) — части вычисления одного слоя; PP (pipeline parallel, разбиение модели по стадиям) — группы слоёв; CP (context parallel, параллельность по длине контекста) — разные позиции одной последовательности. Условная сетка из 16 rank с `DP=2, PP=2, CP=2, TP=2` имеет 16 процессов. Только две DP-реплики обрабатывают разные целые обучающие батчи; внутри реплики остальные оси совместно считают одну логическую модель. Не умножайте effective batch (эффективный пакет примеров) на 16.

Пример row-major (последняя координата меняется быстрее): `rank = (((dp*2 + pp)*2 + cp)*2 + tp)`; rank13 = `(dp=1,pp=1,cp=0,tp=1)`. DP-group состоит из ranks с одинаковыми pp,cp,tp и различными dp. В данном случае rank13 и rank5 — DP peers, тогда как TP group — rank12 и rank13. Это **учебная** разметка, а не гарантированный порядок групп Megatron. Сопоставление на реальном кластере делается через DeviceMesh/группы библиотеки, проверяется топологией.

```python
from itertools import product
mesh = list(product(range(2),repeat=4))
assert mesh[13] == (1,1,0,1)
assert [i for i,x in enumerate(mesh) if x[1:]==mesh[13][1:]] == [5,13]
```

**Launch (запуск)**: для локального CPU примера `torchrun --standalone --nproc-per-node=2 lessons/13-distributed/distributed_training_depth_lab.py --torch-ddp --backend gloo`; для двух разрешённых и свободных GPU — `CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 lessons/13-distributed/distributed_training_depth_lab.py --torch-ddp --backend nccl`. Уточнить версию `python -c 'import torch; print(torch.__version__, torch.version.cuda)'`, `nvidia-smi -L` на GPU узле. У каждого процесса должен пройти `init_process_group` с ограниченным timeout, а при штатном завершении группы надо уничтожить. Не запускайте multi-node через общий случайный rendezvous endpoint: это договорённое место сбора rank конкретного job (задания). Уникальный job ID, порт и закрытая сеть исключают перепутанные группы. При необходимости нескольких машин launch manager должен управлять запуском и прекращением всех процессов.

Источник: [PyTorch 2.10 torchrun](https://docs.pytorch.org/docs/2.10/elastic/run.html), [Megatron Core 0.15 parallelism](https://docs.nvidia.com/megatron-core/developer-guide/0.15.0/user-guide/parallelism-guide.html), [PyTorch DDP](https://docs.pytorch.org/docs/2.10/generated/torch.nn.parallel.DistributedDataParallel.html).

**Вопрос:** Если `DP=2, TP=2, PP=2, CP=2`, сколько независимых копий обучающего батча видит модель?
**Ответ:** Две по оси DP. Остальные оси разделяют вычисления внутри одной DP-реплики, а не добавляют новые независимые примеры.

## 02. DDP: правильная математика глобального градиента при разных длинах batch

**Идея.** Loss (функция потерь) измеряет ошибку модели; gradient (градиент) — производная loss по весам, по которой optimizer обновляет параметры. DDP (DistributedDataParallel, распределённые копии модели) обычно усредняет градиенты между DP ranks. Если каждый rank вычисляет среднюю потерю на одинаковом количестве примеров, среднее его градиентов равно градиенту общего loss. Но LLM с padding, variable sequence length (переменной длиной) и маской labels имеет разное число **валидных токенов** на rank. Среднее средних неправильно взвешивает каждый token.

Учебный пример: rank0 имеет 2 валидных токена с суммой градиентов 6 (среднее 3), rank1 — 6 токенов с суммой 6 (среднее 1). DDP по rank means выдаст `(3+1)/2=2`; правильная глобальная средняя `(6+6)/(2+6)=1.5`. Если локальный loss берётся SUM (сумма по токенам), а глобальный count N=8 известен через `all_reduce(SUM)` по DP группе, каждому rank задаём `local_loss = sum_local_loss*DP/N`. DDP делит общие gradients на DP, итог — сумма по всем токенам / N. В примере `6*2/8=1.5` на каждом rank, среднее также 1.5. Условие: обычное averaging DDP без пользовательского communication hook, без join/wsize изменения; при других настройках выясните реальное деление. Для гибридного TP/PP/CP обучения DP group не всегда равна всему world: считать counts нужно по уникальным токенам/репликам без двойного учёта TP ranks. В нашем lab все ranks — DP.

Проверки model: простейшая линейная модель `y_pred=w*x`, loss `(w*x-y)^2/2`, gradient по w=`(w*x-y)*x`. Берём `x=1,w=0`, цели `[-3,-3]` на rank0 и `[-1,-1,-1,-1,-1,-1]` на rank1. Суммы 6 и 6. При SGD, шаге 0.1, правильный w_new=-0.15. Ошибочный mean-of-means даёт -0.2. CPU oracle напрямую вычисляет всю последовательность. В опциональном `--torch-ddp` smoke именно эти градиенты проверяются при DDP/Gloo или NCCL (на реальных устройствах при наличии); важное преимущество — измеряем корректность update, а не только факт «код запускается».

```python
sums,counts=[6,6],[2,6]
naive=sum(a/b for a,b in zip(sums,counts))/2
correct=sum(sums)/sum(counts)
assert naive==2 and correct==1.5
assert abs((-0.1*correct)-(-0.15))<1e-12
```

Если global count=0 (все токены masked), единообразно пропускаем update на всех ranks; нельзя делить на 0 или завершать один процесс посреди коллективов. В `torch.nn.CrossEntropyLoss(ignore_index=..., reduction='sum')` при masked tokens нужно правильно считать denominator; при class weights denominator уже зависит от weight policy, проверьте loss definition. Слава «ускорения» при другой величине gradient ничего не доказывает: сравнение качества перестаёт быть тем же экспериментом.

Источник: [PyTorch 2.10 DDP, gradient averaging note](https://docs.pytorch.org/docs/2.10/generated/torch.nn.parallel.DistributedDataParallel.html).

**Вопрос:** Для 2 rank с суммами градиентов 6 и 6 при 2 и 6 токенах, почему ответ 2 ошибочен?
**Ответ:** Он усредняет локальные средние с одинаковым весом rank, а каждый токен должен иметь вес 1/8; правильный gradient равен 12/8=1.5.

## 03. Gradient accumulation, `no_sync` и bucket reducer: перестраиваем расписание обменов

**Идея.** Microbatch (микропакет) — порция данных, проходящая отдельные forward (прямое вычисление) и backward (обратное вычисление градиента). Gradient accumulation (накопление градиента) суммирует результаты нескольких microbatch перед optimizer step, позволяя использовать меньший размер активаций. Global batch = `microbatch_size × accumulation_steps × DP_degree` для одинаковых независимых примеров; TP/CP/PP не умножают число примеров. Например local microbatch=2, K=8, D=4 →64 примера на update. При одинаковых размерах loss mean каждого microbatch делится на K. Если количество незамаскированных токенов неодинаково, нормировка нужна по всем валидным токенам accumulation window и DP ranks (см. урок 02), иначе маленькие microbatch получают избыточный вклад.

В обычном DDP каждый backward может синхронизировать градиенты. Используем `with ddp.no_sync():` для первых K−1 **forward и backward**, последнюю пару выполняем вне контекста. По документации PyTorch 2.10 именно forward обязан быть внутри `no_sync`, иначе synchronization может сохраниться. В конце K делаем optimizer step и `zero_grad(set_to_none=True)`, не очищаем градиенты между микропакетами. Если используется automatic mixed precision со scaler, обновление scaler тоже привязано к полному accumulation window.

```python
# Фрагмент DDP PyTorch при уже инициализированных ddp, optimizer и loss_fn.
# Только равные по эффективному count микропакеты.
from contextlib import nullcontext
optimizer.zero_grad(set_to_none=True)
for i,(x,y) in enumerate(microbatches):
    use_ctx = ddp.no_sync() if i+1 < len(microbatches) else nullcontext()
    with use_ctx:
        loss = loss_fn(ddp(x), y) / len(microbatches)
        loss.backward()
optimizer.step()
```

DDP reducer (координатор градиентов) объединяет параметры в buckets (пакеты для collective). Как только градиенты bucket готовы, может начать обмен параллельно вычислению остальных слоёв. `bucket_cap_mb` меняет гранулярность: очень маленькие buckets дают много launch/latency; очень большие позже становятся ready и уменьшают overlap (перекрытие). Условные 128 MiB grads, bucket 32 MiB → минимум 4 группы, 8 MiB → минимум 16; точное число и порядок зависят от реализации и параметров. В `gradient_as_bucket_view=True` gradients становятся views (представлением того же storage) после первой итерации; не предполагайте, что они независимы, например `detach_()` не подходит к bucket view. `find_unused_parameters=True` обнаруживает неиспользованные ветви и добавляет graph traversal; `static_graph=True` допустим только при стабильном составе использованных/неиспользованных параметров и графе. Нельзя включать его вслепую у MoE/conditional layers. При пользовательском `register_comm_hook` PyTorch не всегда предварительно делит values на world size; возвращаемый bucket должен иметь задуманный scale.

**Практика:** compare `K=1,8` при одном effective batch, измерьте step time, number all-reduce calls и peak memory (gradient buffer не исчезает). Проверьте final update с одним большим CPU batch. На 2 GPU посмотрите `torch.profiler`/Nsight, готовность первых buckets и collective tail. Не обещайте отсутствие обмена вообще: buffers, другие parallel groups, count reduction и model internals могут продолжать communication. Источник: [DDP 2.10 no_sync, bucket, comm hooks](https://docs.pytorch.org/docs/2.10/generated/torch.nn.parallel.DistributedDataParallel.html), [PyTorch DDP design note](https://docs.pytorch.org/docs/2.10/notes/ddp.html).

**Вопрос:** Почему `with ddp.no_sync(): loss.backward()` без помещения соответствующего forward внутрь блока недостаточно?
**Ответ:** Документированный протокол требует, чтобы forward тоже происходил в контексте; иначе DDP может выполнить синхронизацию, несмотря на обёрнутый backward.

## 04. AdamW и mixed precision: считаем optimizer state, а не только вес модели

**Идея.** AdamW — оптимизатор, использующий сглаженные первые и вторые моменты градиента плюс отдельно применённое затухание весов (decoupled weight decay). Для скалярного шага g, `m_t=β1*m_prev+(1−β1)*g`, `v_t=β2*v_prev+(1−β2)*g²`; корректируем bias (начальное смещение) `m_hat=m_t/(1−β1^t)`, `v_hat=v_t/(1−β2^t)`, шаг `w_t = w_prev*(1−lr*wd) − lr*m_hat/(sqrt(v_hat)+eps)`. Это не обычный SGD с одним буфером; состояние имеет размер параметров, на миллиардах весов память моментов огромна. `FP32` =32 бита/4 байта, `BF16` =16 бита/2 байта, но BF16 и FP16 имеют разный диапазон. Конкретный optimizer реализация может хранить moments другой точности, использовать FP32 master parameters или нет; нельзя всегда прибавлять 4B «master copy» дважды.

Учебный accounting для классического mixed-precision AdamW с 2B low-precision weights, 2B gradients, 4B master FP32 weights и 2×4B моментов на параметр: `2+2+4+8=16 B`. При 700 млн параметров ≈11.2 GB (10.43 GiB). `torch.autocast` с обычной FP32 моделью не равен этой схеме: weights FP32, gradients FP32, два FP32 moments =16B без обязательной отдельной master copy. PyTorch autocast меняет dtype вычислений отдельных ops, не всегда dtype хранимых parameters. При GPU fused optimizer могут появляться scratch buffers; foreach optimizer иногда увеличивает peak intermediate storage. Не делайте вывод, что переключение BF16 автоматически вдвое уменьшает **всю** training VRAM.

```python
from math import sqrt
w,g,lr,wd=1.,2.,.1,.01
b1,b2=.9,.999
m=(1-b1)*g; v=(1-b2)*g*g
next_w=w*(1-lr*wd)-lr*(m/(1-b1))/(sqrt(v/(1-b2))+1e-8)
assert abs(next_w-.899)<1e-7
```

**State lazy initialization:** многие optimizer впервые выделяют моменты при первом `step()`, поэтому успешный forward и backward ещё не доказывают, что обучение помещается в память. Может произойти OOM именно на первом update. Проверьте фактический dtype `.grad`, `optimizer.state`, элементы и `element_size()` всех tensor; в FSDP/ZeRO различайте local shard и global logical shape.

**Практика:** на минимальной модели `torch.nn.Linear` сравнить память before model, after forward, after backward, after first `optimizer.step`. Сохранение состояния `state_dict` включает moments, step counters, param group hyperparameters. При resume нужен тот же optimizer state, иначе Adam снова начинает с нулевых moments, даже если веса те же. Смотрите [официальный AdamW 2.10](https://docs.pytorch.org/docs/2.10/generated/torch.optim.AdamW.html), [AMP PyTorch 2.10](https://docs.pytorch.org/docs/2.10/amp.html), [AdamW paper 2017](https://arxiv.org/abs/1711.05101).

**Вопрос:** Почему запуск модели с BF16 autocast не доказывает, что optimizer и его градиенты тоже хранятся в BF16?
**Ответ:** Autocast выбирает типы конкретных вычислений, а параметры, gradients и optimizer states могут оставаться FP32. Их фактический dtype проверяется отдельно.

## 05. ZeRO-1/2/3: разбираемся с дублированием и стоимостью offload

![Копии DDP и части весов при FSDP между вычислениями](docs/diagrams/distributed-memory.svg)

**Идея.** ZeRO (Zero Redundancy Optimizer, оптимизация избыточности) DeepSpeed разбивает training state между участниками DP. ZeRO Stage1 разделяет optimizer state, Stage2 — также gradients, Stage3 — также parameters. При Stage3 нужные weights собираются к моменту вычисления; алгоритм не делает forward без полной локальной информации и не превращает память всего мира в мгновенную локальную VRAM. Offload (выгрузка) в CPU RAM/NVMe — другая ось компромисса, требует реального transfer bandwidth и запас host RAM.

Для `P` параметров и `D` ranks, условные W=2 B низкой точности, G=2B gradient, O=12B optimizer/master FP32 (момент1+момент2+master), без временных буферов:

| Схема | Идеальное состояние на rank |
|---|---|
| DDP/ZeRO-0 | P×(2+2+12)=16P B |
| Stage1 | P×(2+2+12/D) |
| Stage2 | P×(2+2/D+12/D) |
| Stage3 | P×(2+2+12)/D |

При P=7 млрд и D=4: 112 GB, 49 GB (7 B/param), 38.5 GB (5.5 B/param), 28 GB (4 B/param) соответственно. Это **десятичные GB**, не GiB. Даже если Stage3 идеальные 28 GB, дополнительно нужны unsharded groups во время forward/backward, activation cache, collective workspaces, prefetch и CUDA allocator. Оптимизаторы mixed precision могут размещать master weights иначе; поменяйте W/G/O по реальным dtype. Не складывайте память тех же copied buffers дважды.

```python
p,d=7_000_000_000,4
assert [p*x/1e9 for x in (16,4+12/d,2+14/d,16/d)]==[112,49,38.5,28]
```

**Конфигурация отдельно от PyTorch-only Docker**: выберите совместимую версию DeepSpeed, проверьте официальную инструкцию организации и зафиксируйте digest image. Ниже фрагмент `ds_config.json` для учебной Stage2; не самостоятельное рабочее приложение (нужен DeepSpeed trainer и согласованные размеры):

```json
{
  "train_micro_batch_size_per_gpu": 2,
  "gradient_accumulation_steps": 4,
  "zero_optimization": {"stage": 2},
  "bf16": {"enabled": true}
}
```

Для Stage3 отдельная конфигурация может иметь `offload_optimizer` / `offload_param` на поддерживаемые devices, чтение NVMe или CPU. Если 1 GB состояния нужно переносить каждый шаг при условной effective bandwidth 12 GB/s, один такой перенос ≈83.3 ms плюс всё остальное. RAM/SSD не бесплатная VRAM; одновременно потребуются pinning, место на диске, IOPS. Offload может мешать CPU preprocessing и сеть GPU. Перед запуском больших задач сравните пик памяти и step time, потребление RAM/IO; не отключайте проверку OOM или state integrity. Папку checkpoint сохраняйте полной, не удаляйте части rank.

Источники: [ZeRO paper 2019](https://arxiv.org/abs/1910.02054), [официальный DeepSpeed ZeRO tutorial](https://www.deepspeed.ai/tutorials/zero/), [ZeRO-Offload paper](https://arxiv.org/abs/2101.06840).

**Вопрос:** Почему Stage3 ≈28 GB/rank в нашем примере не означает, что такая модель точно обучается на GPU с 32 GB?
**Ответ:** Это только идеальный размер разрезанного постоянного состояния; unsharded groups, activations, workspaces, prefetch, allocator и другие расходы могут превысить остаток.

## 06. FSDP2 `fully_shard`: место границ шардирования определяет peak memory

**Идея.** FSDP (Fully Sharded Data Parallel, полное шардирование data-parallel) в PyTorch 2.10 имеет FSDP2 API `fully_shard`. Оно хранит parameters как DTensor (distributed tensor, тензор с распределённым placement), перед forward нужная группа параметров all-gather (собирается на каждом участнике), после backward gradients reduce-scatter (суммируются и распределяются по shards), optimizer хранит состояние на локальных параметрах. Это не то же API, что исторический `FullyShardedDataParallel` (FSDP1). Не мешайте параметры разных поколений. `fully_shard` применяется bottom-up: сначала каждый transformer block, затем root для оставшихся parameters; иначе одна большая all-gather группа может потребовать память почти всей модели в момент вычисления. По документации v2.10 `reshard_after_forward=None` обычно True для submodule и False у root; явный True после forward уменьшает resident memory ценой повторного all-gather в backward. False оставляет unsharded block, экономит передачу, но увеличивает peak. Для hybrid sharding 2D DeviceMesh разделяет shards внутри одной оси и реплики по другой.

Учебная модель 8 групп по 1 GiB каждая, D=4. Bare sharded weights =2 GiB/rank. Если gather всей модели в дополнительный буфер, оценка peak 2+8=10 GiB (исключая optim/grad/activation), при layerwise gather одной группы ≈2+1=3 GiB; prefetch следующей группы может повысить ≈4 GiB. Некоторые реализации освобождают прежние storage/переиспользуют buffers, поэтому это грубая модель lifetime, не точное обещание. Но она объясняет, почему огромный group плох даже при `1/D` оценке constant state.

```python
# Иллюстрация, запускается в уже созданном CUDA process group.
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.device_mesh import init_device_mesh
mesh = init_device_mesh('cuda', (dp_size,))
policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16,
                              reduce_dtype=torch.float32)
for block in model.blocks:
    fully_shard(block, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
fully_shard(model, mesh=mesh, mp_policy=policy)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
```

Это фрагмент неготовой модели, не запускайте его без корректной инициализации process group/device/`model.blocks`. Optimizer создаётся **после** sharding; вход, targets и optimizer state должны соответствовать текущему rank/DeviceMesh. В FSDP2 не требуется дополнительная FP32 master копия поверх уже FP32 sharded parameters при такой MixedPrecisionPolicy; фактическое memory accounting зависит от dtype и policy. `reduce_dtype` задаёт точность gradient collective, не то же самое что dtype matmul. Для эксперимента на двух GPU сначала минимальная одинаковая модель + честный DDP benchmark, затем FSDP2. Проверьте all-gather group sizes, количество collective, memory peak, step loss/gradient correctness. Pinning PyTorch2.10, [fully_shard docs](https://docs.pytorch.org/docs/2.10/distributed.fsdp.fully_shard.html) и [FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html). На CPU Gloo тестируем лишь algebra/sharding reference и DDP baseline; это **не гарантия работоспособности FSDP2 collective/offload на CPU**.

**Вопрос:** Почему одна all-gather группа на всю модель может исчерпать GPU, хотя модель в sharded state занимает намного меньше памяти?
**Ответ:** Для forward материализуется нужная группа полных weights; если это вся модель, временный unsharded buffer большой. Мелкие группы уменьшают peak, а prefetch/reshard меняют trade-off.

## 07. Tensor parallel: доказываем корректность линейного слоя и его backward

**Идея.** TP (тензорный параллелизм) делит вычисление одной матрицы между GPU, не только разносит хранение model states. Для простоты пусть `Y=XW`, X shape `[B,Hin]`, W shape `[Hin,Hout]`; в `torch.nn.Linear` внутренний weight представлен транспонированным образом `[Hout,Hin]`. Column-parallel в нашей математической записи делит W по output columns, X replicated, Y split по output dimension. Row-parallel делит W по input rows, X split по входным features, каждый rank считает partial Y той же полной output shape, потом summation (обычно all-reduce или подходящий reduce-scatter в зависимости от layout). В backward по столбцовому случаю local dW имеет свои столбцы, dX суммируется между ranks. В row случае local dW/часть dX соответствует входному shard; forward partial Y объединяется. Bias (смещение) должен добавляться один раз после нужной суммы, а не на каждой GPU перед sum, иначе умножается на TP.

Числовой пример X=[[1,2]], W=[[3,4],[5,6]], получаем Y=[13,16]. Column: rank0 столбец `[3,5]` →13, rank1 `[4,6]` →16. Row: `[1]×[3,4] = [3,4]`, `[2]×[5,6]=[10,12]`; сумма `[13,16]`. Пусть loss имеет upstream derivative `dY=[1,2]`. dX=`[1*3+2*4,1*5+2*6]=[11,17]`; dW=`Xᵀ dY=[[1,2],[2,4]]`. При column TP каждый rank dX partial `[3,5]` и `[8,12]`, суммирование `[11,17]`. Это reference проверки forward **и backward**, одного совпадения output недостаточно.

```python
x=[1,2]; w=[[3,4],[5,6]]; dy=[1,2]
y=[sum(x[i]*w[i][j] for i in range(2)) for j in range(2)]
dx=[sum(dy[j]*w[i][j] for j in range(2)) for i in range(2)]
assert y==[13,16] and dx==[11,17]
```

В Transformer MLP (feed-forward блок) можно сопоставить column/up projection с row/down projection, между ними activation вычисляется на локальной части hidden; не всегда нужно собирать весь промежуточный tensor. PyTorch2.10 [`parallelize_module`, `ColwiseParallel`, `RowwiseParallel`](https://docs.pytorch.org/docs/2.10/distributed.tensor.parallel.html) имеют DTensor layouts; входы и выходы задаются явным `input_layouts/output_layouts`, replicated vs sharded. Разберитесь, требуется ли output next op в replicated форме: лишний `all_gather` каждого слоя может замедлить, а пропущенный reduce испортит модель. Shape divisibility (в том числе heads и GQA) и tied weights требуют корректной политики. Для PCIe A40 начать с малого TP degree и измерить collectives/compute overlap; не включайте без проверки split между двумя разными архитектурами. [Megatron-LM paper 2019](https://arxiv.org/abs/1909.08053), [PyTorch TP 2.10](https://docs.pytorch.org/docs/2.10/distributed.tensor.parallel.html).

**Вопрос:** Почему в row-parallel сложении partial результаты нельзя на каждом rank сначала прибавить один и тот же bias?
**Ответ:** Сумма P partial outputs прибавила бы bias P раз. Смещение должно применяться один раз (или иной математически эквивалентной разбивкой) после общей редукции.

## 08. Pipeline parallel: bubble, 1F1B и нормировка loss по микропакетам

**Идея.** PP (pipeline parallel, конвейерная модельная параллельность) помещает начальные слои на один stage (стадию), дальнейшие на другой. Forward передаёт activations (промежуточные значения), backward возвращает их gradients. Чтобы несколько стадий не простаивали, большой batch разбивают на microbatches. Fill/drain (заполнение/освобождение конвейера) создаёт bubble (простои): первая стадия работает, последняя ещё ждёт данные. Если бы мы выполняли только forward на p=4 одинаковых стадиях с m=8 микропакетами, простая идеальная схема занимает p+m−1=11 стадийных отрезков (каждый по условной единице). «Полезные» m=8 отрезков, bubble fraction `(p−1)/(m+p−1)=3/11≈27.3%`. При m=32, bubble=3/35≈8.6%. Для реального обучения есть ещё backward, коммуникация, varying stage cost; формулу нельзя без оговорки выдавать за фактический step time. В GPipe идеальный равный forward/backward fill-drain масштабируется аналогично, но хранится много activations. В 1F1B (один forward, один backward в устойчивом режиме) чередуем прямой и обратный шаг для ранее заполненного microbatch, уменьшаем число одновременно хранимых активаций. Размеры microbatch, баланс стадий и память важны не меньше теоретического bubble.

Пример: четыре stages требуют соответственно `[8,10,8,7]` ms для похожего microbatch compute. Устойчивый pipeline не может выдавать одну обработанную порцию быстрее самой медленной стадии (10 ms плюс зависимости/обмены), простая перестановка слоёв может снизить максимум, но embeddings/output head тяжелее некоторых слоёв. Обеспечьте, что активации и dActivation имеют ожидаемые shape/dtype у отправителя и получателя. Обучение использует согласованные веса одного update; ранний optimizer step одной стадии в середине накопления может изменить модель, если специально реализованный алгоритм не предусматривает это.

В PyTorch 2.10 [`torch.distributed.pipelining`](https://docs.pytorch.org/docs/2.10/distributed.pipelining.html) доступны `PipelineStage`, `ScheduleGPipe`, `Schedule1F1B`, interleaved schedules. У `scale_grads=True` в API масштабирование по `n_microbatches` должно соответствовать loss_fn: при локальном average на равных порциях это обычный выбор, а при sum или глобальной count-normalization надо согласовать масштабирование и избежать повторного деления. Допустим два microbatch с градиентами среднего 2 и 4, правильный градиент большого равного batch=3. Если pipeline уже делит на 2, а мы дополнительно заранее поделили каждый loss на 2, получим 1.5 — это изменяет обучение, хотя throughput может быть выше. Внешний DDP/gradient accumulation также влияет на итоговую нормировку.

**Практика:** вначале CPU oracle на двух последовательных Linear layers (общий forward/backward), затем распределённые `PipelineStage` в отдельном поддерживаемом GPU тесте. Для m=1,4,8 измерьте stage timeline, idle periods, activation memory и конечные gradients. Не объявляйте PP с двумя нестабильными workers работающим по одному совпадающему forward; проверьте backward, optimizer, flush pipeline перед checkpoint. Источники: [PyTorch pipeline schedules 2.10](https://docs.pytorch.org/docs/2.10/distributed.pipelining.html), [Megatron-LM large scale training, 2021](https://arxiv.org/abs/2104.04473).

**Вопрос:** Почему предварительное деление loss на число microbatches опасно при `scale_grads=True` у pipeline schedule?
**Ответ:** Schedule уже масштабирует градиенты по числу microbatches, и дополнительное деление может занизить итоговый gradient в K раз. Нормировки должны быть математически согласованы.

## 09. Context parallel: глобальный softmax при вычислении attention частями

**Идея.** CP (context parallel, параллельность по длине контекста) разрезает позиции одной последовательности, чтобы activation footprint на rank уменьшился. Это не просто несколько независимых коротких входов, потому что query Q для каждой позиции должен взаимодействовать с допустимыми keys K, values V других позиций. Если сделать attention на каждом sequence shard независимо и потом соединить ответы, получится другая модель. В Megatron Core 0.16 CP распределяет activation по sequence и выполняет коммуникацию KV, может комбинироваться с TP/PP/DP. Ring Attention (2023) рассматривает передачу блоков K/V по кольцу и вычисление блоков attention; возможны другие CP реализации (all-gather K/V, all-to-all, hybrid). Не утверждайте, что CP всегда использует NCCL all-reduce — путь определяется конкретным backend. Sequence parallel (SP, в Megatron 2022) распределяет activation по sequence для некоторых операций, которые при TP иначе избыточно replicated, например layer norm/dropout. SP и CP не всегда одна настройка.

Математика глобального softmax на score chunks: у одной группы scores `[0,0]`, values `[1,3]`, у второй `[ln 2]`, value `[5]`. Нельзя усреднить локальные attention output `[2,5]` в 3.5. Глобальные ненормированные weights `1,1,2`; результат `(1*1+1*3+2*5)/(1+1+2)=14/4=3.5` здесь случайно совпал — изменим третью score на `ln 4`: веса `1,1,4`, результат `(1+3+20)/6=4`, а среднее локальных outputs по-прежнему 3.5. Для численной устойчивости каждый chunk хранит свой `m_i=max(score)`, `z_i=Σexp(score−m_i)`, `u_i=Σexp(score−m_i)*V`; объединяем с `M=max(m_i)` скалированием всех `(z_i,u_i)` через `exp(m_i−M)`. Masked (запрещённые) позиции, например будущие токены в causal attention, не входят в нормировку; полностью пустой блок даёт нулевой вклад, а все блоки пусты — особый случай, не `−∞−(−∞)`.

```python
import math
z0,u0=2,4 # first group scores 0,0
z1,u1=1,5 # second group score ln(4), local max=ln(4)
M=math.log(4)
assert abs((u0*math.exp(-M)+u1)/(z0*math.exp(-M)+z1)-4)<1e-12
```

Учебный activation tensor `[microbatch=1, seq=32768, hidden=4096]` BF16 занимает `(1*32768*4096*2)≈256 MiB` на одну копию. При CP=4, ровном разделе, локально такой tensor примерно 64 MiB (без буферов коммуникации, других layers и обеих сторон backward). У causal mask разные query chunks имеют различное число допустимых K, поэтому простое contiguous range может дать дисбаланс; Megatron применяет специальные схемы, которые нельзя «заменить» произвольной перестановкой без сохранения position ids и masks. Реальная длинная последовательность сохраняет квадратичную плотную attention работу по всей системе, распределение не делает её линейной.

**Практика:** в CPU lab сравните стабильное объединение softmax с whole-sequence reference при больших scores и mask. На реальных GPU используйте официальные реализации CP выбранной версии Megatron/Transformer Engine, сначала маленькая последовательность. Проверяйте output, gradient, position/RoPE ids, padding mask, loss по уникальным токенам. Сравните activation peak, communication volume и step time для разных CP degree при неизменной логической длине. Источники: [Ring Attention, 2023](https://arxiv.org/abs/2310.01889), [Sequence parallelism, 2022](https://arxiv.org/abs/2205.05198), [Megatron Core 0.16 context parallel](https://docs.nvidia.com/megatron-core/developer-guide/0.16.0/user-guide/features/context_parallel.html).

**Вопрос:** Почему недостаточно вычислять attention отдельно на каждом context shard и усреднять получившиеся outputs?
**Ответ:** Полный attention нормируется по всем допустимым scores; shards имеют разные суммы экспонент. Необходимо учитывать глобальную нормировку и причинную маску, а не среднее локальных softmax.

## 10. NCCL, RDMA и коллективы обучения: локализуем потери коммуникации

**Идея.** NCCL (NVIDIA Collective Communications Library) — библиотека коллективных операций GPU. All-reduce суммирует values и возвращает общий результат всем, reduce-scatter суммирует и оставляет каждому кусок, all-gather восстанавливает полное значение из кусков, all-to-all распределяет части по адресатам. Для DDP важен all-reduce gradients, для FSDP и ZeRO — all-gather weights + reduce-scatter gradients, для MoE и общего all-to-all — dispatch/return token representations. Latency (задержка) важнее маленьким сообщениям; bandwidth (пропускная способность) большим. В простом ring all-reduce на p ranks, объём S байт на rank: отправляем приблизительно `2*(p−1)/p*S`; принимаем аналогичный объём. Это не складывается как «односторонняя скорость линка», реальный algorithm/protocol определяется NCCL. Например p=4, S=256 MiB →384 MiB отправлено каждым rank; при условной effective bandwidth 20 GB/s объём/скорость≈20.13 ms, плюс задержка шагов, очереди, network contention. Ring reduce-scatter и all-gather по отдельности имеют половину этого объёма при одинаковом размере логического тензора. Эти оценки не обещают скорость кластера.

Между GPU в узле могут быть PCIe и NVLink/NVSwitch. Между узлами сеть Ethernet/InfiniBand; RDMA (Remote Direct Memory Access, прямой удалённый доступ к памяти) позволяет сетевому адаптеру работать с памятью без типичного CPU copy path, но требует совместимых устройств, драйверов, режима и администрирования. GPUDirect RDMA относится к подходящему прямому пути к GPU memory; это не синоним наличия высокоскоростного IP соединения. Даже при RDMA существуют bottlenecks NIC, PCIe/NUMA, topology, congestion, настройки transport. У двух A40 пользователя без NVLink базовая гипотеза PCIe; RTX4060 не имеет NVLink. Не отключайте IOMMU/ACS или другие защитные механизмы ради эксперимента. NCCL может выбрать SHM/host memory или network fallback при отсутствии direct P2P, а определённые конфигурации будут отклонены.

**Процедура локальной лаборатории** (на согласованных устройствах):

```bash
nvidia-smi topo -m
nvidia-smi nvlink -s # если поддерживается на данном устройстве
# Если был собран официальный nccl-tests совместимой версии, один процесс, две GPU:
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET ./build/all_reduce_perf -b 8 -e 128M -f 2 -g 2
```

Запишите topology, CPU affinity, NIC, NCCL version, launch ranks. Используйте [официальный sample CUDA p2pBandwidthLatencyTest v12.8](https://github.com/NVIDIA/cuda-samples/tree/v12.8/Samples/5_Domain_Specific/p2pBandwidthLatencyTest) и [NCCL tests](https://github.com/NVIDIA/nccl-tests) отдельной проверенной версии. `algbw` относится к payload/time, `busbw` — нормированная для collective величина, не измеритель конкретного физического линка каждого rank. Для контрольного теста fallback `NCCL_P2P_DISABLE=1` на собственных GPU, затем unset; это диагностика, не рекомендация включать default. `NCCL_P2P_LEVEL` задаёт допустимую топологическую дальность, не создаёт физический P2P. Проверяйте log transport. На нескольких узлах полезны отдельные all-gather/reduce-scatter perf и согласованный network test с администратором до эксперимента с моделью.

**Ошибка коллективов:** все ranks в одной process group должны выполнять согласованный порядок операций и совместимые shapes/dtypes. Если один rank преждевременно вышел из цикла или вызвал другой collective, остальные могут зависнуть/дождаться timeout. Не «лечите» такое бесконечным timeout: сохраните последний successful step, порядок операций и сеть, перезапустите группу согласно процедуре. `async_op=True` не означает, что output уже готов; требуется правильное ожидание/stream dependency. См. [NCCL 2.27.5 Environment Variables](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2275/user-guide/docs/env.html), [Collective Operations](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2275/user-guide/docs/usage/collectives.html), [NVIDIA GPUDirect RDMA CUDA12.8](https://docs.nvidia.com/cuda/archive/12.8.1/gpudirect-rdma/index.html).

**Вопрос:** Почему увеличение NCCL timeout или принудительное включение P2P нельзя считать исправлением коллективной ошибки?
**Ответ:** Причина может быть в несогласованном порядке операций, упавшем rank или недоступном physical transport. Timeout лишь дольше откладывает отказ, а P2P настройка не создаёт аппаратную возможность и не исправляет correctness.

## 11. Activation checkpointing: повтор вычисления, RNG и память backward

**Идея.** Forward обычно сохраняет нужные активации для backward. Activation checkpointing (сохранение только отдельных промежуточных границ вычисления) пропускает часть этих сохранений и перепроводит forward нужного сегмента в backward. Это не checkpoint на диск для восстановления обучения (snapshot state — отдельная задача). Память выигрывает ценой вычисления; если повторяем forward с dropout, random noise или состоянием, отличающимся от первого прохода, необходимо обеспечить математическую согласованность. RNG (random number generator, генератор псевдослучайных чисел) должен восстановить нужное состояние для dropout, иначе сохранённая и пересчитанная маски различаются. PyTorch `torch.utils.checkpoint.checkpoint` по умолчанию сохраняет/восстанавливает RNG состояния в пределах поддерживаемой схемы, но не обещает произвольную детерминированность, если внутри сегмента перемещаем данные на новый device или меняем глобальное состояние.

Учебная цепочка L=12 равных layers, activation 2 MiB на границе слоя. Обычная модель 12 сохранённых границ ~24 MiB. Сегменты длиной s=3: сохранить 12/3=4 границы (8 MiB), при recompute одного сегмента держим до 3 промежуточных границ (6 MiB) ⇒ приблизительно 14 MiB. Это упрощённая оценка без weights/gradients/other tensors и особенностей lifetime; общая формула порядка `L/s + s` даёт 2√L при `s≈√L`. Если одна forward операция занимает условно 10 ms, backward 20 ms, полный проход 30 ms; при необходимости повторить ещё весь forward — около40 ms (на треть больше), но selective checkpointing (выборочный пересчёт) может оказаться дешевле. Реально recompute нескольких layers может совпадать с коммуникацией или ухудшить overlap FSDP; измеряйте step profile, а не только экономию memory.

```python
# Фрагмент PyTorch для уже созданного layer и input с autograd.
from torch.utils.checkpoint import checkpoint
out = checkpoint(block, x, use_reentrant=False)
loss = out.square().mean()
loss.backward()
```

PyTorch 2.10 рекомендует явно указывать `use_reentrant=False` для non-reentrant варианта, который поддерживает больше сценариев autograd и прекращает recomputation при восстановлении нужных tensors по соответствующей политике. Не читать global counter и не модифицировать параметры/глобальные состояния внутри повторяемого сегмента, если это нарушает повторимость. Checkpoint вокруг stochastic block требует отдельного теста одинакового seed/gradients с baseline. Некоторые checkpoint режимы делают текущую реализацию несовместимой с static graph, FSDP prefetch или compilation; проверьте stack. Для small CPU test сравните `torch.testing.assert_close` по output и `.grad` на фиксированном seed; изменение `preserve_rng_state` должно быть осознанным. В `--torch-local` действительно проверены одинаковые output и градиенты CPU PyTorch 2.10.0+cpu с dropout при checkpointing; фактическая GPU экономия не подтверждена.

Источники: [Chen, Training Deep Nets with Sublinear Memory Cost, 2016](https://arxiv.org/abs/1604.06174), [PyTorch checkpoint 2.10](https://docs.pytorch.org/docs/2.10/checkpoint.html), [selective activation recomputation, 2022](https://arxiv.org/abs/2205.05198).

**Вопрос:** Почему нельзя без проверки выключить `preserve_rng_state` для checkpoint сегмента с dropout?
**Ответ:** Повторный forward в backward может использовать другую маску dropout, чем исходный; градиенты перестают быть воспроизводимыми относительно reference. Это отдельное решение о численной корректности.

## 12. Gradient norm, AMP overflow и согласованный optimizer step

**Идея.** Gradient clipping (ограничение нормы градиента) предотвращает некоторые слишком большие обновления. Global L2 gradient norm = `sqrt(Σg_i²)` по **уникальным** параметрам, а не среднее локальных norm. При обычном DDP каждый rank после синхронизации имеет всю replicated gradient и может использовать ту же norm локально. При FSDP/ZeRO/TP шардированные gradients должны быть учтены ровно один раз; сложение norm по DP replicas задвоит значения, а игнорирование других shards занизит. Пользуйтесь корректным API выбранной библиотеки для global norm, не заменяйте clipping по отдельным local tensors общую норму.

Пример: два shard градиента `[3]` и `[4]`. Глобальная norm=`sqrt(9+16)=5`; при threshold1 общий factor=0.2, выход `[0.6],[0.8]` (norm1). Если каждый shard самостоятельно ограничит свою norm до 1, получится `[1],[1]`, global norm√2>1. Осторожно с tied/replicated parameters и TP layout. Для CPU reference считаем только уникальные shards. У DDP перед clipping gradients должны быть synchronized; у шардированных алгоритмов используем корректную global collective. Если framework API имеет `max_norm` config, проверяем документацию о том, где он применяется и какие groups использует.

```python
from math import sqrt
shards=[[3.],[4.]]
norm=sqrt(sum(g*g for part in shards for g in part))
scale=min(1.,1./norm)
assert abs(shards[0][0]*scale-.6)<1e-12
assert norm==5
```

AMP (Automatic Mixed Precision, автоматическая смешанная точность) FP16 может иметь underflow (слишком маленькие значения превращаются в ноль), overflow (слишком большие становятся Inf). `GradScaler` временно умножает loss/gradient на scale. Перед clipping нужен `scaler.unscale_(optimizer)`; после accumulation не unscale каждый microbatch, иначе следующие scaled grads смешаются с unscaled. `scaler.step` проверяет Inf/NaN и при overflow может пропустить update; `scaler.update` меняет scale. BF16 обычно не требует FP16-style scaling за счёт большего динамического диапазона, но NaN/Inf checks всё равно важны. В model-parallel mesh overflow может быть локальным shard; все части одной логической модели обязаны согласовать skip/update через framework (не смешивать обновлённые и не обновлённые shards). Обычный DDP synchronized gradients облегчает единый status, но нестандартные comm hooks и другие groups требуют отдельной гарантии. Нельзя на одном rank просто `continue` при ошибке, пока другие входят в следующий collective.

```python
# Опционально PyTorch CUDA FP16 autocast; optimizer должен иметь корректные params.
scaler = torch.amp.GradScaler('cuda')
optimizer.zero_grad(set_to_none=True)
with torch.autocast(device_type='cuda', dtype=torch.float16):
    loss = loss_fn(model(x), y)
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
# Для обычной unsharded DDP-модели. Для shards используйте framework-aware clipping.
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
scaler.step(optimizer)
scaler.update()
```

**Практика:** в CPU lab global vs local clip, затем на тестовом multi-GPU окружении сравнить перед обновлением norms/overflow status и согласованность весов; специально проверить unsupported/overflow paths на маленьком входе и отсутствие бесконечного шага при NaN. Для full resume сохраняйте `GradScaler.state_dict()` и счётчик optimizer steps, LR scheduler должен следовать согласованным реальным update, а не слепо считать каждый skipped backward как успешный optimizer update. Источники: [PyTorch AMP 2.10](https://docs.pytorch.org/docs/2.10/amp.html), [AMP examples](https://docs.pytorch.org/docs/2.10/notes/amp_examples.html), [clip_grad_norm_ 2.10](https://docs.pytorch.org/docs/2.10/generated/torch.nn.utils.clip_grad_norm_.html).

**Вопрос:** Почему нельзя сначала применить clipping к масштабированным FP16 gradients, а затем unscale?
**Ответ:** Норма была бы в искусственно увеличенных единицах, из-за чего clipping меняет математически нужный градиент. Сначала unscale, затем global-aware norm/clipping.

## 13. Training OOM и эксплуатационный профиль: определяем этап пиков, MFU и scaling

**Идея.** Учебная оценка памяти: `memory ≈ weights + gradients + optimizer + activations + temporary/gather + CUDA runtime/fragmentation`. OOM (out of memory, нехватка памяти) — не одна проблема: на initialization может отсутствовать VRAM под full model перед sharding; в forward — activation peak; в backward — gradients/shared/all-gather; на first optimizer step — lazy state/scratch; при checkpoint saving — полная сборка weights; между шагами — утечка ссылок на graph или allocator fragmentation. Шардирование постоянного состояния и activation checkpoint лечат разные этапы. Не оборачивайте каждую ошибку в `torch.cuda.empty_cache()` в бесконечном цикле: это может скрывать проблему/добавить синхронизации, не освобождает живые тензоры. В модели 48 GiB веса+grad+state=30, activations=10, gather temp=3, workspace=2, остаток 3 GiB; ещё 4 GiB prefetch уже создаёт OOM (49 GiB). Теоретический размер модели на диске не отвечает, где peak.

**Измерение на одном rank:** `torch.cuda.memory_allocated()` — память активных allocations PyTorch, `memory_reserved()` — память caching allocator включая пул, `max_memory_allocated()` показывает peak (с начала/после reset); `torch.cuda.mem_get_info()` сообщает свободную/общую GPU память, `nvidia-smi` учитывает другие процессы/runtime. NCCL или custom extensions могут выделять память вне PyTorch; различие не всегда означает утечку. Для выделения этапов `torch.cuda.reset_peak_memory_stats(device)` перед отдельными шагами, событие окончания backward etc; когда нужны точные stage timings, корректный sync только в диагностике. Отдельно steady-state benchmark без лишних global synchronize. `torch.cuda.memory_summary`/memory snapshot могут быть объёмными, храните локально. `MemorySnapshot`/allocator knobs зависят от версии; не меняйте `PYTORCH_CUDA_ALLOC_CONF` наугад. Оптимизируйте shape/microbatch, grad accumulation, activations/offload и группы sharding с доказательством; изменение global batch/learning schedule не оставлять незамеченным.

**Метрики обучения:** step time (время optimizer update включая K microbatch), tokens/s (только уникальные валидные обучающие токены, а не копии по TP), examples/s, peak memory по каждому rank, p50/p95 step, loss, grad norm, skip/overflow counts, throughput communication, data loading wait, checkpoint duration/resume. Monitoring (наблюдение): PyTorch profiler с CPU/CUDA activities, Nsight Systems, NCCL logs, GPU utilization/temperature/VRAM, Prometheus/Grafana для агрегатов; не собирать приватные training texts в метрики. `MFU` (Model FLOPs Utilization) — оценка полезных FLOP модели в секунду относительно выбранного теоретического hardware peak, не процент GPU active. Для упрощённого dense transformer estimating ~6*P * tokens/update FLOP: P=1B, 10000 уникальных tokens/update ⇒60e12 FLOP (60 TFLOP) за шаг. При step=1s и условном aggregate dense BF16 peak 200 TFLOP/s →MFU=30%. Это приближённая формула, не учитывает точно attention при длинном seq, MoE, activation recompute и Sparsity. Для двух одинаковых GPU сравнивайте strong scaling (тот же global batch/task, время уменьшилось) и weak scaling (растёт общий workload), не путайте. Если один GPU 200 tokens/s, два 330 tokens/s при одинаковом workload, throughput speedup 1.65, scaling efficiency `1.65/2=82.5%`, не удвоение.

**Практика на GPU:** первый step смотрим отдельно (optimizer lazy state), затем warm-up и контролируемый набор шагов. Записать `torch.cuda.max_memory_allocated` разных фаз, collectives, p50/p95 step и токены. Сравнить baseline/изменения только одной настройки и убедиться в неизменном loss scaling. CPU loop не доказывает GPU peak; отсутствие физического rank отмечайте `not tested`. Источники: [CUDA memory management PyTorch 2.10](https://docs.pytorch.org/docs/2.10/notes/cuda.html#cuda-memory-management), [Profiler API 2.10](https://docs.pytorch.org/docs/2.10/profiler.html), [Megatron scaling 2021](https://arxiv.org/abs/2104.04473).

**Вопрос:** Почему успешный первый forward не является доказательством, что модель помещается в training VRAM?
**Ответ:** Пики backward, optimizer lazy state, all-gather, временные buffers и checkpoint могут возникать позже. Измерять нужно все фазы, а не только загрузку весов/forward.

## 14. Checkpoint/recovery: воспроизводимое обучение после сбоя rank и изменения topology

**Идея.** Recovery (возобновление после сбоя) — восстановление не только весов, но и всего состояния логического обучения. Сохраняем model, optimizer (moments, param groups, step), scheduler (LR progression), AMP scaler при нужном режиме, RNG состояния Python/PyTorch CPU/CUDA, sampler epoch/offset и dataset revision, число реально обработанных samples/tokens, global optimizer step и topology. По необходимости также gradient accumulation window state; проще сохранять после завершённого optimizer step и сброса градиентов, когда pipeline flushed, все ranks согласованы. Иначе нужно сохранять pending gradients, pipeline states и позицию каждого microbatch, это существенно сложнее. Перезапуск только со weights обнуляет Adam moments и меняет траекторию. Одинаковый seed не гарантирует битовое равенство на разных GPU/версиях/порядке operations, но воспроизводимая конфигурация и эталонная CPU проверка гораздо лучше неучтённых состояний.

**Distributed Checkpoint (DCP)** PyTorch 2.10 сохраняет sharded state параллельно с нескольких ranks и умеет load-time reshard (переразбиение при загрузке) для совместимых состояний. Он не сводится к обычному `torch.save(model.state_dict())` на одном rank. У DCP модель заранее создаёт target storages; state_dict model/optimizer conventions и process groups согласуются, data topology может поменяться только поддерживаемым способом. DCP API не гарантирует произвольную обратную совместимость между версиями PyTorch; сохраняйте metadata commit/versions/dtypes. `torchrun --max-restarts` умеет перезапускать worker group при сбое, но не сохраняет автоматически ваш model/optimizer — приложение обязано загружать последний подтверждённый snapshot. При elastic membership `RANK`/`WORLD_SIZE` могут измениться, нельзя использовать rank как стабильную идентичность устройства или владельца старого checkpoint. После world size изменения проверьте global batch/accumulation, LR, sampler replay policy и rank mapping, иначе математическая траектория меняется даже при восстановленных весах.

**Безопасный commit snapshot (идея):** все ranks пишут в новую версионированную директорию `step_00100.tmp`; проверяют статусы и наличие частей, общий manifest записывается только после успешного завершения всех writers (на общей файловой системе по гарантированному протоколу). Только затем coordinator помечает checkpoint complete (например, atomic rename на той же подходящей FS + committed metadata), обновляет `latest` атомарно. На S3/объектном storage это иной протокол: immutable objects и marker manifest, не предполагать атомарный rename. Старое подтверждённое состояние не удаляется до подтверждения нового и проверки политики retention. При сбое в середине записи новый checkpoint неполный, resume с предыдущего, не смешивать shards двух шагов. DCP `async_save` также требует дождаться completion до объявления snapshot готовым; staging/IO и память host нужно учитывать. Фрагмент общей идеи:

```python
# Псевдокод distributed coordinator, не подменяет DCP API:
# all ranks save(new_directory), await completion / gather status
# if every rank succeeded: validate manifest; publish latest safely
# else: previous confirmed checkpoint remains usable
```

CPU lab выполняет реальный двухшаговый toy AdamW с сохранением веса, moments и step в JSON через temp+fsync+os.replace **одного локального файла**, затем возобновляет и сравнивает с непрерывным baseline. Это доказывает арифметику recovery, но не распределённую атомарность или DCP-shard compatibility. Для реального DDP/Gloo можно выполнить checkpoint CPU smoke отдельно; multi-GPU DCP/elastic тест в своём окружении должен прервать controlled worker на тестовом job, загрузить последний checkpoint и показать, что следующий optimizer update, data order, loss и фактический global step согласованы. Не имитируйте сбой рабочей production системы. Если checkpoint interval=100 шагов, сбой после 170 при последнем committed100 теряет 70 выполненных шагов; подобрать interval по стоимости serialization/IO и цене повторения. Измерьте checkpoint latency/tail, recovery time и число повторно обработанных samples/tokens, а не только restart count.

Источники: [PyTorch DCP 2.10](https://docs.pytorch.org/docs/2.10/distributed.checkpoint.html), [torchrun Elastic 2.10](https://docs.pytorch.org/docs/2.10/elastic/run.html), [PyTorch reproducibility](https://docs.pytorch.org/docs/2.10/notes/randomness.html).

**Вопрос:** Достаточно ли при перезапуске AdamW загрузить сохранённые веса модели и выставить прежний seed?
**Ответ:** Нет. Нужны optimizer moments/step, scheduler, scaler при использовании, RNG и позиция данных/шагов; иначе следующее обновление не совпадает с непрерывным обучением.
