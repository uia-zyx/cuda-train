# Разбор научных статей и реального открытого кода

Это учебный конспект на русском, написанный своими словами, а не копия статей или чужого кода. Каждая работа учит определённому приёму; результаты публикаций относятся к их историческим моделям, аппаратуре и экспериментам, их нельзя автоматически переносить на RTX4060/A40 или современный runtime. В этой таблице не заявляются измеренные автором курса GPU ускорения. Открой первоисточник, используй перевод страницы браузером; формулы и имена функций сверяй с оригиналом.

## Как читать любой технический материал

1. Какую проблему авторы измеряют? Что было базовым решением?
2. Какой математический или аппаратный приём изменил стоимость?
3. Какие assumptions (предпосылки), модели, dtype и ограничения?
4. Найди в официальном репозитории путь от вызова API до оператора, затем тест и reference.
5. Зафиксируй release/tag/commit; воспроизведи маленький вход и независимо проверь ответ. Потом расширь размеры, измени ровно один фактор, измерь raw evidence. Не скачивай гигантские веса и не запускай неизвестные скрипты автоматически. Лицензия кода и лицензия весов/данных могут отличаться.

## A. Железо, CUDA и профилирование

### NVIDIA Best Practices и CUDA Samples

[Официальное руководство по оптимизации](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) объясняет измерение пропускной способности, память, coalescing, bank conflicts, occupancy и асинхронность. Важный принцип: память надо не только читать последовательнее, но и не читать лишние данные. Shared tile GEMM повторно использует операнды — это иной эффект, чем coalescing. Оптимизировать occupancy до максимума не всегда полезно.

Репозитории: [NVIDIA/cuda-samples, параллельные алгоритмы](https://github.com/NVIDIA/cuda-samples/blob/master/cpp/2_Concepts_and_Techniques/README.md), [CCCL/CUB developer overview](https://github.com/NVIDIA/cccl/blob/main/docs/cub/developer_overview.rst). Сравни учебный reduction/scan с CUB DeviceReduce/DeviceScan на пустых массивах, хвостах и разных распределениях. CUB имеет иерархию thread/warp/block/device; это важное отличие от наивного single-block scan. Изучай версию, совместимую с установленным Toolkit.

**Практика:** [урок 05](lessons/05-memory/README.md), [урок 06](lessons/06-primitives/README.md). Профилируй naive/padded transpose; сравни actual DRAM bytes и logical bytes. Не сравнивай чужие числа с «своими».

### Roofline, Williams, Waterman, Patterson (2008/2009)

[Первоисточник Беркли](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html). Рассматривает производительность относительно интенсивности операций на байт трафика к памяти за кешами. Модель P≤min(P_peak,I×BW) показывает, где увеличение вычислительной мощности бесполезно без уменьшения трафика. Измеряемая sustainable bandwidth — не обязательно паспортный пик. Roofline — потолок/диагноз, не предсказание точного времени.

**Практика:** [урок 08](lessons/08-profiling/README.md). Для BW600GB/s, peak20TFLOP/s и I=1 ceiling=600GFLOP/s; при I=50 ограничение20TFLOP/s. Затем сними ncu показатели и объясни реальное расстояние до потолка.

### CUTLASS / CuTe

[Исходный репозиторий NVIDIA](https://github.com/NVIDIA/cutlass), [Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html), [профилировщик](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/profiler.md). CUTLASS декомпозирует матричное умножение по уровням вычислительной иерархии. CuTe связывает тензор (форма, размещение, память) и отображение работы потоков. Это даёт контролируемые tiles, reuse, pipeline и epilogue, но требует понимания ресурсов. Демонстрационные examples не всегда являются лучшими результатами производительности; для честного сравнения выбирай profiler и реализованные эталоны.

**Практика:** [урок 09](lessons/09-linear-algebra/README.md), измерь shapes квадратный, прямоугольный и skinny, cuBLAS baseline. Сохрани register report, workspace, dtype, TFLOP/s и tolerance. Не копируй чужие исходники или закрытые компоненты; изучай лицензию конкретной части репозитория.

### Triton, Tillet, Kung, Cox (2019)

[Статья авторов](https://research.ibm.com/publications/triton-an-intermediate-language-and-compiler-for-tiled-neural-network-computations), [официальный fused softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html), [матричное умножение](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html). Идея — выразить программу через блоки тензора, компилятор преобразует их для устройства. Это сокращает ручное описание отдельных lanes, но не отменяет проверок mask/shape/dtype. Fused softmax полезен для строк, помещающихся в подходящую on-chip память; большие строки требуют других алгоритмов. Matmul layout и strides влияют на адреса.

**Практика:** [урок 12](lessons/12-triton/README.md). 513 и 1027 элементов, max mask −∞, sum mask 0, сравнение PyTorch. Autotune отдельно от JIT и steady-state.

## B. Математика и устройство нейросетей

### Attention Is All You Need, Vaswani и соавторы (2017)

[Статья](https://arxiv.org/abs/1706.03762). Вместо рекуррентной последовательной обработки используются механизмы внимания и слои прямого распространения. Attention создаёт оценку каждой пары позиций через QKᵀ/√d, нормализует её softmax и смешивает V. Разные heads позволяют выделять различные представления. В исходной работе encoder-decoder для перевода; современные decoder-only LLM используют причинную маску, это не буквально одна и та же архитектура.

**Практика:** [урок 10](lessons/10-transformers/README.md). Вручную две позиции d=2, посчитай softmax; отдельно причинную маску и cache equivalence. Затем [официальный код PyTorch модели с нуля](https://github.com/rasbt/LLMs-from-scratch/) как учебный ориентир, не как доказательство твоей реализации.

### RMSNorm, Zhang и Sennrich (2019)

[Статья](https://arxiv.org/abs/1910.07467). Авторы исследовали, обязательна ли центровка среднего в нормализации, и предложили делить на среднеквадратичную величину, сохраняя инвариант масштабирования с оговоркой о eps. Это упрощает вычисление, но не гарантирует универсальную замену LayerNorm в уже обученной модели.

**Задача:** [13_rmsnorm.cu](lessons/10-transformers/13_rmsnorm.cu); посчитай x=[3,4], проверь eps и zero input, сравни градиент из [урока 11](lessons/11-pytorch/README.md) с конечной разностью.

### RoFormer и вращающее позиционное кодирование (2021)

[Статья](https://arxiv.org/abs/2104.09864). RoPE использует зависящий от позиции поворот пар каналов Q/K. В вещественной двумерной плоскости длина при повороте сохраняется; скалярное произведение двух повернутых векторов зависит от относительного угла. Нельзя произвольно смешивать форматы interleaved/non-interleaved, частоты или scaling при загрузке чекпойнта.

**Задача:** сравни позицию 0 и π/2, проверь norm preservation, затем тест повторного decode с теми же абсолютными positions. Сравни новый model config с reference по слоям.

### GQA: grouped-query attention, Ainslie и соавторы (2023)

[Статья](https://arxiv.org/abs/2305.13245). MQA делит одну KV голову между query heads, GQA использует промежуточное число KV голов. Это уменьшает память KV пропорционально Hkv при неизменных остальных размерах. Авторы исследуют адаптацию checkpoint, а не произвольное удаление KV weights у любой модели без дальнейшего обучения/валидации.

**Задача:** 32 query heads, 8 KV heads: по четыре query на KV; KV объём 1/4 от MHA по этой размерности. [model_adapter_lab.py](lessons/15-capstone/model_adapter_lab.py) проверяет правильную привязку групп на детерминированных тензорах.

### Mixed Precision Training, Micikevicius и соавторы (2017)

[Статья](https://arxiv.org/abs/1710.03740). Half precision сокращает часть memory traffic и storage, но теряет диапазон/точность. Подход использовал master FP32 weights и масштабирование loss, чтобы уменьшить исчезновение маленьких gradients. Современное AMP применяет совместимый dtype, BF16 с иным диапазоном не автоматически требует тот же scaler; учитывай overflow и правила optimizer.

**Задача:** [урок 11](lessons/11-pytorch/README.md); сравни FP32 training и допустимое AMP на одинаковых seed, split, optimizer/LR; проверяй loss/norm/NaN, peak memory и время, не только speed.

### PyTorch Custom C++ and CUDA Operators

[Документация авторов](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html), [официальный код extension-cpp](https://github.com/pytorch/extension-cpp). Диспетчер выбирает backend по тензору, schema задаёт контракт; fake kernel описывает метаданные, backward обеспечивает производные, opcheck проверяет интеграцию. Если операция уже выражается готовыми ops, сначала сравни обычную композицию и torch.compile. API/ABI меняются с версиями — используй документацию установленного PyTorch.

**Задача:** [operator_cuda.cu](lessons/11-pytorch/operator_cuda.cu), current device/stream, CPU/CUDA oracle, opcheck и проверка градиента независимо, empty и noncontiguous.

## C. Высокопроизводительная LLM

### FlashAttention, Dao и соавторы (2022)

[Статья](https://arxiv.org/abs/2205.14135), [реализация автора](https://github.com/Dao-AILab/flash-attention). Проблема не только в O(T²D) арифметике внимания, но и в хранении большой матрицы оценок/вероятностей в HBM. Блочное внимание и online softmax уменьшают этот обмен, перенормируя накопители при новом максимуме. Базовый алгоритм exact attention (в рамках численной точности), block-sparse extension уже приблизителен. Не означает, что вычислительная квадратичность исчезает во всех режимах.

**Задача:** [14_online_attention.cu](lessons/10-transformers/14_online_attention.cu); это последовательный учебный kernel, не FlashAttention. Для более сложного варианта сделай tiles, сравни против materialized reference, сравни peak memory. Изучи memory/semantic constraints, causal/padding, dropout forward/backward.

### PagedAttention, Kwon и соавторы (2023)

[Статья](https://arxiv.org/abs/2309.06180), [vLLM репозиторий](https://github.com/vllm-project/vllm). Логические позиции последовательности отображаются в physical memory blocks, вместо выделения большой непрерывной VRAM заранее. Это даёт гибкую аллокацию и переиспользование, уменьшает внутреннюю/внешнюю фрагментацию, но metadata, page granularity и isolation остаются важны. Переиспользование префикса должно учитывать scope доступа и версию модели.

**Задача:** [paged_cache.py](lessons/10-transformers/paged_cache.py) — CPU модель аллокатора. Добавь свой сценарий allocate/free/cancel так, чтобы OOM не менял state частично. Измеряй память в реальном runtime, не в тиках симулятора.

### ORCA, Yu и соавторы (OSDI 2022)

[Статья и выступление](https://www.usenix.org/conference/osdi22/presentation/yu). При генерации запроса нужно много последовательных model iterations. Планировщик может менять состав batch между этими итерациями, чтобы завершившиеся запросы освобождали место без ожидания всего первоначального пакета. Это отличает непрерывное формирование пакетов от одного статического batch.

**Задача:** сравни FIFO/static и iteration scheduler на разной длине output; [scheduler.py](lessons/14-serving/scheduler.py) и [cluster_lab.py](lessons/14-serving/cluster_lab.py). Реальный TTFT и tok/s только при живой модели.

### DistServe (2024)

[Статья](https://arxiv.org/abs/2401.09670). Prefill и decode имеют разные требования и могут мешать друг другу. Разделение на разные устройства/worker оптимизирует одновременно задержку первого токена и последующих. Стоимость — перенос KV, сеть, баланс и усложнение системы. Разделение не обязано выигрывать на одном GPU или при небольшом запросе.

**Задача:** вычисли 1GiB KV transfer по 25GB/s ≈43ms идеального времени, отдельно сериализацию и задержку. Compare same SLO and goodput, не только aggregate throughput.

### Speculative decoding, Leviathan, Kalman, Matias (2022)

[Статья](https://arxiv.org/abs/2211.17192). Быстрая draft модель предлагает несколько токенов, target модель проверяет их за один проход. Корректная вероятностная схема принимает с min(1,p(x)/q(x)), а при отказе использует остаточное распределение. Это сохраняет target distribution при соответствующих условиях, но ускорение зависит от acceptance, длины proposal и overhead. Greedy verification и probabilistic sampling — разные контракты.

**Задача:** [llm_algorithms.py](lessons/10-transformers/llm_algorithms.py), проверить точное одношаговое распределение на двух токенах, затем измерить acceptance rate в реальном engine (не считать долю accepted равной speedup).

### GPTQ, Frantar и соавторы (2022)

[Статья](https://arxiv.org/abs/2210.17323). Квантование весов после обучения с учётом второго порядка позволяет лучше учитывать влияние ошибки весов на выход слоя. Упаковка 4-bit уменьшает размер хранения, но масштабы, дополнительные метаданные, dequant, kernel path и качество важны. Не приписывай toy INT8 примеру эффективность GPTQ.

**Задача:** [15_int8.cu](lessons/09-linear-algebra/15_int8.cu); проверить максимальную ошибку, а на открытом совместимом checkpoint сравнить fixed eval/ppl, реальные bytes, prefill/decode, total latency.

## D. Кластеры и ввод моделей в эксплуатацию

### Megatron-LM и ZeRO

[Tensor parallel Megatron, 2019](https://arxiv.org/abs/1909.08053), [комбинация DP/TP/PP, 2021](https://arxiv.org/abs/2104.04473), [ZeRO, 2019](https://arxiv.org/abs/1910.02054), [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM). TP разделяет операции слоя, PP — стадии (слои), DP — примеры. ZeRO сокращает дублирование состояний обучения; это не автоматическое уменьшение всех расходов и не гарантированный speedup без bandwidth и временных буферов.

[Официальные NCCL tests](https://github.com/NVIDIA/nccl-tests) и [расшифровка algbw/busbw](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md): algorithm bandwidth = размер полезных данных/время. Bus bandwidth нормируется по типу коллективной операции и числу rank. Это не телеметрия каждой физической линии. Проверяй topology, message size и actual GPU. Нельзя считать Gloo CPU тест доказательством производительности NCCL.

**Задача:** [урок 13](lessons/13-distributed/README.md), TP matmul, 2/4 ranks, payload sweep и numbers. [Профессиональный трек](JOB_TRACK.md) — отчёт, стратегия admission/route/rollout.

## Другие учебные проекты и русские материалы

[LLM Master (youngyangyang04/llm-master)](https://github.com/youngyangyang04/llm-master) — репозиторий с совпадающим названием, ориентирован на полный LLM application lifecycle (на китайском); из него полезна структура: фундамент → RAG/agents → fine-tuning/deployment → архитектура → проект/интервью. [mlabonne/llm-course](https://github.com/mlabonne/llm-course) разделяет foundations, исследование и инженерию, много ссылок на оригинальные labs; [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch/) — архитектура, pretraining, finetuning. В этом курсе — самостоятельные русские объяснения и свои лабораторные, не перевод всего репозитория. [Отдельный LLM-раздел](LLM_ENGINEERING.md) дополняет их низкоуровневой CUDA, метриками и внедрением архитектур.

- [Русская документация Python](https://docs.python.org/ru/3/tutorial/) — язык и standard library.
- [Учебник ML ШАД Яндекса](https://contest.yandex.ru/tracks/ml/) — математика, ML, нейросети, метрики (русский).
- [Deep Learning School МФТИ (официальный репозиторий 2018–2021)](https://github.com/DLSchool/deep-learning-school) и [актуальные потоки школы](https://stepik.org/org/dlschool) — русские лекции и практические задания; старые framework примеры сверяй с актуальными docs.
- [Kubernetes на русском](https://kubernetes.io/ru/docs/concepts/) — основы оркестрации; перевод может отставать, manifests сверяй с текущим API.
- [Полный указатель документации](SOURCES.md), [метрики с примерами](METRICS.md), [словарь терминов на русском](GLOSSARY.md).
