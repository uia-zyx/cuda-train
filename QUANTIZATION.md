# Квантование и современные форматы инференса: от битов до NVFP4

**Квантование (quantization, кванта́йшн)** — представление чисел более компактным набором значений. Инференс — выполнение уже обученной модели. Не путай формат данных (как кодируется одно число), алгоритм создания весов (RTN/GPTQ/AWQ/QAT) и kernel/backend (как реально вычисляет GPU). Сжатая модель не обязательно работает быстрее. Доказательство — независимый отчёт о качестве, VRAM, пропускной способности и времени.

## 1. Как число хранится в компьютере

Для float обычная нормальная форма: знак s, порядок e, дробная часть f. Значение (−1)^s × 2^(e−bias) × (1+f/2^m) при нормальном exponent. Для вырожденных exponent/subnormals/Inf/NaN правила формата другие. FP32 — 1 знак, 8 exponent, 23 fraction; FP16 — 1+5+10; BF16 — 1+8+7. Bias=127/15/127 соответственно. FP16 нормальный минимум 2^-14 и max65504; BF16 сохраняет диапазон порядка FP32 при меньшем precision. Мантисса/fraction определяет плотность представимых значений в одном интервале exponent; exponent задаёт диапазон. Не путай абсолютную ошибку, относительную и ошибку накопления.

| Формат | Биты/поля | Смысл и область |
|---|---|---|
| FP64 | 64, 1+11+52 | точные reference/научные расчёты; обычно не inference LLM |
| FP32 | 32, 1+8+23 | базовый эталон, master weights/accumulation |
| TF32 | input FP32 с сокращённой точностью (10 fraction) на поддерживаемом матричном пути | не отдельное универсальное хранилище 19-битных тензоров; режим вычисления, проверять backend |
| BF16 | 16, 1+8+7 | обучение/inference с широким диапазоном |
| FP16 | 16, 1+5+10 | обучение/inference, осторожно с overflow/underflow |
| FP8 E4M3 | 1+4+3 | например E4M3FN max448, конечный вариант без Inf; scales важны |
| FP8 E5M2 | 1+5+2 | широкий диапазон, меньше fraction; IEEE-like max57344, Inf/NaN |
| FP6 E3M2, E2M3 | 6 | промежуточная точность в block formats; доступность kernel проверять |
| FP4 E2M1 | 1+2+1 | не INT4: нелинейные уровни величины 0,0.5,1,1.5,2,3,4,6 со знаком |
| INT8 | 8 | целые коды −128…127; scale/zero-point |
| INT4 | 4 | целые signed коды −8…7; symmetric recipes могут выбрать −7…7 |
| NF4 | 4 | 16 кодовых значений, рассчитанных для нормального распределения; не E2M1 и не INT4 |

FP8 существуют разные варианты (FN/FNUZ и др.), нельзя выбирать таблицу по строке «FP8» без определения кодировки. Матрицы обычно используют low precision inputs, но FP32/другая accumulation precision и output dtype задаются отдельно. Веса, активации, градиенты, KV cache, intermediates, optimizer states — разные тензоры и форматы.

## 2. Целочисленное квантование — вычисли руками

Symmetric: amax=max(|xᵢ|), qmax=127 (INT8) или7 (симметричный INT4), s=amax/qmax, qᵢ=clip(round(xᵢ/s),−qmax,qmax), x̂ᵢ=s×qᵢ. Если amax=0, выбери положительный scale, не дели на ноль. При x=[−1,0.3,1], INT4 scale=1/7≈0.142857, q=[−7,2,7], dequant=[−1,0.2857,1]; max error≈0.0143. Без clipping nearest rounding ошибка элемента ≤s/2. 
Asymmetric: s=(max−min)/(qmax−qmin), z=round(qmin−min/s) ограниченный диапазоном; q=clip(round(x/s)+z), x̂=s(q−z). При all equal выбери явный контракт constant/scale. Возможны per-tensor, per-channel, group-wise scales. 32/64/128 — примеры групп, не универсальная настройка. Меньшая группа даёт больше metadata, но лучше подстраивается под outliers (выбросы).

W4A16: веса 4-bit, активации 16-bit. W8A8 — веса и активации 8-bit. W4A8, W4A4, mixed precision — конкретный backend/format. Weight-only quantized kernel может unpack/dequantize веса перед FP16/BF16 matmul; реальный FP4 multiply не следует из формата checkpoint. Dynamic activation scales считаются во время выполнения, static требуют calibration. KV cache тоже может иметь INT8/FP8/другой формат: проверяй качество длинного контекста и backend.

## 3. FP4, MXFP4 и NVFP4 — в чём настоящая разница

**FP4 E2M1** — одно 4-битное число. Для положительного знака три низких бита кодируют последовательность 0, .5, 1, 1.5, 2, 3, 4, 6. Отрицательные уровни используют знак. Шаг не одинаков везде: между 0 и .5 полшага, между 4 и 6 — два. Код 0 и negative zero могут отличаться по знаку; математически оба нули. Нет произвольного числа 0.3 без масштабирования. Packed bytes: два 4-битных кода в одном байте. Например low nibble=3 (1.5), high nibble=6 (4): byte 0x63; порядок нибблов зависит от формата файла/kernel.

**MXFP4** — формат OCP Microscaling: 32 FP4 E2M1 elements делят 8-битный E8M0 scale (степень двух), не sign/mantissa обычного FP8. Пример recipe: s=2^ceil(log₂(amax/6)), затем FP4 round-even/saturate значения x/s, декодирование s×q. Конкретный стандарт описывает encoding и ограничения; исследуй выбранный backend. При x block max=10, amax/6≈1.667, scale=2, x/2=5, nearest FP4 4 или6, при nearest-even выбрана кодовая граница по правилу ties. E2M1 levels не линейны. Теоретический размер: 32×4+8=136 bit, то есть 4.25 bit/value до упаковки, padding и заголовков.

**NVFP4** — NVIDIA block-scaled FP4: те же значения E2M1, но обычно 16 элементов делят FP8 E4M3 block scale, плюс один FP32 global scale на тензор. Реконструкция вида x̂=q×s_block×s_global (в некоторых API global scale задаётся reciprocal, тогда деление; всегда читать контракт). Dual scaling даёт более гибкие уровни, чем power-of-two-only scale. 16×4+8=72 bit=4.5 bit/value + 32-bit global scale/tensor; layout padding и alignment добавят overhead. При втором уровне условные global=0.1, block=2, код 4 → значение 0.8. Это арифметика, не байты реального swizzled GEMM. 
В NVIDIA Transformer Engine training recipes могут использовать 2D 16×16 weight scales, случайное преобразование Hadamard для outliers, stochastic rounding для уменьшения bias и отдельные high precision sensitive layers. Не все recipes доступны на всех устройствах/Toolkit. Транспонированные блоки могут требовать пересчёта scales из исходной точности, а не double quantization. 
**Источники:** [OCP MX specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), [NVIDIA Transformer Engine NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html), [cuDNN BlockScaling](https://docs.nvidia.com/cudnn/operations/BlockScaling/), [FP8/FP4 primer](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html).

### Аппаратная совместимость
A40 — Ampere (sm_86): FP32/TF32/FP16/BF16, INT8 и некоторые weight-only pathways; без native FP8/FP4 Tensor Core path. RTX 4060 — Ada (sm_89): поддержка FP8 в определённых библиотеках и конфигурациях; нет native NVFP4. Hopper — FP8, но не нативный NVFP4. Blackwell — аппаратно ориентированные block-scaled форматы FP4 при соответствующем железе/API, разные архитектуры и recipes имеют разные требования. [Матрица Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html), [vLLM quantization](https://docs.vllm.ai/en/latest/features/quantization/) и [выбор LLM Compressor scheme](https://docs.vllm.ai/projects/llm-compressor/en/latest/steps/choosing-scheme/) меняются по версиям: проверяй конкретную установленную версию. На неподдерживаемом GPU checkpoint может быть загружен через weight-only/де-квантование или отклонён; не называй fallback нативным FP4. CUDA Toolkit 12.8 сам по себе не даёт любую FP4 recipe и не добавляет аппаратные Tensor Cores старой карте. Для изучения числовой математики GPU не нужен.

## 4. Алгоритмы квантования: что именно делает каждый

| Метод | Принцип и нужные данные | Практический риск/проверка |
|---|---|---|
| RTN (round to nearest) | nearest rounding с масштабом, простой baseline | качество падает из-за outliers; compare |
| Calibration | собирает типичные активации, amax/histograms на representative data | не обучай по test set, distribution shift |
| GPTQ | поэтапное weight-only PTQ с информацией второго порядка и error compensation | требуется калибровка и compatible kernel layout |
| AWQ | activation-aware scales выделяют значимые каналы весов, low-bit weight quant | измерить quality, не просто вес |
| SmoothQuant | перенос части сложности quantization от activation outliers в веса с согласованным масштабом | сохранить математику до rounding |
| NF4 / QLoRA | нелинейное распределение кодов, frozen low-bit base + trainable adapters | не равно FP4 matmul; optimizer/activations ещё занимают память |
| QAT | имитация quant/dequant в ходе обучения, STE/специальные градиенты | качество и stability, не все ops low-bit; training expensive |
| FP8 current / delayed scaling | scale от текущего amax или его истории | outliers и saturations, history overflow; sensitive ops higher precision |
| Block-scaled FP8/FP4 | независимые scales на небольших блоках | scales alignment, transpose, hardware & kernel match |
| GGUF mixed Q4/Q5/Q8 | контейнер модели может иметь разные quant schemes по layers | читается конкретным engine, не универсальный формат GPU matmul |
| KV quantization | низкоточное хранение K,V отдельно от weights | деградация длинного контекста; page layout and attention backend |
| 2:4 structured sparsity | разреженные группы весов для подходящего hardware (не квантование) | реально оптимизированное sparse kernel, качество и формат |

Первоисточники: [GPTQ](https://arxiv.org/abs/2210.17323), [AWQ](https://arxiv.org/abs/2306.00978), [QLoRA](https://arxiv.org/abs/2305.14314), [LLM Compressor schemes](https://docs.vllm.ai/projects/llm-compressor/en/latest/steps/choosing-scheme/). [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM), [vLLM](https://github.com/vllm-project/vllm), [llama.cpp](https://github.com/ggml-org/llama.cpp), [SGLang](https://github.com/sgl-project/sglang), [CUTLASS](https://github.com/NVIDIA/cutlass) — исследуй поддержку форматов на конкретной версии, не переноси команды между несовместимыми реализациями.

## 5. Практика с нуля на компьютере

1. Без GPU запусти [quantization_lab.py](lessons/09-linear-algebra/quantization_lab.py). Он кодирует/декодирует E2M1, pack/unpack, symmetric INT4, учебный MX power-of-two scale и иллюстративный NVFP4 2-level scale. Это CPU reference арифметики, **не аппаратный swizzled формат, не GPU kernel и не реализация production quantizer**.
2. Запусти [15_int8.cu](lessons/09-linear-algebra/15_int8.cu), сравни значения и ошибку. Учебный quant/dequant не GEMM. Добавь per-group INT4, CPU oracle, хвост и нулевой блок.
3. Подбери маленький открытый checkpoint с разрешённым storage; базовый FP16/BF16, quant variants supported runtime. Сохрани exact model revision/tokenizer, calibration sample and license, group size/dtype, runtime version and GPU. Не нужно скачивать огромные модели. Проверяй форматы и инструкции в документации конкретного runtime перед запуском. 
4. Compare quality: loss/perplexity same corpus/tokenizer, task accuracy/val outputs, logits numerical parity там, где expected. Compare allocated/peak VRAM, prefill/decode, tok/s, p95 TTFT, TPOT, actual errors. Измерь 1/2/4/8 clients с фиксированной длиной. Формат "меньше" без speed/quality proof недостаточен.
5. Если GPU не поддерживает NVFP4, не пытайся подменить compute-capability или драйвер. Изучи arithmetic simulator и примеры официального backend, native FP4 measurement — только на supported GPU.

## 6. Современный инференс шире квантования
- Fused attention/MLP, FlashAttention (IO-aware), optimized GEMM/GEMV, CUDA Graphs и persistent workers.
- Prefill vs decode, chunked prefill, continuous batching, paged KV/prefix cache, compression of KV, GQA/MQA/MLA (latent KV architecture, не просто низкобитный storage), speculative decoding, prompt/decode separation.
- MoE grouped GEMM и expert parallel/high-low precision, model parallel и CPU offload (I/O bottleneck), prefix locality-aware routing and bounded admission. 
- Quality vs speed vs memory vs power, kernels + network + scheduler; не сравнивай только скорость kernel. [LLM Engineering](LLM_ENGINEERING.md), [профессиональный трек](JOB_TRACK.md), [метрики](METRICS.md).

### Самопроверка
- Как вычислить FP16 max65504? Почему BF16 шире? 
- Чем 4-bit weight-only отличается от W4A4? Почему NVFP4 требует двух scales?
- Сколько bytes у 32 MXFP4 значений до padding? (17 bytes). У 16 NVFP4? (9 bytes + global amortized).
- Почему FP4 x=0.3 может стать 0 или 0.5 без scales? Как меняется rounding error в блоке?
- Как проверить реальный FP4 Tensor Core path против fallback? Ответ: аппаратная capability, kernel profiler/actual runtime diagnostics, dtype, code path, сравнение correctness+speed. 
