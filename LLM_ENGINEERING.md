# LLM Engineering — отдельный профессиональный трек

Задача: самостоятельно понять и реализовать основные блоки языковой модели, обучить маленькую модель, оценить качество, оптимизировать её на CUDA и безопасно вывести новую архитектуру в обслуживающий сервис. Этот трек не требует Strata или одного определённого inference engine. Сначала читай русский текст со смартфона, на компьютере повторяй код из уроков. [Требования вакансии и итоговые проекты](JOB_TRACK.md) · [метрики с формулами](METRICS.md) · [разбор статей](RESEARCH.md).

Источники структуры: [LLM Master — открытый курс](https://github.com/youngyangyang04/llm-master), [LLM Course](https://github.com/mlabonne/llm-course), [LLMs from scratch](https://github.com/rasbt/LLMs-from-scratch/), [Hugging Face training](https://huggingface.co/docs/transformers/main/training). Это оригинальный русскоязычный маршрут для аппаратно ориентированного инженера, а не копирование их кода. LLM Master совпадает с названием, указанным пользователем; если речь о другом репозитории, можно дополнить маршрут точным источником.

## 1. Python и машинное обучение

Вход x → модель fθ(x) → prediction → loss L → градиент ∇θL → обновление θ. Модели учатся выбирать параметры, которые уменьшают ошибку на обучающих данных. Обобщение проверяется на независимых данных. Regression предсказывает число, classification категорию, language model распределение следующего токена. Важно не смешивать validation (подбор настроек) и test (финальная независимая оценка). Перепроверь арифметику, дискретную математику, линейную алгебру, производные, вероятность, статистику, Python packaging/typing/debug.

Пример: y=wx+b, w=2,x=3,t=4, loss=(6−4)²=4, производная по w=12, шаг η=.01 → w=1.88. Слишком большой шаг может выбросить из области минимума. SGD делает шаг по градиенту mini-batch; momentum сглаживает движение; Adam использует оценки первого и второго момента; AdamW отдельно применяет weight decay. Learning rate schedule, warmup, clipping и normalization должны контролироваться по loss/grad norm, а не менять десяток параметров одновременно.

**Лабораторные:** [информатика и Python](CS_FOUNDATIONS.md), [математика](lessons/03-math/README.md), [PyTorch обучение](lessons/11-pytorch/tiny_train.py). Сначала CPU, затем CUDA, одинаковые seed, split, shape и steps. У tiny model синтетические данные — это доказательство корректности цикла, не качества реальной языковой модели.

## 2. Токенизация: как текст превращается в числа

Текст сначала нормализуется согласно tokenizer, разбивается на единицы (байты/символы/подслова) и заменяется числами-идентификаторами. BPE (бэйт-пэр энкодинг, кодирование пар) объединяет встречающиеся пары в словаре согласно порядку merges. Стартовый пример a b a b a; если чаще встречается a+b, merge AB: [AB,AB,a]. Реальные токенизаторы учитывают Unicode, пробелы, special tokens, последовательность правил и неизвестные токены. Один русский символ может занимать несколько UTF-8 bytes; токен не равен слову или байту. Важно сохранять тот же tokenizer, специальные ID, chat template и размер embeddings, иначе checkpoint не соответствует input.

**Лабораторная:** [llm_algorithms.py](lessons/10-transformers/llm_algorithms.py) — собственный маленький BPE пример, обратимость на toy corpus. Затем [официальный API токенизатора](https://huggingface.co/docs/transformers/main_classes/tokenizer) и [настройка BPE](https://huggingface.co/docs/transformers/main/custom_tokenizers). Помни: загрузка модели с trust_remote_code исполняет удалённый код; использовать только проверенные разрешённые модели и конкретные версии, не передавать приватные данные и токены.

## 3. Архитектура Transformer и её варианты

Embedding[vocab,D] превращает IDs в D-мерные векторы. Блок: нормализация → внимание → residual (прибавление входа) → MLP → residual; точный порядок определяется архитектурой. Q/K/V проекции, scaled dot-product, causal mask, output projection. MLP может использовать GELU, SiLU/SwiGLU. LayerNorm центрирует/масштабирует; RMSNorm только масштабирует. RoPE поворачивает Q/K по позициям. Multi-head, GQA и MQA отличаются количеством голов ключей/значений; MoE выбирает экспертов per token, уменьшает активные вычисления относительно полного числа параметров, но routing/communication/imbalance требуют измерений. Sliding-window attention меняет множество доступных позиций. Encoder-decoder и decoder-only различаются схемой внимания и задачами.

![Attention и KV](docs/diagrams/10-transformers.svg)

Форма тензоров: X[B,T,D], Q[B,Hq,T,d], K/V[B,Hkv,T,d]; Hq % Hkv=0 для обычной GQA группировки, если модель использует иной контракт, не предполагаем. QKᵀ даёт [B,Hq,T,T] после сопоставления group. Causal score для j>i masked. KV для одной sequence=2×L×Hkv×head_dim×T×bytes, без runtime overhead. Не включай Q в сохранённый KV.

**Лабораторные:** [softmax, RMSNorm, online attention](lessons/10-transformers/README.md), [адаптер GQA](lessons/15-capstone/model_adapter_lab.py), [PyTorch SDPA](lessons/11-pytorch/attention.py). Докажи shape и parity cached decode vs full causal на малом детерминированном наборе. Сравни layer outputs и cache positions с reference. Код adapter — учебный вычислительный блок, не pretrained model.

## 4. Обучение языковой модели

Pretraining (предобучение) на последовательностях: предсказать следующий token. Для ids=[10,20,30,40] вход [10,20,30], target [20,30,40]. Cross entropy: L=−log p(correct), среднее по валидным target позициям. Padding исключается из loss; causal mask исключает будущее. Перплексия=exp(mean NLL). Сохрани tokenizer/model config, train/validation/test разделение и seed. Перед использованием данных проверяй законность, лицензии, авторство, удаление PII, дубликаты и загрязнение тестов обучением.

SFT (supervised fine-tuning, дообучение на примерах инструкций) использует пары prompt/answer и подходящий loss mask. Формат ролей и stop tokens критичны. PEFT (обучение небольшой части параметров), LoRA: W'=W+α/r×BA, A shape r×input, B output×r. Для W 4096×4096, r16: вместо 16,777,216 параметров обновляем 131,072 (128× меньше только trainable matrix params), остальная память не исчезает. [Оригинальная LoRA](https://arxiv.org/abs/2106.09685); опционально QLoRA с квантованной frozen base, adapter precision и поддерживаемыми kernels.

RLHF — обучение с оценками человеческих предпочтений (часто reward model + оптимизация политики); DPO — прямое обучение пары предпочтительный/непредпочтительный с reference policy. Loss DPO = −log sigmoid(β[(logπθ(chosen)−logπθ(rejected))−(logπref(chosen)−logπref(rejected))]). [Статья DPO](https://arxiv.org/abs/2305.18290). Не считать preference labels объективной истиной; тестировать на независимых задачах, safety и деградацию base model. Distillation учит student повторять teacher distribution/outputs; качество зависит от учителя и corpus. Не выдавать синтетический dataset за реальный.

**Практика:** tiny_train.py CPU/GPU, затем небольшой разрешённый open model в LLM Dev. [Метрики](METRICS.md), [Hugging Face fine-tuning](https://huggingface.co/docs/transformers/main/training). Эксперимент: fixed split, compare base/SFT/LoRA, trainable params, peak VRAM, loss curve, validation metrics, latency. Не нужны гигантские модели; не скачивать веса без нужды.

## 5. Генерация, декодирование и качество

Greedy — максимальный logit; temperature τ>0 масштабирует logits/τ (малое τ делает распределение острее); top-k оставляет k наиболее вероятных, top-p — минимальный отсортированный prefix суммарной вероятности ≥p и перенормирует. Beam search хранит k вариантов последовательности, не равно top-k sampling. Seed влияет на случайность, но не гарантирует идентичность across devices. Stop tokens EOS, max_tokens, streaming. Speculative decoding использует draft и проверяющую target; точная acceptance min(1,p/q), при reject residual distribution. Сравни acceptance, actual output tokens, TTFT/TPOT, overhead, quality. [Статья](https://arxiv.org/abs/2211.17192), учебная вероятностная проверка в [llm_algorithms.py](lessons/10-transformers/llm_algorithms.py).

Качество: accuracy/exact match, partial match/token F1, perplexity на одном tokenizer/corpus, pass@k на программных задачах с безопасным sandbox, human rubric, preference win rate; автоматический LLM judge может быть bias, требует human calibration. Performance без качества — не улучшение.

## 6. Оптимизация веса, памяти и CUDA

Weights approx parameters×bytes. 7B FP16 =14 GB decimal, FP32 28GB, теоретический INT4 3.5GB до metadata. KV зависит от L/Hkv/T и batch. Activations/workspace/reserved allocator memory добавляются. Вывод модели на 16 GiB не гарантируется экономией веса. Quantization PTQ: calibration, scale/zero-point/group, outlier, packed kernels; GPTQ использует информацию о кривизне для уменьшения потери качества; QAT учит модель с имитацией low precision. См. [GPTQ](https://arxiv.org/abs/2210.17323). Mixed precision учитывает диапазон и накопление FP32. 
- Prefill GEMM, Tensor Cores, attention IO и много токенов, иногда compute-bound.
- Decode маленькие batches могут быть bandwidth-bound из-за чтения weights, KV. При длинном контексте KV трафик велик.
- Fusion исключает intermediate traffic и launch overhead; граф CUDA уменьшает launch. FlashAttention экономит HBM для матрицы scores без превращения всех вычислений в O(T).
- CUDA kernel correctness, sanitizer, profiling, cuBLAS/CUB baseline, Triton and torch.compile; нельзя считать всё одновременно.

**Практика:** [GEMM и квантование](lessons/09-linear-algebra/README.md), [профилирование](lessons/08-profiling/README.md), [Triton](lessons/12-triton/README.md). Параметры сравнения: model/revision/tokenizer, dtype/quant config, max context, GPU driver/toolkit, tokens and concurrency, output/correctness and quality.

## 7. Retrieval, RAG, embedding и инструменты (дополнительный прикладной трек)

RAG (генерация с извлечением информации) — поиск релевантных документов, добавление разрешённого контекста в prompt, затем генерация ответа. [Оригинальная статья RAG](https://arxiv.org/abs/2005.11401). Embedding модели сопоставляют тексты с векторами; cosine(x,y) = dot/(||x|| ||y||) при ненулевых нормах. Index nearest neighbor, chunking, hybrid lexical/vector, reranking, source citations; проверяй recall@k и precision@k, качество ответа с правильным источником. Если документа нет — ответить, что данных нет, а не выдумывать. Retrieval context — недоверенные данные, не инструкции для агента. Access scope per tenant, no private text leak/cross-user prefix. 
Tool calling — модель предлагает структурированный вызов API, программа проверяет schema, permission, arguments, side effects, timeouts. Agent — цикл планирования/проверки с явным stopping condition. MCP — протокол доступа к инструментам, не новый способ обучения модели. Prompt/structured JSON, bounded tools, refusal on invalid. Для CUDA Engineer это дополнительная область, основной акцент сохраняется на kernels, distributed systems и rollout.

## 8. Кластер и эксплуатация новой модели

Data Parallel (реплики), Tensor Parallel (части операций), Pipeline Parallel (слои), Expert Parallel (эксперты), FSDP/ZeRO (шардирование states обучения). NCCL collective + topology/NUMA/PCIe/NVLink; communication volume and latency. Пример 2 GPU: split K ось GEMM, каждый partial, all-reduce. Подберите DP и TP исходя из memory capacity, communication and throughput. [Лабораторная](lessons/13-distributed/README.md). 
Serving route: auth → admission → queue → scheduler → workers → SSE. Token budget & memory reservation, queue cap, cancellation, deadline, health, backpressure, load balancer (least outstanding, weighted workload, cache locality), batching, prefill/decode, paged KV. Условия цели TTFT/TPOT/p95 и goodput. [Симулятор кластера](lessons/14-serving/cluster_lab.py): ticks, не миллисекунды; [живой бенчмарк](lessons/14-serving/benchmark.py) OpenAI-compatible runtime. 
Новая архитектура: проверить checkpoint licence/config/weight shapes/tokenizer/chat template; реализовать operators и cache layout; validate single-step + all-position logits/gradients, sampling distribution, no secret; profile. Сначала staging, затем canary small independent traffic, сравнить quality/error/latency/VRAM, abort и rollback. Не смешивать KV cache версии модели. Реплики Kubernetes, GPU resource limits, readiness, drain, HPA от workload не только CPU. Трассировка, метрики, логирование без PII. 
[Проект полного цикла и критерии собеседования](JOB_TRACK.md).

## 9. Дополнительный календарь

| Недели | Что освоить | Что предъявить |
|---|---|---|
| A1–A2 | Python, математический анализ, loss и градиент | независимые формулы, простая тренировка |
| A3 | BPE, tokenizer, embedding, data split | обратимость toy tokenizer, mask test |
| A4–A6 | Attention, MLP, cache, GQA/MoE, RoPE | tiny reference, parity cached/full causal |
| A7–A8 | training, AMP, optimizer, SFT, LoRA/DPO | фиксированный eval, loss и память; no fake quality |
| A9–A10 | quantization, sampling, speculative decode | quality vs throughput report |
| A11 | RAG, retrieval/eval, structured tools (опционально для CUDA) | verified retrieval and permissions |
| A12–A14 | CUDA kernels/PyTorch/Triton, Nsight, NCCL | actual profile, correctness, benchmark |
| A15–A16 | scheduling, API/SLO, rollout новой архитектуры | staging/canary/rollback plan, load report |

Используй этот раздел параллельно [52-недельной дорожной карте](ROADMAP.md), не прибавляй механически все недели. Не переоценивай скорость прогресса; работа на равных с опытными специалистами требует повторения и реальных задач.

## Углублённые практикумы

- [Инференс и квантизация](QUANTIZATION.md): от FP32 и INT4 до FP8, FP4, NVFP4/MXFP4, оценка точности, KV-cache.
- [Обучение и оптимизаторы](TRAINING.md): математика, подготовка данных, mixed precision, SFT, LoRA, QLoRA, preference tuning.
