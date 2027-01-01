# Реальные источники, репозитории и чтение

Источники — документация владельцев инструментов, а не случайные блоги. Курс реализует оригинальные учебные упражнения вместо копирования библиотечных исходников. При переносе стороннего кода соблюдай его лицензию, фиксируй версию/commit и авторство.

| Что читать / изучать | Зачем | Урок |
|---|---|---|
| [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) | execution model, memory, synchronization, streams | 4–9 |
| [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) | APOD, memory, profiling, transfers | 5–9 |
| [CUDA Compiler Driver (nvcc)](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html) | архитектуры, параметры компиляции | 1+ |
| [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/index.html) | API and return codes | 4+ |
| [CUDA Samples](https://github.com/NVIDIA/cuda-samples) | runnable vendor examples; select matching tag/Toolkit | 4–9 |
| [NVIDIA CCCL](https://github.com/NVIDIA/cccl) | Thrust/CUB, scans and reductions | 6 |
| [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) | official GEMM baseline and data layouts | 9 |
| [CUTLASS](https://github.com/NVIDIA/cutlass) | kernels, layouts, examples and profiler | 9+ |
| [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/) | timeline, overlap, CPU/GPU bottlenecks | 7–8 |
| [Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html) | kernel metrics, roofline | 8 |
| [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) | memcheck, racecheck, synccheck, initcheck | 4+ |
| [PyTorch operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html) | dispatcher, opcheck, autograd | 11 |
| [PyTorch official extension examples](https://github.com/pytorch/extension-cpp) | packaging and integration | 11 |
| [PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html) | process groups, collectives | 13 |
| [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/) | vector, softmax, GEMM, autotuning | 12 |
| [NCCL user guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage.html) / [NCCL tests](https://github.com/NVIDIA/nccl-tests) | collectives / benchmark | 13 |
| [FlashAttention paper](https://arxiv.org/abs/2205.14135) / [implementation](https://github.com/Dao-AILab/flash-attention) | online softmax, IO-aware tiling | 10/advanced |
| [Attention is All You Need](https://arxiv.org/abs/1706.03762) | transformer structure | 10 |
| [vLLM](https://github.com/vllm-project/vllm) / [docs](https://docs.vllm.ai/en/latest/) | LLM serving, batching, KV | 14 |
| [SGLang](https://github.com/sgl-project/sglang) / [docs](https://docs.sglang.ai/) | alternative inference runtime | 14 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | C/C++ local inference and quantization | 14 |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | TensorRT backend, production examples | advanced |
| [C++ reference](https://en.cppreference.com/w/) | semantics of C++ types and containers | 2 |

Real source code reading procedure: pick one released tag compatible with hardware, build an existing example, locate the kernel and CPU or test reference, check shape/dtype, run profiler, change one isolated parameter, publish reproducible findings (not upstream PR unless requested). Do not use proprietary weights or untrusted scripts; no need to run anything from unknown forks.

## Vacancy-based targets
- [CUDA Engineer GigaChat](https://getmatch.ru/vacancies/36049-cuda-engineer-gigachat) — low-level GPU/inference.
- [LLM Research Engineer](https://getmatch.ru/vacancies/33685-senior-research-engineer-llm-pretraining) — training, math, experiments.
- [Senior MLOps/DevOps LLM](https://getmatch.ru/vacancies/33886-senior-mlops-devops-engineer-llm) — inference infrastructure.
These are examples found on 2027-01-01. Listings can close; course requirements are not a promise of hiring.

## Начни с русских материалов

| Тема | Русский первоисточник / курс | Что именно читать |
|---|---|---|
| Python | [Документация Python на русском](https://docs.python.org/ru/3/tutorial/) | типы, функции, классы, исключения, модули, виртуальная среда |
| Python точные semantics | [Справочник языка на русском](https://docs.python.org/ru/3/reference/) | модель данных, expressions, functions, iterator/grammar |
| Алгоритмы | [Учебник Яндекса по алгоритмам](https://education.yandex.ru/handbook/algorithms/article/chemu-vi-nauchilis-thee) | сложность, массивы, поиск, сортировки, графы |
| ML и DL | [Учебник по машинному обучению ШАД](https://contest.yandex.ru/tracks/ml/) | метрики, вероятностная постановка, нейросети, Transformer |
| Deep Learning | [Официальный курс Deep Learning School МФТИ](https://github.com/DLSchool/deep-learning-school), [потоки школы на Stepik](https://stepik.org/org/dlschool) | нейросети, обучение, обработка текста; старые версии API сверяй |
| Kubernetes | [Русские концепции Kubernetes](https://kubernetes.io/ru/docs/concepts/), [практические основы](https://kubernetes.io/ru/docs/tutorials/kubernetes-basics/) | Pods, Deployment, Service, scheduler, resources; перевод может отставать |

Документация CUDA, NCCL, Triton и зрелые научные статьи обычно публикуются по-английски. Не нужно выучить язык прежде работы: в курсе [термины и русский смысл](GLOSSARY.md), короткие самостоятельные конспекты [научных статей](RESEARCH.md), наглядные примеры и ссылки. В переводчике сохраняй имена API, исходный код и единицы измерения без перевода; для синтаксиса сверяй оригинал.

## Что открыть по этапам, включая исходники ядра

| Урок | Документация / реальный код | Цель |
|---|---|---|
| 01–02 | [Python RU](https://docs.python.org/ru/3/tutorial/), [C++ reference](https://en.cppreference.com/w/), [MIT Computation Structures](https://ocw.mit.edu/courses/6-004-computation-structures-spring-2009/pages/syllabus/), [OSTEP](https://pages.cs.wisc.edu/~remzi/OSTEP/) | язык, компиляция, CPU/RAM, потоки и адреса |
| 03 | [MIT Mathematics for CS](https://ocw.mit.edu/courses/6-1200j-mathematics-for-computer-science-spring-2024/), [MIT Algorithms](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/) | логика, индукция, сложность |
| 04 | [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/), [nvcc](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html), [CUDA Samples](https://github.com/NVIDIA/cuda-samples) | сетка, индексы, kernel launch, qualifiers |
| 05 | [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) | память, трафик, bank conflicts |
| 06 | [CUDA Samples reduction/scan](https://github.com/NVIDIA/cuda-samples/blob/master/cpp/2_Concepts_and_Techniques/README.md), [CCCL/CUB](https://github.com/NVIDIA/cccl/blob/main/docs/cub/developer_overview.rst) | иерархические примитивы |
| 07 | [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/index.html), [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) | stream/event/graph, lifetime |
| 08 | [Roofline paper](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html), [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/), [Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html), [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) | bottleneck, correctness, latency |
| 09 | [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html), [CUTLASS efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html), [CUTLASS examples](https://github.com/NVIDIA/cutlass/tree/main/examples) | GEMM/Tensor Core, shapes и dtype |
| 10 | [Transformer](https://arxiv.org/abs/1706.03762), [RMSNorm](https://arxiv.org/abs/1910.07467), [RoPE](https://arxiv.org/abs/2104.09864), [GQA](https://arxiv.org/abs/2305.13245), [FlashAttention](https://arxiv.org/abs/2205.14135) | архитектуры, attention и cache |
| 11 | [PyTorch operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html), [extension-cpp](https://github.com/pytorch/extension-cpp), [mixed precision paper](https://arxiv.org/abs/1710.03740) | Python/C++/CUDA interop и gradients |
| 12 | [Triton paper](https://research.ibm.com/publications/triton-an-intermediate-language-and-compiler-for-tiled-neural-network-computations), [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/) | vector, softmax, blocked matmul |
| 13 | [NCCL guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage.html), [NCCL tests](https://github.com/NVIDIA/nccl-tests), [Megatron](https://arxiv.org/abs/2104.04473), [ZeRO](https://arxiv.org/abs/1910.02054) | collective и model parallel |
| 14 | [PagedAttention](https://arxiv.org/abs/2309.06180), [ORCA](https://www.usenix.org/conference/osdi22/presentation/yu), [DistServe](https://arxiv.org/abs/2401.09670), [vLLM code](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang), [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | планировщики, кэш, нагрузка |
| 15 | [Speculative decoding](https://arxiv.org/abs/2211.17192), [GPTQ](https://arxiv.org/abs/2210.17323), [LLMs from scratch](https://github.com/rasbt/LLMs-from-scratch/) | самостоятельное внедрение новой модели |

Путь изучения каждого исходника: прочитай [разбор научной идеи](RESEARCH.md), открой исходник/README официального репозитория и его тесты, выбери release под своё оборудование, повтори небольшой эксперимент на компьютере. С телефона достаточно прочитать русское объяснение, ответить на вопросы и разобрать код.

## Современные числовые форматы и обучение

- [NVIDIA Transformer Engine FP8/FP4 primer](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html), [NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html), [матрица поддержки](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html).
- [OCP MX](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), [vLLM quantization](https://docs.vllm.ai/en/latest/features/quantization/).
- [PyTorch optim](https://docs.pytorch.org/docs/stable/optim.html), [Hugging Face training](https://huggingface.co/docs/transformers/main/training). Все формулы и задания: [QUANTIZATION](QUANTIZATION.md) и [TRAINING](TRAINING.md).
