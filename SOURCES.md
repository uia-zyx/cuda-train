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
