# Практикум: порядок запуска

Все примеры написаны для обучения и содержат проверки, эталоны или ясные ограничения. CUDA требует физического NVIDIA GPU. Пример без Nvidia запускает только CPU программы; не маскирует отсутствие GPU.

| № | Пример | Смысл |
|---:|---|---|
| 1 | [01_raii.cpp](examples/cpp/01_raii.cpp) | lifetime, move, RAII |
| 2 | [02_parallel.cpp](examples/cpp/02_parallel.cpp) | host threads, хвост |
| 3 | [03_layout.cpp](examples/cpp/03_layout.cpp) | индексация матриц |
| 4 | [reference.py](examples/python/reference.py) | 9 независимых математических оракулов |
| 5 | [01_index.cu](examples/cuda/01_index.cu) | grid/block/thread, 8 shapes |
| 6 | [02_vector.cu](examples/cuda/02_vector.cu) | grid-stride, память и bandwidth |
| 7 | [03_fusion.cu](examples/cuda/03_fusion.cu) | две стадии и fused kernel |
| 8 | [04_transpose.cu](examples/cuda/04_transpose.cu) | naive и shared-padded transpose |
| 9 | [05_reduce.cu](examples/cuda/05_reduce.cu) | двухстадийная сумма |
| 10 | [06_histogram.cu](examples/cuda/06_histogram.cu) | global/shared atomic, uniform/skew |
| 11 | [07_scan.cu](examples/cuda/07_scan.cu) | inclusive scan одного блока |
| 12 | [08_streams.cu](examples/cuda/08_streams.cu) | pinned memory, 2 streams |
| 13 | [09_graph.cu](examples/cuda/09_graph.cu) | graph capture/replay |
| 14 | [10_gemm.cu](examples/cuda/10_gemm.cu) | naive/shared/cuBLAS+CPU oracle |
| 15 | [11_fp16.cu](examples/cuda/11_fp16.cu) | cuBLAS FP16/FP32 |
| 16 | [12_softmax.cu](examples/cuda/12_softmax.cu) | stable softmax, tails |
| 17 | [13_rmsnorm.cu](examples/cuda/13_rmsnorm.cu) | block RMSNorm |
| 18 | [14_online_attention.cu](examples/cuda/14_online_attention.cu) | causal recurrence vs materialized reference |
| 19 | [15_int8.cu](examples/cuda/15_int8.cu) | symmetric quant/dequant, error bound |
| 20 | [paged_cache.py](examples/python/paged_cache.py) | simulator of block allocation and eviction |
| 21 | [scheduler.py](examples/python/scheduler.py) | token-step queue simulator |
| 22 | [attention.py](examples/torch/attention.py) | PyTorch SDPA vs naive |
| 23 | [tiny_train.py](examples/torch/tiny_train.py) | actual training loop on synthetic tokens |
| 24 | [custom_op.py](examples/torch/custom_op.py) | CPU/CUDA dispatcher and backward |
| 25 | [kernels.py](examples/triton/kernels.py) | Triton add/softmax/RMSNorm |
| 26 | [matmul.py](examples/triton/matmul.py) | rectangular GEMM |
| 27 | [collectives.py](examples/distributed/collectives.py) | actual Gloo/NCCL collectives and TP |
| 28 | [benchmark.py](examples/serving/benchmark.py) | real streaming LLM throughput |

```bash
make cpu-test python-test
make cuda-test ARCH=86
# or individually:
./build/cuda/02_vector
./build/cuda/10_gemm
```

For reproducible experiments redirect command stdout into an output folder, e.g.
```bash
mkdir -p reports
nvidia-smi > reports/gpu.txt
nvcc --version > reports/toolkit.txt
./build/cuda/10_gemm | tee reports/gemm.txt
```
For profiling run Nsight separately from performance benchmarking. For CUDA extensions, Triton and serving see lessons 10–13; they require locally installed matching packages and GPU. No actual model weights bundled. No automatic download of huge models.

**Real-world equivalents:** vector fusion → activation/residual kernels; transpose → layout conversion; reduction/softmax → attention distributions; GEMM → linear layers; RMSNorm/RoPE → Transformer; streams/graphs → serving overhead; quantization → weight memory; collective → tensor parallel; streaming benchmark → latency under concurrent users. These labs are deliberately small, not drop-in faster production libraries.
