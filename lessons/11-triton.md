# 11 · Triton: kernels на Python DSL
[← PyTorch](10-pytorch.md) · [Multi-GPU →](12-distributed.md)

Triton JIT компилирует kernel; program_id подобен индексу программы/tile, tl.arange создаёт вектор логических индексов. Маски предотвращают OOB при неполных tiles. tl.load/store, tl.sum/max, tl.dot; dtype и fp32 accumulator задаются явно. Softmax fusion уменьшает число global roundtrips. Не каждый row помещается в SRAM и не каждый shape эффективен: bounded shapes, multi-stage strategy или библиотечный fallback.

Установи совместимый Triton для Linux и версии torch, следуя [официальному Getting Started](https://triton-lang.org/main/getting-started/installation.html). Пакет/драйвер/архитектура должны подходить; не релизим фиксированный wheel без проверки.
```bash
python examples/triton/kernels.py
python examples/triton/matmul.py
```
[kernels.py](../examples/triton/kernels.py) addition, stable softmax, RMSNorm с хвостами 33/513/1027. [matmul.py](../examples/triton/matmul.py) blocked fp16 dot/FP32 out, masks в M,N,K.
**Задачи:** добавь параметр num_warps, BLOCK и sweep через triton.testing.do_bench; autotune с ключом размеров, не подменяй timing compilation. Напиши fused bias+GELU и сравни с torch.compile. Попробуй разные BLOCK_M/N/K для GEMM.
**Gate:** сравнение с oracle, loss tolerance, compile warmup отдельно, реальные performance counters, умеешь объяснить, когда CUDA C++ лучше DSL.
