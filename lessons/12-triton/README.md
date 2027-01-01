# Урок 12 · Triton: kernels на Python DSL

**Начни здесь:** [объяснение простыми словами](START_HERE.md). Не пропускай вводный этап.

[← PyTorch](../11-pytorch/README.md) · [Multi-GPU →](../13-distributed/README.md)


**Полный урок:** [подробное объяснение и математика](DEEP_DIVE.md) · [математический пример](math_lab.py) · [вопросы собеседования](QUESTIONS.md) · [ответы](ANSWERS.md).

[Наглядные схемы](VISUAL.md) · [Термины по-русски](TERMS.md) · [Подробный разбор исходников](CODE_GUIDE.md) · [Практика и самопроверка](PRACTICE.md) · [Общий маршрут](../../PLAN.md)

Команды в теории запускай из корня репозитория. Чтобы запускать только этот урок из его папки, используй `make run`.

Triton JIT компилирует kernel; program_id подобен индексу программы/tile, tl.arange создаёт вектор логических индексов. Маски предотвращают OOB при неполных tiles. tl.load/store, tl.sum/max, tl.dot; dtype и fp32 accumulator задаются явно. Softmax fusion уменьшает число global roundtrips. Не каждый row помещается в SRAM и не каждый shape эффективен: bounded shapes, multi-stage strategy или библиотечный fallback.

Установи совместимый Triton для Linux и версии torch, следуя [официальному Getting Started](https://triton-lang.org/main/getting-started/installation.html). Пакет/драйвер/архитектура должны подходить; не релизим фиксированный wheel без проверки.
```bash
python lessons/12-triton/kernels.py
python lessons/12-triton/matmul.py
```
[kernels.py](kernels.py) addition, stable softmax, RMSNorm с хвостами 33/513/1027. [matmul.py](matmul.py) blocked fp16 dot/FP32 out, masks в M,N,K.
**Задачи:** добавь параметр num_warps, BLOCK и sweep через triton.testing.do_bench; autotune с ключом размеров, не подменяй timing compilation. Напиши fused bias+GELU и сравни с torch.compile. Попробуй разные BLOCK_M/N/K для GEMM.
**Gate:** сравнение с oracle, loss tolerance, compile warmup отдельно, реальные performance counters, умеешь объяснить, когда CUDA C++ лучше DSL.
