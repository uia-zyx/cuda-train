# Урок 13 · Multi-GPU: NCCL и параллелизм

**Начни здесь:** [объяснение простыми словами](START_HERE.md). Не пропускай вводный этап.

[← Triton](../12-triton/README.md) · [Serving →](../14-serving/README.md)


**Полный урок:** [подробное объяснение и математика](DEEP_DIVE.md) · [математический пример](math_lab.py) · [вопросы собеседования](QUESTIONS.md) · [ответы](ANSWERS.md).

[Наглядные схемы](VISUAL.md) · [Термины по-русски](TERMS.md) · [Подробный разбор исходников](CODE_GUIDE.md) · [Практика и самопроверка](PRACTICE.md) · [Общий маршрут](../../PLAN.md)

Команды в теории запускай из корня репозитория. Чтобы запускать только этот урок из его папки, используй `make run`.

Data parallel: копия модели на каждом GPU, разные microbatches, gradients all-reduce. Tensor parallel: матрицы делятся по dimension, частичные выходы обмениваются; pipeline parallel: слои по стадиям, bubbles; expert parallel: маршрутизация токенов MoE с all-to-all и балансом экспертов. FSDP/ZeRO: шардирование параметров/градиентов/optimizer states. Не путай с request replicas: последние не уменьшают memory одного экземпляра модели. NCCL collectives работают при согласованных ranks, sizes, порядке; mismatch может зависнуть. Реальная топология PCIe/NVLink и NUMA определяет communication; не обещай P2P без проверки.

```bash
torchrun --standalone --nproc-per-node=2 lessons/13-distributed/collectives.py --backend gloo
# Только при >=2 физических GPU:
nvidia-smi topo -m
torchrun --standalone --nproc-per-node=2 lessons/13-distributed/collectives.py --backend nccl
```
[collectives.py](collectives.py) all-reduce, all-gather, row-sharded matrix multiplication. Gloo CPU — только тест логики. Сравни [NCCL Tests](https://github.com/NVIDIA/nccl-tests), например all_reduce_perf на разрешённом кластере. Укажи topology и transport; используемые версии CUDA/NCCL.

**Задачи:** реализуй column-parallel matmul с all-gather; сравни с полной матрицей. Сними latency и algbw/busbw по разным размерам сообщений; объясни почему busbw — нормализованная метрика, не скорость диска. Сравни 1GPU / 2GPU при одинаковом total workload и bounded memory. 
**Gate:** реальная two-GPU parity или явно «не проверено», понимание collective order и коммуникационных расходов.
