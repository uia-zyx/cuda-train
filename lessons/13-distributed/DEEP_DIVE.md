# Урок 13. Подробный учебник

[Краткое содержание](README.md) · [Практикум](PRACTICE.md) · [Вопросы](QUESTIONS.md)

## 1. Зачем несколько GPU
Один GPU имеет ограниченную VRAM/compute. Several GPUs могут держать либо копии модели/data, либо части одной модели. PCIe, NVLink, NVSwitch, сеть между узлами различаются; одно направление bandwidth, topology, P2P capabilities, NUMA, contention важны. CUDA_VISIBLE_DEVICES управляет видимостью и переиндексацией устройств, local_rank выбирает GPU процесса. Gloo backend CPU помогает проверять алгоритм, NCCL для NVIDIA GPU collective communication. torchrun управляет rank/world/local rank, initialization и process group. Нужна согласованность порядка операций всех ranks.

## 2. Collectives с числами
Rank 0=[1,2], rank1=[3,4]: all-reduce sum возвращает обоим [4,6]. Reduce-scatter суммирует и распределяет slices: rank0 [4],rank1 [6]; all-gather [1,2] и [3,4]→[1,2,3,4] на каждом. Broadcast копирует source rank, all-to-all routes chunks each rank to others (MoE). Ring all-reduce при p ranks и payload S per rank: sum of per-rank send volume ≈2(p−1)/p×S. p=4,S=256MB →384MB отправлено rank, если BW=25GB/s идеальная оценка15.36ms + latency. Реально protocol, topology, overlaps, collectives algorithm, direction и congestion могут изменить timing; use NCCL tests and torch profiler. α-β модель latency time ≈ steps×α+bytes×β.

## 3. Parallelism
DP: копии модели, разные microbatches; sync gradients через all-reduce. Global batch = per-device batch × accumulation × DP. TP: разделяем tensor operations, например row/column sharded GEMM. Row split A input/features; результат partial sums → all-reduce; column split output → all-gather if full output needed. PP: layers on different stages, microbatches; bubble fraction для простой pipeline (p−1)/(m+p−1), p stages,m microbatches, при equal steps. p=4,m=8 →3/11≈27.3% ideal bubble. EP распределяет экспертов MoE, all-to-all, load imbalance. Sequence/context parallel разделяет tokens/sequence; требуется алгоритмический контракт. FSDP/ZeRO shards params/grads/optimizer states — экономия памяти, но коммуникации/temporary gather.

## 4. Память и обучение
Пример 7B parameters FP16 weights≈14 GB (десятичные), inference дополнительно KV+activations+workspace. Training Adam mixed precision может иметь FP16 weights2 B, FP32 master4, grad2/4, optimizer m/v8 B; условно 16–18 B/param плюс activations, all-gather buffers и fragmentation. Не обещай 7B fits16GB training. Activation checkpointing exchange recompute for VRAM; gradient accumulation increases global batch not full concurrent activation size. NCCL timeout diagnostic: одинаковый rank order, shape/dtype/device, one failed rank, network, peer access, process crash; use NCCL_DEBUG=INFO on authorized lab, controlled timeout; don't force P2P on unsupported hardware.

## 5. Разбор collectives.py
Запуск torchrun Gloo на CPU проверяет all_reduce/all_gather и row-sharded matrix multiplication. Затем на двух NVIDIA GPU backend nccl, каждый rank свой device. Сложи локальные partial dot, compare replicated CPU/torch result. Test world1/2, bad divisibility явно guarded, process cleanup. Измерь одинаковый tensor size, sync and full training/inference path, topology, protocol; latency p95 and throughput, not theoretical line rate. Разбери NCCL source/tests, FSDP, Megatron-LM, DeepSpeed/ZeRO concepts, MPI basics and Kubernetes scheduling/placement, no dependence on any particular project stack.

## Лабораторная по математике

Выполни `python3 math_lab.py` из этой папки. Программа проверяет вычисления на CPU; она не измеряет CUDA. Предскажи ответ на бумаге до запуска, затем измени числа и добавь проверку.

[Исходник](math_lab.py)
