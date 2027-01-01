# Тренировка интервью: 60 вопросов с коротким ключом

Сначала ответь самостоятельно. Спроси себя, можешь ли показать код/trace и проверить ответ экспериментом. Это учебные вопросы, не реальные закрытые вопросы работодателя.

## C++, математика, ОС (1–10)
1. Что произойдёт при reallocation vector с указателем data()? → Может стать висячим; не храни его после изменения capacity.
2. RAII vs malloc/free? → Управление lifetime в объекте, автоматическое освобождение при выходе, в том числе исключениях.
3. Move vs copy? → Передача ресурсов vs независимое копирование; moved-from должен быть валидным.
4. Data race? → Несогласованные конкурентные доступы к одной памяти, хотя бы запись; UB в C++.
5. Big-O GEMM? → O(MNK), output O(MN); tiling меняет locality, не асимптотику.
6. Что такое cache line? → Единица пересылки кеша, последовательный доступ использует её эффективнее.
7. Почему float reduction даёт разные результаты? → Округление на каждом шаге, неассоциативность.
8. Стабильный softmax? → Вычесть max перед exp; denom >0 для конечного nonempty row.
9. FP16 vs BF16? → FP16 больше мантисса, BF16 больше exponent range.
10. Как проверить погрешность? → abs+rel tolerances от масштаба, oracle, NaN/Inf, крайние входы.

## CUDA основы (11–20)
11. Grid/block/thread? → Launch = grid из blocks из threads; SM выполняет blocks.
12. Warp? → Группа потоков SIMT, обычно 32 в CUDA, с общим набором инструкций по active mask.
13. N=1025,B=256? → 5 блоков, 255 лишних потоков; guard.
14. Grid-stride loop? → i+=gridDim*blockDim, покрывает N при ограниченном grid.
15. cudaMalloc vs cudaMallocHost? → device storage vs pinned host storage.
16. Почему kernel запускается async? → Host enqueue, execution позже; sync/event нужен для завершения.
17. Как поймать illegal memory access? → Check errors, synchronize, Compute Sanitizer memcheck, минимальный reproducer.
18. Что делает __syncthreads? → Барьер в block, доступность предшествующих stores; все участвующие threads должны согласованно его вызвать.
19. Можно ли синхронизировать все blocks __syncthreads? → Нет, обычные kernel boundaries или специальный cooperative launch.
20. Почему нельзя return перед общим barrier? → Другие threads могут ждать неучаствующих; deadlock/undefined behavior при divergent barrier.

## Memory/performance (21–30)
21. Global vs shared vs register? → Разные scope и latency/bandwidth; ограничения ресурсов.
22. Coalescing? → Объединение запросов lanes warp в минимальное число memory transactions.
23. Bank conflict? → Несколько адресов одного shared bank сериализуются (broadcast исключение); padding может помочь.
24. Occupancy? → Active warps / max warps, ресурсные ограничения; не метрика готовой пропускной способности.
25. Register spilling? → Локальная память вместо регистров, может увеличить global traffic.
26. Branch divergence? → Lanes warp выполняют разные ветви под masks, эффективность падает.
27. Roofline? → min(peak compute, intensity × memory bandwidth).
28. Kernel fusion? → Меньше launches/intermediate traffic, но register pressure может расти.
29. Nsight Systems vs Compute? → Timeline всей системы vs подробные метрики отдельных kernels.
30. Как сравнить performance? → Same shape/dtype, warmup/reps, correctness, separate wall/kernel, raw data.

## Primitives/GEMM (31–40)
31. Shared reduction? → Частичные суммы, tree combine, корректные barriers и хвосты.
32. Warp shfl? → Обмен значениями между lanes с корректной mask.
33. Atomic contention? → Конкурирующие updates одного адреса; local bins/tree reduce помогают.
34. Scan vs reduce? → Scan сохраняет все prefixes, reduce один итог.
35. Почему tiled transpose? → Coalesced loads/stores; shared permutation.
36. Сколько FLOPs у GEMM? → Около 2MNK, независимо от layout.
37. Row-major vs column-major? → Разная ведущая размерность, transpose mapping для cuBLAS; C^T=B^T A^T.
38. Tensor Cores? → Специализированные операции матричного умножения на подходящих dtype/shape; path проверять profiler.
39. FP32 accumulation? → Повышает численную стабильность при half inputs.
40. INT8 quantization? → Scale, rounding/clamp, dequant; memory vs error, speed depends on kernel.

## LLM/PyTorch/Triton (41–50)
41. Q,K,V? → Проекции query/key/value; QK^T scaled, softmax, ×V.
42. Что causal mask? → Запрещает attention к будущим позициям.
43. Online softmax? → Running max, denominator and weighted numerator with rescaling.
44. RMSNorm vs LayerNorm? → RMSNorm нормирует по RMS без centering.
45. RoPE? → Позиционно-зависимый поворот пар координат.
46. Prefill vs decode? → Bulk prompt processing vs generation per step with cached KV.
47. KV memory? → 2×L×Hkv×D×T×B×bytes, плюс отдельный overhead.
48. Почему custom op на default stream ошибка? → PyTorch использует текущий stream; возможны races и нарушение ordering.
49. opcheck vs gradcheck? → Contract/registration vs численная проверка derivatives.
50. Triton mask? → Защита неполных tiles, neutral value при reduction.

## Distributed, serving (51–60)
51. DP, TP, PP? → Data replicas, split tensor operators, split stages.
52. all-reduce vs all-gather? → Sum/reduce to all vs concatenation of each rank contributions.
53. Почему NCCL может зависнуть? → Разный collective order/tensor count, peer/network issue.
54. NVLink vs PCIe? → Разные меж-GPU fabric/bandwidth/topology; не все GPU поддерживают P2P.
55. Что такое paged KV? → Block allocator for sequences, reuse/release pages; metadata overhead.
56. Continuous batching? → Admit/finish requests at token steps, avoid waiting full static batch.
57. TTFT and tokens/s? → Latency to first token/chunk vs output throughput; not equivalent.
58. Почему queue timeout важен? → Bounded resource usage, backpressure, predictable tail.
59. Как проверить 16 пользователей? → Concurrent actual requests, fixed workload, metrics/failed, actual active vs queued.
60. Чем хороший эксперимент отличается от красивой цифры? → Reproduce baseline/candidate, parity, hardware/settings, raw results, uncertainty.

## Практическое интервью (45–60 минут)
- 10 мин: kernel indexing/reduction whiteboard.
- 20 мин: исправить OOB у arbitrary tail и race у shared reduction; тесты.
- 15 мин: profile memory-bound implementation, объяснить bottleneck.
- 10 мин: system design LLM serving for 2 GPUs and 8 competing requests, KV budget/queue/SLO.

## Дополнительные тренажёры по всем урокам

- [01-environment: начальный → Senior, практические задания](lessons/01-environment/QUESTIONS.md) · [разбор](lessons/01-environment/ANSWERS.md)
- [02-cpp: начальный → Senior, практические задания](lessons/02-cpp/QUESTIONS.md) · [разбор](lessons/02-cpp/ANSWERS.md)
- [03-math: начальный → Senior, практические задания](lessons/03-math/QUESTIONS.md) · [разбор](lessons/03-math/ANSWERS.md)
- [04-cuda-runtime: начальный → Senior, практические задания](lessons/04-cuda-runtime/QUESTIONS.md) · [разбор](lessons/04-cuda-runtime/ANSWERS.md)
- [05-memory: начальный → Senior, практические задания](lessons/05-memory/QUESTIONS.md) · [разбор](lessons/05-memory/ANSWERS.md)
- [06-primitives: начальный → Senior, практические задания](lessons/06-primitives/QUESTIONS.md) · [разбор](lessons/06-primitives/ANSWERS.md)
- [07-async: начальный → Senior, практические задания](lessons/07-async/QUESTIONS.md) · [разбор](lessons/07-async/ANSWERS.md)
- [08-profiling: начальный → Senior, практические задания](lessons/08-profiling/QUESTIONS.md) · [разбор](lessons/08-profiling/ANSWERS.md)
- [09-linear-algebra: начальный → Senior, практические задания](lessons/09-linear-algebra/QUESTIONS.md) · [разбор](lessons/09-linear-algebra/ANSWERS.md)
- [10-transformers: начальный → Senior, практические задания](lessons/10-transformers/QUESTIONS.md) · [разбор](lessons/10-transformers/ANSWERS.md)
- [11-pytorch: начальный → Senior, практические задания](lessons/11-pytorch/QUESTIONS.md) · [разбор](lessons/11-pytorch/ANSWERS.md)
- [12-triton: начальный → Senior, практические задания](lessons/12-triton/QUESTIONS.md) · [разбор](lessons/12-triton/ANSWERS.md)
- [13-distributed: начальный → Senior, практические задания](lessons/13-distributed/QUESTIONS.md) · [разбор](lessons/13-distributed/ANSWERS.md)
- [14-serving: начальный → Senior, практические задания](lessons/14-serving/QUESTIONS.md) · [разбор](lessons/14-serving/ANSWERS.md)
- [15-capstone: начальный → Senior, практические задания](lessons/15-capstone/QUESTIONS.md) · [разбор](lessons/15-capstone/ANSWERS.md)

[Полная дорожная карта и критерии компетенций](ROADMAP.md).
