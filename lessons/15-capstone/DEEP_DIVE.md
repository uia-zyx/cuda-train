# Урок 15. Подробный учебник

[Краткое содержание](README.md) · [Практикум](PRACTICE.md) · [Вопросы](QUESTIONS.md)

## 1. Зрелость инженера, а не количество прочитанного
Сильный CUDA/LLM Engineer видит задачу от математического контракта до hardware, runtime, подготовки данных, deployment и monitoring. Нужно уметь читать незнакомый код, локализовать дефект, сформулировать гипотезу, сделать минимальный patch, протестировать, измерить и защитить tradeoff. Опыт работы на равных появляется из независимой практики real code review, incidents, reproducible measurements; курс не заменяет реальный production стаж и не обещает зарплату/грейд.

## 2. Full-stack capstone: спецификация
Собери GPU Kernel Lab из 01–09: CLI accepts N/shapes/dtype/seed; independent CPU reference + CUB/cuBLAS baseline; naive/tiled/fused implementations; memory/launch errors and tails; benchmark raw CSV, p50/p95, version/hardware/sanitizer logs; reproduce without containers. Project 2 Tiny Transformer Runtime: tokenize using documented tokenizer, simple attention+RMSNorm+RoPE, causal mask, KV cache, prefill/decode; compare small open model outputs or reference math, never claim unsupported exact model; profile; quantization tradeoff. Project3 Multi-GPU Serving Lab: use actual 1/2 GPU if available, compare NCCL + pure CPU Gloo separately, actual API load test at 1/2/4/8/16 with queue capacity/timeout/cancel/error/monitoring. Optional: custom op contribution and training research. See project specifications and benchmark template.

## 3. Математические задачи на интервью
1. GPU kernel 60% total runtime, speedup4×: full speedup =1/(.4+.6/4)=1.818×. If total 100ms, new55ms, saves 45ms.
2. GEMM 2048³, 2×2048³≈17.18e9 FLOPs. За 2ms —8.59TFLOP/s. 16GiB memory !=16GB; divide by correct units. 
3. KV 32 layers, 8 KV heads,128 d,4096 tokens, batch8, FP16: 4GiB excluding weights/overhead. Если budget3GiB, максимум 6 sequences full length in ideal calculation, use reserve.
4. Softmax [−1000,−1001] stable probabilities≈[.7311,.2689]. Cross-entropy для correct class0 ≈.3133. Gradient p−one_hot=[−.2689,.2689].
5. 95th percentile and throughput are different; 100 successes at 20s →5req/s, does not yield p95 without raw latencies. One failure excluded from latency but counted as failure; don't hide failures.

## 4. Как проводить собеседование
Кодинг: 30–45 минут написать vector/reduction/transpose, verify bounds, empty, weird strides, numeric precision, add CPU oracle. Ошибки: получить CUDA OOB/race, минимальный reproducer, sanitizer, объяснить fix. Performance: read nsys/ncu, identify bottleneck and decide if optimization worthwhile; explain roofline/overhead. System design: serving 2 GPUs and burst load, weight/KV budget, admission, batching, retries/cancel/drain, metrics, SLO; no unsupported 32 active promise. Math: derive gradient, matrix shapes, stable softmax, attention and memory formula, probabilities, basic optimization. Behavioral: рассказ о сложной ошибке, неудачном эксперименте, code review disagreement with evidence. Не изобретай опыт: честно говори «измерил в учебном проекте».

## 5. Rubric и самостоятельность
scorecard.py принимает самостоятельно выставленные баллы по correctness30, CUDA+math20, measurement20, architecture15, code10, communication5. Это учебная рубрика. Не выдавай 100/100 за гарантию senior. Критические ошибки (memory corruption, wrong outputs, fabricated measurements, leaking private prompts) перекрывают high score. Отмечай каждый навык: 0 never seen,1 explain with notes,2 implement with docs,3 solve independently/debug,4 design and defend alternatives/teach. Цель сильного кандидата: core ≥3, несколько advanced ≥3, no unknown fundamentals. Повторять каждые 4 недели spaced repetition, решать задачи без AI first, использовать AI как reviewer, сравни с первоисточниками. Планируй реальные contributions upstream through approved channels; не делай PR на чужой репозиторий без решения.

## Лабораторная по математике

Выполни `python3 math_lab.py` из этой папки. Программа проверяет вычисления на CPU; она не измеряет CUDA. Предскажи ответ на бумаге до запуска, затем измени числа и добавь проверку.

[Исходник](math_lab.py)
