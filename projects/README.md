# Пять самостоятельных проектов (не просто скопировать labs)

## A. GPU Kernel Lab
Цель: низкоуровневый CUDA кандидат. Возьми 6 kernels: vector, transpose, reduce, GEMM, RMSNorm, softmax. Корректность CPU/torch, хвосты, fixed seed, FP32/FP16. Сделай две или три осмысленные оптимизации для каждого (padding, warp shuffle, tiling, fusion), сравни с cuBLAS/CUB/torch. README: таблица 5 размеров и двух архитектур если доступны, timing methodology, Nsight timeline/counters, отчёт sanitizer. Deliver: сборка, tests, raw CSV. **Success:** parity, отсутствие регрессий, объяснение bottleneck; необязательно превосходить зрелую библиотеку.

## B. Tiny Transformer Runtime
Цель: понять LLM от математики до inference. Собери небольшой decoder-only Transformer с готовым публичным tiny checkpoint или обучи свой tiny model на явно описанном наборе из синтетических последовательностей. Baseline PyTorch; implement RMSNorm, RoPE, naive attention, online softmax and KV. Compare prefill and decode, batch, seq length. Тест: logits/outputs against baseline same weights; greedy token parity; causal mask; empty/long context validation. Report memory, accuracy, p95. **Success:** согласованные logits и memory growth formula. Не делай заявления о качестве без evals.

## C. Multi-GPU Serving Lab
Небольшой публичный instruct checkpoint с проверенной лицензией, vLLM/SGLang native baseline. Измерить 1/2 physical GPU (если доступно), replicas vs TP, batch 1/4/8/16. API real SSE stream, bounded retry/cancel, per-request timeout, auth test, quotas. Include TTFT/latency/aggregate tokens/s/errors, topology/driver/model config. Для каждого режима одинаковые prompts/max tokens/seed где возможно. Record if physical second GPU unavailable (no fake 2-GPU proof). **Success:** reproducible benchmark, overload yields clear errors and bounded memory, observability.

## D. Production custom op
Взять PyTorch forward operator (RMSNorm, scaled activation), написать schema, CPU/cuda, fake, backward или честный inference-only contract, current stream handling, dtype and shapes. opcheck, grad vs torch, correctness for non-default stream, 0-length, tails, noncontiguous. Test wheel/build compatibility, packaging; compare eager/torch.compile/Triton/CUDA. **Success:** API contract complete, tests and reproducible commands.

## E. AI model quality / research
Реальный небольшой open model, набор собственных или разрешённых текстов with provenance. Baseline and two controlled experiments: quantization accuracy, batch strategy, small LoRA trial or numerical precision. Train/validation separation, fixed seeds, metric definition, failed cases, reproduce config. Use a simple calibration dataset and report quality tradeoffs. **Success:** defend why improvement is real, note training/inference difference, confidence intervals and failures. 
