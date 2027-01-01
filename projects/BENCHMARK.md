# Шаблон отчёта об эксперименте (заполни реальными данными)

- Гипотеза:
- Git commit / date / reproducible command:
- OS / GPU model / device count / VRAM / topology / driver / toolkit:
- Compiler flags, dtype, TF32 setting, framework/model revision, batch/shape:
- Baseline and candidate same inputs / tolerances:
- Warmups, repetitions, timing method (kernel events or wall-clock, separate):
- Validation: exact or tolerance; max abs error, NaN/Inf, tails, sanitizer:
- Raw artifact path: CSV, profile timeline, screenshot, logs:
- GPU temp/clocks/other jobs:
- Throughput, p50, p95, p99, peak VRAM, failures/oom/retries:
- Interpretation: hypothesis supported or rejected? What else can explain result?
- Reproduction limitations and next step:

For wall-clock serving TTFT is streaming first content, include request queue if measured client side. Do not equate requests/s to tokens/s. If token counts missing, leave throughput unavailable. For CUDA kernel GFLOPS use identical math/shape; bandwidth estimates exclude extra memory traffic by definition.
