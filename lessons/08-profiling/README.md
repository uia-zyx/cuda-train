# Урок 08 · Профилирование и измерения

**Начни здесь:** [объяснение простыми словами](START_HERE.md). Не пропускай вводный этап.

[← Async](../07-async/README.md) · [GEMM →](../09-linear-algebra/README.md)


**Полный урок:** [подробное объяснение и математика](DEEP_DIVE.md) · [математический пример](math_lab.py) · [вопросы собеседования](QUESTIONS.md) · [ответы](ANSWERS.md).

[Наглядные схемы](VISUAL.md) · [Термины по-русски](TERMS.md) · [Подробный разбор исходников](CODE_GUIDE.md) · [Практика и самопроверка](PRACTICE.md) · [Общий маршрут](../../PLAN.md)

Команды в теории запускай из корня репозитория. Чтобы запускать только этот урок из его папки, используй `make run`.

Сначала hypothesis, затем корректность и measurement. Не сравнивай разные dtype, shapes, batch, число warmups. GPU clocks/thermal throttling и другие процессы влияют на результаты. CUDA events измеряют elapsed on stream, CPU wall-clock включает расходы запуска и синхронизацию. Для serving нужны распределения p50/p95/p99, не только среднее.

Roofline: интенсивность I=FLOPs/bytes, attainable performance <= min(peak_FLOPs, I*bandwidth). SAXPY при 12 байтах read/write и 2 FLOP на элемент имеет I≈0.167 FLOP/B, вероятно memory-bound. Метрики L2/DRAM, achieved occupancy, branch divergence, eligible warps помогают подтвердить гипотезу, но не заменяют измерение.

```bash
nsys profile --trace=cuda,nvtx -o timeline ./build/cuda/03_fusion
ncu --set basic -o transpose ./build/cuda/04_transpose
compute-sanitizer --tool memcheck --error-exitcode 99 ./build/cuda/04_transpose
compute-sanitizer --tool racecheck --error-exitcode 99 ./build/cuda/05_reduce
```
Если драйвер запрещает доступ к perf counters, не подменяй данные; опиши ограничение. Для CPU g++ ASan/UBSan. 
**Задачи:** выбрать baseline → измерить 5 размеров и 3 B → сделать ровно одно изменение → correctness → профилировать до/после → сохранить [отчёт](../../projects/BENCHMARK.md). Проверь расчёт: 1e6 FP32 vector add, 12 MB, 0.1 ms =120 GB/s effective. 
**Gate:** защищаешь вывод с графиком и сырым CSV; не выдаёшь синтетические данные или чужие GPU цифры за свои.
