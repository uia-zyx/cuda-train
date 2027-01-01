# Урок 06 · Reduction, histogram, scan

**Начни здесь:** [объяснение простыми словами](START_HERE.md). Не пропускай вводный этап.

[← Память](../05-memory/README.md) · [Асинхронность →](../07-async/README.md)


**Полный урок:** [подробное объяснение и математика](DEEP_DIVE.md) · [математический пример](math_lab.py) · [вопросы собеседования](QUESTIONS.md) · [ответы](ANSWERS.md).

[Наглядные схемы](VISUAL.md) · [Термины по-русски](TERMS.md) · [Подробный разбор исходников](CODE_GUIDE.md) · [Практика и самопроверка](PRACTICE.md) · [Общий маршрут](../../PLAN.md)

Команды в теории запускай из корня репозитория. Чтобы запускать только этот урок из его папки, используй `make run`.

Reduction сворачивает массив. Одно atomicAdd на каждой итерации создаёт contention; локальная частичная сумма блоков уменьшает конкуренцию. Shared tree reduction даёт log2(B) фаз; между фазами нужен barrier. Floating-point drift при перестановке операций ожидаем. Warp shuffle позволяет обменивать регистры в warp, но mask обязана соответствовать участникам. Histogram: private/shared bins + merge; выигрыш зависит от распределения. Scan (inclusive/exclusive) нужен compaction, offsets, sparse operations; один block не является global scan.

## Практика
```bash
./build/cuda/05_reduce
./build/cuda/06_histogram
./build/cuda/07_scan
make sanitize
```
[05_reduce](05_reduce.cu) два kernel launch, сначала partials, потом итог. [06_histogram](06_histogram.cu) сравнивает равномерные и вырожденные входы. [07_scan](07_scan.cu) только 1 block, тестирует N≤256.

**Упражнения:** реализуй exclusive scan, затем global scan: scan каждого блока, scan block totals, uniform add. Сравни с CUB DeviceScan. Попробуй warp shuffle reduction без синхронизации всего блока и с partial warp; тестируй N=1,31,33,1025. Добавь float64 oracle и документируй tolerances. 
**Ответ:** inclusive [2,3,1] → [2,5,6]; exclusive → [0,2,5]. Gate: корректность на хвостах и skew, Compute Sanitizer memcheck/racecheck, понимание барьеров.
