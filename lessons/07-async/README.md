# Урок 07 · Streams, events, CUDA Graphs

**Начни здесь:** [объяснение простыми словами](START_HERE.md). Не пропускай вводный этап.

[← Примитивы](../06-primitives/README.md) · [Измерения →](../08-profiling/README.md)


**Полный урок:** [подробное объяснение и математика](DEEP_DIVE.md) · [математический пример](math_lab.py) · [вопросы собеседования](QUESTIONS.md) · [ответы](ANSWERS.md).

[Наглядные схемы](VISUAL.md) · [Термины по-русски](TERMS.md) · [Подробный разбор исходников](CODE_GUIDE.md) · [Практика и самопроверка](PRACTICE.md) · [Общий маршрут](../../PLAN.md)

Команды в теории запускай из корня репозитория. Чтобы запускать только этот урок из его папки, используй `make run`.

В одном stream операции выполняются упорядоченно. Разные streams могут перекрываться, но зависимость данных надо выразить events или синхронизацией. Pinned memory облегчает асинхронную DMA копию; pageable может вести себя иначе. Не переиспользуй pinned input до завершения копии. CUDA events хорошо измеряют работу устройства на выбранном stream; perf_counter/synchronize нужен end-to-end. CUDA Graph capture фиксирует последовательность операций/зависимостей; replay уменьшает overhead launch, но не ускоряет сам kernel автоматически. Не меняй размеры/указатели произвольно после capture.

```bash
./build/cuda/08_streams
./build/cuda/09_graph
nsys profile --trace=cuda,nvtx -o streams ./build/cuda/08_streams
```
[08_streams](08_streams.cu) независимые buffers, два streams. [09_graph](09_graph.cu) отдельно capture, replay с фиксированными указателями, проверка результата.

**Задачи:** добавь single-stream baseline на одинаковом объёме. Сопоставь pinned vs pageable; сравни 1,2,4 streams. На timeline найди overlap; если его нет, это результат, не ошибка само по себе. Для Graph сравни 1 kernel vs chain 100 kernels, учитывай отдельно время capture. 
**Gate:** понимаешь race между streams и выводишь реальную timeline; не смешиваешь event time и host latency.
