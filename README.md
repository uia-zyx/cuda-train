# CUDA Train · от первого ядра до LLM Inference Engineer

Практический русскоязычный курс по GPU-программированию. Цель: научиться самостоятельно объяснять, писать, отлаживать, измерять и оптимизировать CUDA-код для ML, а не только запускать чужие модели.

**Уровень:** с нуля до продвинутого. Это не гарантия Senior/Lead или зарплаты: промышленный опыт, умение проходить интервью и независимая практика обязательны отдельно.

## Быстрый старт

```bash
git clone https://github.com/uia-zyx/cuda-train.git
cd cuda-train
make cpu-test
make python-test
```

CPU-лабораторные требуют C++17 (g++/clang++) и Python 3.10+ без пакетов. Для GPU-лабораторных нужны NVIDIA GPU, совместимый драйвер, CUDA Toolkit с nvcc и make. Выбирай поддерживаемую версию Toolkit для своего устройства и библиотек; курс не привязан к CUDA 12.5, конкретной видеокарте или частному inference-движку. Начни с локальной установки: [0. Среда](lessons/00-environment.md).

```bash
nvidia-smi
nvcc --version
make cuda-build             # nvcc выбирает видимый GPU (-arch=native)
make cuda-test              # запускает физический GPU, не эмуляцию
make sanitize               # compute-sanitizer: ошибки памяти и racecheck
```

Для компиляции без GPU укажи поддерживаемый целевой SM явно: например, `make cuda-build ARCH=80` для sm_80. При смене устройства, целевого SM или Toolkit сначала выполни `make clean`. Версии библиотек выбирай по их официальным таблицам совместимости. PyTorch/Triton устанавливаются отдельно в собственное окружение.

**Docker и GitHub Actions не нужны для прохождения курса.** Они оставлены как необязательные инструменты воспроизведения и проверки репозитория; контейнер с CUDA 12.5.1 — лишь один проверенный компиляционный вариант. [Дополнительная среда](lessons/00-environment.md#необязательная-контейнерная-среда).

## Маршрут: 24 недели (примерно 10–15 ч/неделю)

| Этап | Недели | Тема и контрольная точка |
|---|---:|---|
| 0 | 1 | [Среда, компиляция, Linux](lessons/00-environment.md) |
| 1 | 2–3 | [C++, память, RAII, алгоритмы](lessons/01-cpp.md) |
| 2 | 4 | [Математика, Python, тензоры, FP32](lessons/02-math.md) |
| 3 | 5–6 | [CUDA: grid, block, thread, SIMT](lessons/03-runtime.md) |
| 4 | 7–8 | [Память, coalescing, transpose, банки](lessons/04-memory.md) |
| 5 | 9–10 | [Reduction, scan, histogram, атомики](lessons/05-primitives.md) |
| 6 | 11 | [Streams, events, pinned memory, graphs](lessons/06-async.md) |
| 7 | 12 | [Nsight, roofline, измерения, sanitizer](lessons/07-profile.md) |
| 8 | 13–14 | [GEMM, FP16/BF16, Tensor Cores, cuBLAS](lessons/08-linear-algebra.md) |
| 9 | 15–16 | [Softmax, RMSNorm, attention, RoPE, KV-cache](lessons/09-transformers.md) |
| 10 | 17 | [PyTorch extensions, custom ops и autograd](lessons/10-pytorch.md) |
| 11 | 18–19 | [Triton, fusion, autotune](lessons/11-triton.md) |
| 12 | 20–21 | [Multi-GPU, NCCL, DP/TP/PP/EP](lessons/12-distributed.md) |
| 13 | 22 | [Serving, vLLM/SGLang, квантование и SLA](lessons/13-serving.md) |
| 14 | 23–24 | [Capstone, интервью, разбор вакансий](lessons/14-capstone.md) |

На каждом этапе: теория → маленький пример → запуск → изменение кода → тест → измерение → задача самостоятельно → самопроверка. Не перескакивай через gate предыдущего этапа.

- [Подробный календарь на 24 недели](PLAN.md)
- [Все практические примеры и команды](EXAMPLES.md)
- [Пять проектов для портфолио с критериями](projects/README.md)
- [Тренажёр собеседования и ответы](INTERVIEW.md)
- [Официальная документация и реальные open-source репозитории](SOURCES.md)
- [Шаблон экспериментального отчёта](projects/BENCHMARK.md)

## Соглашения

Результаты CUDA измеряются на конкретном GPU; CPU-референс не доказывает GPU-ускорение. Любой speedup сравнивает одинаковые размеры, точность, входы, настройки и отдельно время kernel/end-to-end. Старайся сначала решить упражнения самостоятельно. Код лабораторных является рабочим эталоном, а не единственным оптимальным решением.

Локальных проверок достаточно для обучения. При желании смотри Actions: автоматическая проверка репозитория компилирует CUDA без GPU и выполняет C++/Python тесты на CPU. Она не доказывает запуска CUDA на физическом GPU; реальные измерения запиши отдельно.
