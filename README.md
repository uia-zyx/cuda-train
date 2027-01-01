# CUDA Train · от первого ядра до LLM Inference Engineer

Практический русскоязычный курс по GPU-программированию. Цель: научиться самостоятельно объяснять, писать, отлаживать, измерять и оптимизировать CUDA-код для ML, а не только запускать чужие модели.

**Уровень:** с нуля до продвинутого. Это не гарантия Senior/Lead или зарплаты: промышленный опыт, умение проходить интервью и независимая практика обязательны отдельно.

## Учебный сайт и профессиональные разделы

**[Открыть курс с телефона](https://uia-zyx.github.io/cuda-train/)**: **448 самостоятельных уроков в 36 тематических модулях**, каждый с теорией, примером и проверочным вопросом; отдельный прогресс. 15 исходных больших глав сохранены как справочник с исходниками. Наглядные схемы, подсветка исходников как в редакторе, номера строк, поиск и копирование, отдельные русские объяснения синтаксиса/функций, интерактивные вопросы и прогресс в браузере.

- [Основы информатики и Python](CS_FOUNDATIONS.md)
- [Математика с полного нуля: каждый символ](MATH_FROM_ZERO.md)
- [Углублённые математика и численные методы](MATH_DEPTH.md)
- [Практикум низкоуровневого C++](CPP_DEPTH.md)
- [Продвинутое программирование GPU](HARDWARE_DEPTH.md)
- [Видео по каждому уроку, русские лекции](VIDEO_LESSONS.md)
- [GPU tuning и шардирование реального LLM-движка](GPU_TUNING.md)
- [Практикум: железо, кластер, продуктив](HARDWARE_LABS.md)
- [378 терминов на русском](GLOSSARY.md)
- [Синтаксис C++/CUDA с нуля](CPP_SYNTAX.md)
- [Оценка качества и эксплуатация LLM](EVALUATION_PRODUCTION.md)
- [Практическая инженерия vLLM: код, профили, диагностика](ENGINE_PROFILING.md)
- [Подготовка данных и токенизация](DATA_TOKENIZATION.md)
- [Python, NumPy и PyTorch: от байтов до исправления ошибок тензоров](PYTHON_TORCH_DEPTH.md)
- [Распределённое обучение и память](DISTRIBUTED_TRAINING_DEPTH.md)
- [Развёртывание LLM от контейнера до GPU-кластера](CLUSTER_SERVING_DEPTH.md)
- [Создание нейросетей с нуля: 20 последовательных глав](NEURAL_NETWORKS_FROM_ZERO.md)
- [Свёрточные и графовые сети, автоэнкодеры и диффузия](VISION_NETWORKS_DEPTH.md)
- [Мультимодальные модели и практический инференс](MULTIMODAL_DEPTH.md)
- [Практикум GPU-ядер: точность и производительность](GPU_KERNELS_DEPTH.md)
- [Создаём свою маленькую LLM](TINY_TRANSFORMER_DEPTH.md)
- [Дообучение и выравнивание LLM](FINETUNING_ALIGNMENT_DEPTH.md)
- [Инженерный практикум и собеседования](PERFORMANCE_INTERVIEW_LABS.md)
- [16 продвинутых архитектурных уроков](LLM_ARCHITECTURES.md)
- [16 современных методов инференса](INFERENCE_FRONTIER.md)
- [CUDA 13.5, Blackwell и Rubin](CUDA_13_5.md)
- [LLM Engineering: отдельный маршрут](LLM_ENGINEERING.md)
- [FP4, NVFP4, MXFP4 и вся цепочка квантизации](QUANTIZATION.md)
- [Обучение, оптимизаторы и настройка LLM](TRAINING.md)
- [Профессиональный CUDA/LLM-трек по требованиям вакансий](JOB_TRACK.md)
- [Справочник метрик и расчётов](METRICS.md)
- [Разбор научных работ и открытых репозиториев](RESEARCH.md)
- [Документация и русскоязычные курсы](SOURCES.md)
- [Подготовленные Docker Dev окружения](docker/README.md)

## Быстрый старт

```bash
git clone https://github.com/uia-zyx/cuda-train.git
cd cuda-train
make -C lessons/01-environment run
# Полная проверка курса по желанию:
make cpu-test python-test
```

Базовые CPU-лабораторные требуют C++17 (g++/clang++) и Python 3.10+ без пакетов. Для практикумов обучения нейросетей нужны совместимые NumPy и PyTorch: они уже установлены в LLM Dev Docker. Для GPU-лабораторных нужны NVIDIA GPU, совместимый драйвер, CUDA Toolkit с nvcc и make. Выбирай поддерживаемую версию Toolkit для своего устройства и библиотек; курс не привязан к CUDA 12.5, конкретной видеокарте или частному inference-движку. Начни с локальной установки: [1. Среда](lessons/01-environment/README.md).

```bash
nvidia-smi
nvcc --version
make cuda-build             # nvcc выбирает видимый GPU (-arch=native)
make cuda-test              # запускает физический GPU, не эмуляцию
make sanitize               # compute-sanitizer: ошибки памяти и racecheck
```

Для компиляции без GPU укажи поддерживаемый целевой SM явно: например, `make cuda-build ARCH=80` для sm_80. При смене устройства, целевого SM или Toolkit сначала выполни `make clean`. Версии библиотек выбирай по их официальным таблицам совместимости. PyTorch/Triton устанавливаются отдельно в собственное окружение.

**Docker и GitHub Actions не нужны для прохождения курса.** Они оставлены как необязательные инструменты воспроизведения и проверки репозитория; контейнер с CUDA 12.5.1 — лишь один проверенный компиляционный вариант. [Дополнительная среда](lessons/01-environment/README.md#необязательная-контейнерная-среда).

## Маршрут: 24 недели основы + 28 недель углубления

[Полная дорожная карта на 52 недели](ROADMAP.md): математика, C++, GPU, ML, distributed, production, собеседование. Темп 10–15 ч/неделю, адаптируй под исходный опыт.

| Урок | Недели | Тема и контрольная точка |
|---|---:|---|
| 01 | 1 | [Среда, компиляция, Linux](lessons/01-environment/README.md) |
| 02 | 2–3 | [C++, память, RAII, алгоритмы](lessons/02-cpp/README.md) |
| 03 | 4 | [Математика, Python, тензоры, FP32](lessons/03-math/README.md) |
| 04 | 5–6 | [CUDA: grid, block, thread, SIMT](lessons/04-cuda-runtime/README.md) |
| 05 | 7–8 | [Память, coalescing, transpose, банки](lessons/05-memory/README.md) |
| 06 | 9–10 | [Reduction, scan, histogram, атомики](lessons/06-primitives/README.md) |
| 07 | 11 | [Streams, events, pinned memory, graphs](lessons/07-async/README.md) |
| 08 | 12 | [Nsight, roofline, измерения, sanitizer](lessons/08-profiling/README.md) |
| 09 | 13–14 | [GEMM, FP16/BF16, Tensor Cores, cuBLAS](lessons/09-linear-algebra/README.md) |
| 10 | 15–16 | [Softmax, RMSNorm, attention, RoPE, KV-cache](lessons/10-transformers/README.md) |
| 11 | 17 | [PyTorch extensions, custom ops и autograd](lessons/11-pytorch/README.md) |
| 12 | 18–19 | [Triton, fusion, autotune](lessons/12-triton/README.md) |
| 13 | 20–21 | [Multi-GPU, NCCL, DP/TP/PP/EP](lessons/13-distributed/README.md) |
| 14 | 22 | [Serving, vLLM/SGLang, квантование и SLA](lessons/14-serving/README.md) |
| 15 | 23–24 | [Capstone, интервью, разбор вакансий](lessons/15-capstone/README.md) |

Каждый урок находится в собственной папке: README.md (краткая теория), DEEP_DIVE.md (учебник с нуля до инженерных деталей, разбор математики и кода), PRACTICE.md, QUESTIONS.md, ANSWERS.md, quiz.json, math_lab.py, исходники GPU/CPU примеров и Makefile. 51 практический пример, 15 наглядных схем и 15 подробных разборов исходников; лабораторные по информатике, метрикам, LLM и распределённой нагрузке. В курсе 45 интерактивных вопросов с объяснениями и 90+ письменных задач/интервью; ещё 60 вопросов в общем тренажёре. [Учебный сайт](site/README.md). Открой [урок 01](lessons/01-environment/README.md) и проходи их по порядку.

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
