# Урок 01 · Подготовка рабочего места

**Начни здесь:** [объяснение простыми словами](START_HERE.md). Не пропускай вводный этап.

[Маршрут](../../PLAN.md) · [Дальше → C++](../02-cpp/README.md)


**Полный урок:** [подробное объяснение и математика](DEEP_DIVE.md) · [математический пример](math_lab.py) · [вопросы собеседования](QUESTIONS.md) · [ответы](ANSWERS.md).

[Наглядные схемы](VISUAL.md) · [Термины по-русски](TERMS.md) · [Подробный разбор исходников](CODE_GUIDE.md) · [Практика и самопроверка](PRACTICE.md) · [Общий маршрут](../../PLAN.md)

Команды в теории запускай из корня репозитория. Чтобы запускать только этот урок из его папки, используй `make run`.

**Цель:** понять, что запускает CPU, что GPU, и собрать первый бинарник. Не путай версию драйвера с CUDA Toolkit: nvidia-smi сообщает поддерживаемый драйвером уровень CUDA, nvcc — версию установленного компилятора.

## Linux / WSL2 / Windows
1. Открой терминал. В Windows удобен WSL2 Ubuntu; драйвер NVIDIA устанавливается на Windows-хосте, не ставь Linux kernel driver внутри WSL. Следуй [официальной инструкции WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html). На Linux пользуйся [рекомендациями установки CUDA](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/).
2. Проверь `nvidia-smi`, `nvcc --version`, `g++ --version`, `python3 --version`. Если GPU нет, выполняй CPU задачи до этапа 3, а GPU практику проходи позже на разрешённой машине. Не считай software/CPU настоящим CUDA.
3. `make -C lessons/01-environment run`. Создай ветку `student/week01`, меняй учебные файлы в своей копии, сохраняй результаты.
4. Выбери совместимый Toolkit по [официальной установке](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/) и [CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/index.html). Фиксировать версию 12.5 не требуется. `make cuda-build` использует [nvcc -arch=native](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html), затем `make cuda-test`. Если компилируешь для другого GPU, выбери SM из [списка GPU](https://developer.nvidia.com/cuda-gpus) и проверь `nvcc --list-gpu-code`; например, `make cuda-build ARCH=80`. При смене SM/Toolkit выполни `make clean` перед сборкой.
5. Для понимания компиляции без Make запусти из корня: `nvcc -std=c++17 -O3 -arch=native -Iinclude lessons/04-cuda-runtime/01_index.cu -lcublas -o first-kernel`, затем `./first-kernel` (Linux/WSL). Make только автоматизирует такие шаги.

## Необязательная контейнерная среда
Docker и GitHub Actions не входят в обязательные задания. Если удобно изолировать Toolkit, установи Docker Engine и NVIDIA Container Toolkit. Из корня: `docker build -t cuda-train .`, `docker run --rm --gpus all cuda-train make cuda-test`. Образ по умолчанию использует CUDA 12.5.1 как воспроизводимый пример; можно передать `--build-arg CUDA_IMAGE=...` с подходящим официальным devel-образом. Убедись, что его Toolkit, драйвер и GPU совместимы. Не устанавливай контейнерный драйвер вместо драйвера хоста.

## Что означают ошибки
- nvcc not found: нет Toolkit или PATH не настроен; GPU может быть виден.
- no CUDA-capable device: нет доступа к GPU; проверяй контейнер/драйвер.
- no kernel image available: несовместимый target architecture.
- unsupported driver/runtime: проверь матрицу [CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/index.html). Не меняй системный драйвер без необходимости.

**Задачи:** записать GPU, SM, VRAM, OS, compiler, driver/toolkit (или «GPU отсутствует»). Собрать все CPU тесты, объяснить этапы preprocess/compile/link/run. Gate: можешь воспроизвести команды из чистой копии и не скрываешь ограничения среды.
