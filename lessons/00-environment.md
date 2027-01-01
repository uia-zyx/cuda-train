# 00 · Подготовка рабочего места
[Маршрут](../PLAN.md) · [Дальше → C++](01-cpp.md)

**Цель:** понять, что запускает CPU, что GPU, и собрать первый бинарник. Не путай версию драйвера с CUDA Toolkit: nvidia-smi сообщает поддерживаемый драйвером уровень CUDA, nvcc — версию установленного компилятора.

## Linux / WSL2 / Windows
1. Открой терминал. В Windows удобен WSL2 Ubuntu; драйвер NVIDIA устанавливается на Windows-хосте, не ставь Linux kernel driver внутри WSL. Следуй [официальной инструкции WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html). На Linux пользуйся [рекомендациями установки CUDA](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/).
2. Проверь `nvidia-smi`, `nvcc --version`, `g++ --version`, `python3 --version`. Если GPU нет, выполняй CPU задачи до этапа 3, а GPU практику проходи позже на разрешённой машине. Не считай software/CPU настоящим CUDA.
3. `make cpu-test python-test`. Создай ветку `student/week01`, меняй учебные файлы в своей копии, сохраняй результаты.
4. `make cuda-build ARCH=86` (Ampere A40 sm_86; Ada RTX4060 sm_89). Выбирай архитектуру по [списку GPU](https://developer.nvidia.com/cuda-gpus), а не по объёму VRAM. Убедись, что nvcc поддерживает её. `make cuda-test ARCH=86`.
5. Для Docker: Docker Engine + NVIDIA Container Toolkit, `docker run --rm --gpus all nvidia/cuda:12.5.1-base-ubuntu22.04 nvidia-smi`; затем команды README. Образ devel содержит компилятор. На WSL GPU может быть доступен только в поддерживаемом режиме Docker.

## Что означают ошибки
- nvcc not found: нет Toolkit или PATH не настроен; GPU может быть виден.
- no CUDA-capable device: нет доступа к GPU; проверяй контейнер/драйвер.
- no kernel image available: несовместимый target architecture.
- unsupported driver/runtime: проверь матрицу [CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/index.html). Не меняй системный драйвер без необходимости.

**Задачи:** записать GPU, SM, VRAM, OS, compiler, driver/toolkit (или «GPU отсутствует»). Собрать все CPU тесты, объяснить этапы preprocess/compile/link/run. Gate: можешь воспроизвести команды из чистой копии и не скрываешь ограничения среды.
