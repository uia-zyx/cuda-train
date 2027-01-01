# Готовая среда разработки CUDA и LLM в Docker

На телефоне можно читать учебник и выполнять интерактивные тесты без контейнеров. На компьютере нужна практическая среда: инструменты пересобирать и зависимости переустанавливать не придётся при каждом обновлении урока.

## 1. Какой образ выбрать

| Образ | Что внутри | Для чего |
|---|---|---|
| `cuda-dev` | Ubuntu 22.04, Python 3.10, C++/GCC, NVCC CUDA 12.8, cuBLAS, CUDA Compute Sanitizer, Nsight Systems/Compute, CMake, Ninja, Git | Уроки 1–9, CUDA kernels (вычислительные ядра), профилирование |
| `llm-dev` | CUDA 12.8 NVCC/инструменты, PyTorch 2.10.0+cu128, совместимый Triton 3.6.0, Transformers, Accelerate, Datasets, NumPy, SafeTensors | Уроки 10–15, обучение, собственные операторы PyTorch, Triton, распределённые вычисления |
| `llm-server` | Отдельный официальный vLLM OpenAI-compatible server (CUDA 12.9.1) | Практика инференса и нагрузочного тестирования, только по отдельной команде |

Первые два образа включают снимок исходников курса. Compose монтирует вашу рабочую копию поверх него, поэтому изменения в Git доступны немедленно без пересборки. Веса LLM в собственных образах **не включены**, они слишком большие и имеют отдельные лицензии. Инфраструктурные контейнеры не требуются для чтения курса.

CUDA 12.8.1 выбрана как воспроизводимая базовая версия, не как единственно допустимая. PyTorch cu128 и компилятор CUDA 12.8 согласованы. Версию можно заменить явными аргументами сборки (ниже). Образы предназначены для Linux/x86-64, включая Docker Desktop/WSL2 на Windows.

## 2. Подготовка Windows / Linux

- Установите [Docker Desktop с WSL2 backend и поддержкой GPU](https://docs.docker.com/desktop/features/gpu/) в Windows. На обычном Linux установите Docker и [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- Требуется NVIDIA GPU и совместимый **драйвер на хосте**. Для CUDA 12.8 Update 1 ориентируйтесь на версию драйвера NVIDIA 570.124.06+ на Linux или 572.61+ на Windows для полного набора возможностей этого Toolkit; более новые драйверы также подходят. Ограниченная совместимость старых драйверов CUDA 12.x не гарантирует PTX JIT (компиляцию промежуточного кода во время запуска). См. [официальные примечания NVIDIA](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html). Не устанавливайте драйвер ядра Linux внутрь WSL или учебного контейнера.
- Проверка passthrough (проброса GPU) до любых больших скачиваний:

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
docker compose version
```

Контейнеры не имеют «виртуальной видеокарты», если хост не передал ей вычислительные ресурсы. `nvidia-smi` сообщает возможности драйвера и модель GPU, `nvcc --version` — версию установленного компилятора. Это разные вещи.

## 3. Скачать только нужный образ и открыть терминал

Из корня репозитория:

```bash
git clone https://github.com/uia-zyx/cuda-train.git
cd cuda-train

# CUDA C++ (скачать один раз):
docker compose -f compose.dev.yml pull cuda-dev
docker compose -f compose.dev.yml run --rm cuda-dev bash

# Или Python / PyTorch / LLM:
docker compose -f compose.dev.yml pull llm-dev
docker compose -f compose.dev.yml run --rm llm-dev bash
```

Linux: если UID пользователя не 1000, перед запуском выполните:

```bash
export CUDA_TRAIN_UID="$(id -u)" CUDA_TRAIN_GID="$(id -g)"
```

На Windows стандартный вариант с UID=1000 обычно достаточен. Для максимальной скорости компиляции clone в файловую систему WSL2 (например /home/student), а не в /mnt/c. Все файлы уроков, результаты и изменения в каталоге монтируются в `/course`. Кэш PyTorch/Triton/Hugging Face находится в `.cuda-train-cache/` и сохраняется после остановки. Не добавляйте его в Git. Контейнер запускается непривилегированным пользователем, без доступа к Docker socket.

Образы размещаются в GitHub Container Registry (GHCR) workflow [CUDA and LLM development images](../.github/workflows/dev-images.yml). Готовность проверяйте во вкладке Actions: сборка, компиляция и CPU smoke должны завершиться успешно и показать digest (контрольный идентификатор содержимого). До первого успешного workflow реестровый тег может отсутствовать.

```bash
docker pull ghcr.io/uia-zyx/cuda-train-cuda-dev:cuda12.8-v1
docker pull ghcr.io/uia-zyx/cuda-train-llm-dev:torch2.10-cu128-v1
```

Также публикуются `latest` и `sha-<полный commit SHA>`. Теги `latest` и версионные теги могут обновляться при новых сборках, `sha-...` связывает образ с ревизией курса; для точного воспроизведения фиксируйте опубликованный `image@sha256:...` digest и сохраняйте версии зависимостей.

Новый пакет GHCR может быть приватным даже у публичного репозитория. Если pull отклонён, проверьте доступ на GitHub Packages: владелец может сделать пакет публичным или войти с токеном GitHub с правом `read:packages` через `docker login ghcr.io`. Токен не записывайте в Compose, Dockerfile, .env, Git или командную строку. См. [официальную документацию GHCR](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry). Локальная сборка (раздел 6) не требует GHCR.

### Долгоживущий контейнер для IDE

```bash
docker compose -f compose.dev.yml up -d cuda-dev
docker compose -f compose.dev.yml exec cuda-dev bash
docker compose -f compose.dev.yml stop cuda-dev
```

В VS Code используйте Dev Containers → Attach to Running Container (присоединиться к запущенному контейнеру), если расширение установлено. Не запускайте одновременно тяжёлые GPU-упражнения и сервер на одной видеокарте.

## 4. Что выполнить в контейнере

**cuda-dev** (команды из /course):

```bash
nvcc --version
nvidia-smi
make cpu-test python-test
make cuda-test ARCH=native
make sanitize ARCH=native
nsys --version
ncu --version
```

`ARCH=native` выбирает архитектуру видимой видеокарты. Без GPU можно только компилировать, например `make cuda-build ARCH=86` (A40) или `make cuda-build ARCH=89` (RTX 4060). После смены архитектуры `make clean`, чтобы не использовать старые бинарники. См. [урок 4](../lessons/04-cuda-runtime/README.md), [урок 8](../lessons/08-profiling/README.md).

**llm-dev**:

```bash
python -c "import torch,triton; print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.is_available())"
python lessons/11-pytorch/tiny_train.py --device cpu --steps 10
python lessons/11-pytorch/tiny_train.py --device cuda --steps 100
python lessons/11-pytorch/attention.py --device cuda --tokens 128
python lessons/11-pytorch/custom_op.py
python lessons/12-triton/kernels.py
python lessons/12-triton/matmul.py
torchrun --standalone --nproc-per-node=1 lessons/13-distributed/collectives.py --backend nccl
```

Для настоящего NCCL all-reduce на двух GPU используйте `--nproc-per-node=2` только если видны две физические GPU. CPU (Gloo) проверяется без GPU: `torchrun --standalone --nproc-per-node=2 lessons/13-distributed/collectives.py --backend gloo`. PyTorch wheel содержит собственные совместимые CUDA-библиотеки, не переустанавливайте torch из другого индекса внутри этого образа. Классические standalone CUDA C++ упражнения с cuBLAS запускайте в `cuda-dev`. В `llm-dev` есть NVCC и заголовки для расширений PyTorch, но для экономии объёма нет дополнительной полной копии CUDA-библиотек разработки.

Профилировщики по умолчанию включены в cuda-dev; часть счётчиков GPU может требовать разрешения администратором драйвера. Не запускайте контейнер в privileged-режиме ради профиля. При несовместимом устройстве или WSL2 выбирайте доступные средства измерения и честно фиксируйте отсутствие счётчиков.

**Без физического GPU** можно использовать образ напрямую (без Compose GPU reservations и без --gpus):

```bash
docker run --rm ghcr.io/uia-zyx/cuda-train-cuda-dev:cuda12.8-v1 make cpu-test python-test
docker run --rm ghcr.io/uia-zyx/cuda-train-cuda-dev:cuda12.8-v1 make cuda-build ARCH=89
docker run --rm ghcr.io/uia-zyx/cuda-train-llm-dev:torch2.10-cu128-v1 python lessons/11-pytorch/tiny_train.py --device cpu --steps 2
```

Это проверка CPU или компиляции, не доказательство скорости GPU.

## 5. Отдельный vLLM-сервер: только для лабораторной об инференсе

`llm-server` — официальный образ [vLLM v0.11.2 (CUDA 12.9.1)](https://docs.vllm.ai/en/v0.11.2/getting_started/installation/gpu.html), а не новая установка в llm-dev. Два учебных dev-образа используют CUDA 12.8.1; отдельный сервер vLLM — CUDA 12.9.1 ([исходный Dockerfile](https://github.com/vllm-project/vllm/blob/v0.11.2/docker/Dockerfile)). Для сервера проверьте совместимость отдельно: `docker compose -f compose.dev.yml run --rm --entrypoint nvidia-smi llm-server` (скачает образ, но не веса модели). Его пакет очень большой (проверенный manifest amd64 — примерно 14 GB сжатых слоёв). Перед запуском проверьте свободное место, VRAM, карточку и лицензию модели. По умолчанию выбрана небольшая публичная [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) с учебным контекстом 2048, не большой checkpoint. Команда загружает модель явно по вашему запросу; до её запуска ничего не скачивается.

```bash
docker compose -f compose.dev.yml --profile serving up -d llm-server
docker compose -f compose.dev.yml logs -f llm-server
```

При готовности с компьютера откройте `http://127.0.0.1:8000/v1/models` и `http://127.0.0.1:8000/metrics`. Порт публикуется только на loopback (локальный компьютер). По умолчанию API без аутентификации для учебной локальной среды: не выставляйте его наружу.

В другом терминале выполните реальные SSE запросы из той же Compose-сети (внутреннее имя сервера llm-server):

```bash
docker compose -f compose.dev.yml run --rm llm-dev python lessons/14-serving/benchmark.py --url http://llm-server:8000/v1/chat/completions --model Qwen/Qwen2.5-0.5B-Instruct --requests 8 --concurrency 1
docker compose -f compose.dev.yml run --rm llm-dev python lessons/14-serving/benchmark.py --url http://llm-server:8000/v1/chat/completions --model Qwen/Qwen2.5-0.5B-Instruct --requests 32 --concurrency 8
docker compose -f compose.dev.yml stop llm-server
```

Профиль использует eager mode для ограниченной памяти (отсутствие CUDA Graphs при сравнении явно учитывать), максимум 8 последовательностей и долю GPU памяти 0.75. Это не гарантия вместимости любой GPU: ошибки OOM зависят от карты, других процессов, версии runtime, контекста и модели. Кэш Hugging Face остаётся в томе `llm-model-cache` при `docker compose stop` и обычном `down`. Не используйте `down -v`, если хотите сохранить модель. Для других архитектур / версий задайте `CUDA_TRAIN_MODEL` и `CUDA_TRAIN_SERVER_IMAGE` (проверьте совместимость). Не запускайте неаудированные model remote-code integrations.

## 6. Локальная сборка / другая версия Toolkit

Если образ GHCR ещё строится или нужна другая конфигурация:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.cuda-dev -t cuda-train-cuda-dev:local .
docker build --platform linux/amd64 -f docker/Dockerfile.llm-dev -t cuda-train-llm-dev:local .
```

Выберите локальный образ для Compose:

```bash
CUDA_TRAIN_CUDA_IMAGE=cuda-train-cuda-dev:local docker compose -f compose.dev.yml run --rm cuda-dev bash
CUDA_TRAIN_LLM_IMAGE=cuda-train-llm-dev:local docker compose -f compose.dev.yml run --rm llm-dev bash
```

PowerShell:

```powershell
$env:CUDA_TRAIN_CUDA_IMAGE = "cuda-train-cuda-dev:local"
docker compose -f compose.dev.yml run --rm cuda-dev bash
$env:CUDA_TRAIN_LLM_IMAGE = "cuda-train-llm-dev:local"
docker compose -f compose.dev.yml run --rm llm-dev bash
```

Базовый NVIDIA manifest закреплён по digest (официальный 12.8.1-base-ubuntu22.04), из официального CUDA APT-репозитория устанавливаются только необходимые пакеты CUDA 12.8. Это меньше, чем официальный полный devel-образ. Версии Debian пакетов обновляются внутри CUDA minor; версия исходного кода определяется SHA. Можно отключить дополнительные Nsight инструменты, например:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.cuda-dev --build-arg WITH_NSIGHT=0 -t cuda-train-cuda-dev:local .
```

И наоборот, установить Nsight в LLM dev:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.llm-dev --build-arg WITH_NSIGHT=1 -t cuda-train-llm-dev:local .
```

Для смены CUDA задайте `CUDA_BASE_IMAGE` (официальный NVIDIA **base** Ubuntu 22.04 с нужным Toolkit), `CUDA_TOOLKIT_MM` (например 12.6), `CUDA_VALIDATE_ARCHES` (например "86 89"). Для llm-dev одновременно необходимо подобрать совместимые `TORCH_VERSION`, `PYTORCH_INDEX`, `EXTENSION_ARCH`. Сверяйте [официальную таблицу колес PyTorch](https://pytorch.org/get-started/previous-versions/) и проверяйте `torch.version.cuda` — сборка сама отклонит несовпадение. Не меняйте только CUDA base, оставив не совпадающий torch wheel.

При локальной сборке BuildKit переиспользует слои APT и Python отдельно от исходников; в GitHub Actions используются изолированные caches для обоих образов. Обновление исходников в Compose не требует новой сборки. Не полагайтесь на кеш как на единственное хранение данных.

## 7. Что именно проверяется автоматикой

- cuda-dev: четыре базовых C++ программы, все CPU/Python тесты курса, **компиляция** CUDA примеров для sm_86 и sm_89; проверка версий компилятора, sanitizer и профилировщиков.
- llm-dev: совпадение CUDA в PyTorch с Toolkit, импорт PyTorch/Triton/LLM библиотек, реальная компиляция custom op, регистрация и CPU dispatch, CPU autograd, обучение маленького Transformer, SDPA и распределённый Gloo-тест. Вся матричная операция CUDA на устройстве остаётся вашим самостоятельным практикумом.
- GitHub Actions обычного типа не предоставляет нам физическую NVIDIA GPU. GPU-скорость, CUDA runtime, Nsight counters, NCCL между GPU, vLLM и модель не утверждаются без запуска на реальной машине.
- В workflow используется `GITHUB_TOKEN` с rights `packages: write` только на main. Токены не передаются в аргументы образа и не попадают в Docker layers.

## Первоисточники и подтверждение выбора версий

- [Нативный NVIDIA CUDA base на Docker Hub](https://hub.docker.com/r/nvidia/cuda/tags?name=12.8.1-base-ubuntu22.04) — проверен manifest `sha256:001469ea0f3dec85a1ca929aeea3b58ae369d4c11228b10aec1f642bb6ca7a6f`; AMD64 layer manifest `sha256:e869de8a68e95272e51c4c7071b1d39941aaab707f9bc051a99062a3791448b1`.
- [Официальный CUDA APT repository Ubuntu 22.04 x86-64](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/) — проверены пакеты cuda-nvcc-12-8, cuda-cudart-dev-12-8, cuda-cuobjdump-12-8, cuda-nvdisasm-12-8, cuda-sanitizer-12-8, cuda-nvtx-12-8, libcublas-dev-12-8, cuda-nsight-systems-12-8, cuda-nsight-compute-12-8.
- [PyTorch cu128 wheels](https://download.pytorch.org/whl/cu128/torch/) — проверен Linux CPython 3.10 wheel 2.10.0+cu128 и официальная metadata с зависимостью triton==3.6.0. Дополнительные библиотеки в [requirements-llm.txt](requirements-llm.txt) фиксируются отдельно.
- [Docker Compose GPU reservations](https://docs.docker.com/compose/how-tos/gpu-support/) — GPU передаётся только сервисам с явной NVIDIA reservation.
- [vLLM official image](https://hub.docker.com/r/vllm/vllm-openai/tags?name=v0.11.2) — отдельный подтвержденный manifest `sha256:2c908d5a84ed251b6a17d179f42d06df1aff353007779ac5eecd8a0ea3fe9331`.
