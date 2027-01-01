# Передовой CUDA 13.5: от Ampere до Rubin

Отдельный маршрут после базового курса. В январе 2027 официальные документы NVIDIA описывают CUDA Toolkit 13.5 и 13.5 Update 1. Не заменяем установленное учебное окружение насильно: старый драйвер, конкретная видеокарта, библиотека и ядро могут требовать другую версию. Здесь точно отделены выпущенные возможности, preview (предварительная версия) и учебные модели. Аппаратных замеров Rubin в этом курсе нет.

## 1. Выбираем Toolkit и драйвер под реальную видеокарту

Toolkit — набор компилятора, заголовков, библиотек и инструментов. Драйвер — системный слой управления GPU. CUDA runtime — библиотека, которой приложение пользуется во время исполнения. Если `nvidia-smi` пишет CUDA 13.x, это показатель возможностей драйвера, а не доказательство установки компилятора 13.x. `nvcc --version` отвечает именно про Toolkit.

Официальные [release notes 13.5](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-toolkit-release-notes/index.html) указывают, что minor compatibility (ограниченная совместимость внутри 13.x) начинается с R580; новые 13.5 возможности и новые платформы требуют поддерживающего R620 или позже. Не путай возможность загрузить старое приложение с поддержкой новой инструкции. Сверяй точную версию драйвера, платформу системы, Compute Capability и документацию.

На Windows/WSL не устанавливай драйвер Linux ядра внутри контейнера. Используй совместимый драйвер на Windows и GPU passthrough. Для старого Debian/A40 оставляй совместимое окружение; расширенный 13.5 профиль запускается отдельно, после проверки.

## 2. Практика Docker 13.5 без изменения основного окружения

Документированный официальный CUDA 13.5.0 devel-образ Ubuntu 24.04 существует: [Docker Hub](https://hub.docker.com/layers/nvidia/cuda/13.5.0-devel-ubuntu24.04/images/sha256-13adcab240e4d8fde48262f293881afd5cc61ac639a3f6bc911d7b8d8e8bc4d0). `devel` значит, что образ включает компилятор и средства разработки; `runtime` только для исполнения. Не сравнивай разные образы как одну среду.

В каталоге репозитория в PowerShell:
```powershell
docker pull nvidia/cuda:13.5.0-devel-ubuntu24.04
docker run --rm --gpus all -v "${PWD}:/course" -w /course nvidia/cuda:13.5.0-devel-ubuntu24.04 bash -lc "nvidia-smi && nvcc --version"
```
Для A40 компилируй sm_86, RTX 4060 — sm_89. Если есть нужные инструменты make/GCC, `make cuda-build ARCH=86` или `ARCH=89`. Для новой карты сначала `nvcc --list-gpu-code`, runtime device properties и документация. Образ официальный; его многогигабайтная загрузка и запуск на твоей GPU должны быть выполнены отдельно, не считаются проверенными здесь.

Для PyTorch не подменяй wheel/binary случайными CUDA-библиотеками из нового Toolkit: проверь supported PyTorch build, ABI, версию подходящего Triton и backend. Существующий учебный cu128 dev образ остаётся воспроизводимым.

## 3. Compute Capability, SASS, PTX и fatbin

Compute Capability (CC) — номер набора возможностей устройства, например Ampere A40 8.6, Ada RTX 4060 8.9, Hopper 9.0, поколения Blackwell имеют несколько значений, Vera Rubin в 13.5 включает 10.7. Не своди все модели поколения к одной точной цифре. Проверяй [таблицу NVIDIA](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/05-appendices/compute-capabilities.html).

PTX — виртуальный набор инструкций; SASS — машинные инструкции конкретной GPU. Cubin — скомпилированный GPU binary; fatbin может включать несколько GPU binary и PTX. Компилятор может создать разные реализации; драйвер способен JIT-компилировать совместимый PTX. Не обещай JIT на старом драйвере для нового PTX.

```bash
nvcc --list-gpu-arch
nvcc --list-gpu-code
# Поддержка A40 и RTX 4060, если compiler их перечислил
nvcc -std=c++17 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 lessons/04-cuda-runtime/00_first_kernel.cu -o first
cuobjdump --dump-sass first
```
Два варианта binary не означают, что обе карты одновременно исполняют kernel. При запуске выбирается соответствующий код. [CUDA Platform](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/01-introduction/cuda-platform.html).

## 4. CUDA Tile: программируем плитками, а не отдельными потоками

SIMT (single instruction, multiple threads) — задаём логику потока. Tile (плитка) — задаём операции над небольшим многомерным массивом; компилятор решает размещение на потоках блока. В CUDA Tile C++ и cuTile Python используются общие семантики Tile IR. Передавать код на другой GPU можно только при наличии соответствующего backend/функционала.

Пример массива 10 элементов с плиткой 4: плитки [0..3], [4..7], [8..11]. Последняя загружает 2 корректных элемента, недостающие заполняются нейтральными значениями по выбранной load policy. Запись должна ограничивать хвост. Математически это тот же алгоритм, что у обычного CUDA kernel и Triton mask.

Схема, не компилируемый API:
```text
tile_id -> load_tile(A, pad=0)
        -> вычисление над всеми элементами плитки
        -> store_tile(C, допустимые границы)
```
Прочитай действительные CUDA Tile примеры в [Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-tile-kernels.html). Сначала повтори vector add и матрицу на малых формах; сравни с CPU и SIMT, отдельно проверь несовместимую архитектуру. Tile не делает все операции автоматически быстрыми.

## 5. TMA, WGMMA, Tensor Memory и инструкции нового поколения

TMA (Tensor Memory Accelerator) переносит многомерные блоки между поддерживаемыми областями памяти без ручного копирования каждым потоком. WGMMA означает warp-group matrix multiply-accumulate, матричное умножение на группе warp в поддерживаемом режиме Hopper. На Blackwell и последующих GPU набор матричных возможностей включает tcgen05 и специальные ресурсы, включая Tensor Memory; доступность точной инструкции определяется CC и формой.

Математика: GEMM 16×16×16 имеет около 8192 FLOP (2×16³). Если два входа FP16 каждый 16×16×2 байта, всего 1024 байта входов до вывода и повторного чтения; арифметическая интенсивность только по этим входам 8 FLOP/B. Организуй повторное использование между плитками, но учитывай output, scales и реальные транзакции.

Не писать raw PTX первым шагом: используем [CUTLASS](https://github.com/NVIDIA/cutlass), cuBLASLt и kernel профили. Измеряем корректность, latency,фактический путь инструкций отдельно на каждой архитектуре; недоступное оборудование помечаем. [Compute capabilities](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/05-appendices/compute-capabilities.html).

## 6. Thread block clusters и разделение ресурсов

Обычные CUDA blocks независимы с точки зрения планирования. Cluster — группа совместно планируемых блоков (поддержка зависит от CC), которая может использовать распределённую shared memory в поддерживаемых условиях. Не считать, что shared память глобальна для всех блоков. Межблочные зависимости требуют корректной синхронизации, иначе результат не определён.

Blackwell поддерживает cluster launch control (управление получением следующей работы), что помогает распределять неоднородные задачи. Например 4 задачи длиной 1,1,1,9 условных единиц: фиксированное назначение может оставить один исполнитель работать 9, пока другие простаивают; динамическая очередь уменьшает неравномерность в некоторых workloads, но не ускоряет самую длинную неразделимую задачу автоматически. Измерять хвост, overhead и правильность.

[CUDA feature survey](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/03-advanced/feature-survey.html).

## 7. Programmatic Dependent Launch: перекрываем зависимые CUDA kernels

Обычно в stream B, зависящий от A, начинает работу после завершения A. Но B может иметь независимую подготовительную часть, например инициализацию или чтение своих констант. На CC ≥9.0 поддерживается programmatic dependent launch: первичное ядро уведомляет о возможности раннего запуска, вторичное может выполнить независимую часть и обязано дождаться доступности данных A через предусмотренную синхронизацию. 

Пример: A занял 5 ms, B готовится 2 ms и вычисляет 3 ms. Идеально 5+2+3=10 ms без перекрытия и 5+3=8 ms при полном перекрытии подготовки. Это оценка, не аппаратный замер; overlap opportunistic, не гарантируется. 
Названия API: `cudaLaunchAttributeProgrammaticStreamSerialization`, `cudaTriggerProgrammaticLaunchCompletion`, `cudaGridDependencySynchronize`. Сам trigger не гарантирует безопасное чтение данных.
[Официальный пример и ограничения](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html).

## 8. Green contexts и locality domains в Rubin

Green context — механизм выделить определённые SM (Streaming Multiprocessors, блоки вычислителей) для работы приложения через совместимый API. Locality domain — область GPU, рядом с определёнными вычислительными и памятью ресурсами. На архитектурах с несколькими областями можно размещать работу и память ближе друг к другу. Корректная программа может работать без ручной локализации; цель — измеримая производительность.

Пример: условный GPU разделён на две области по 40 SM. Одной задаче выделили 40, другой 40; это не значит, что скорость каждой ровно половина полной, потому что память, частоты и алгоритм могут ограничивать иначе. В 13.5 API resource discovery и backfill позволяют управлять компромиссом между локальностью и использованием свободных ресурсов. Не предполагай возможность на любой GPU.
[Locality domains](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/04-special-topics/locality-domains.html) и [Green contexts](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-driver-api/cuda_driver_api/group__CUDA__GREEN__CONTEXTS.html).

## 9. CUDA Tile multi-GPU: NVLink, NVSwitch, unicast и multicast

NVLink — канал GPU обмена, NVSwitch — коммутатор совместимой системы, unicast — адресуем конкретное устройство, multicast — операция нескольким участникам в поддерживаемой конфигурации. CUDA Tile 13.5 добавляет соответствующие пути для поддерживаемых fabric, включая операции редукции на NVSwitch с NVLink SHARP. Это не работает автоматически на двух PCIe A40 как на NVSwitch Rubin.

Учебный расчёт: две GPU имеют вектор [1,2] и [3,4]. При SUM результат [4,6]. Где физически хранится результат, как выполняется копирование/редукция, какие устройства участвуют — решает поддерживаемое API. Сравнить ordinary NCCL baseline с специальным путём на реальном fabric; замерять GB/s, latency и корректность, не переносить показатели vendor demo на своё оборудование.
[Обзор CUDA 13.5](https://developer.nvidia.com/blog/nvidia-cuda-13-5-brings-nvidia-vera-rubin-ga-support/).

## 10. CUDA Tile + SIMT interop: экспериментальный трек 13.5

Interop (взаимодействие) даёт tile-kernel возможность вызывать поддерживаемую библиотечную SIMT device функцию внутри ядра; данные могут остаться в регистрах/shared вместо промежуточного глобального массива. В 13.5 эта возможность **preview**. Сборка библиотек и компилятор должны совпадать по поддерживаемой версии; preview Tile IR не совместим автоматически с последующими релизами.

Пример: если 1 млн FP32 элементов записываются между двумя ядрами и затем читаются, минимальные лишние байты 2×4×1 000 000=8 MB. Это только потенциальная экономия трафика — fusion может увеличить регистры и ухудшить occupancy. Измеряй результат на тех же входах и форме.

Официальные инструкции NVIDIA указывают `--tile-preview simt` для nvcc или preview пакет cuTile Python для соответствующей версии. Не добавляй эти флаги в базовый 12.8 проект и не считай preview промышленно стабильным. Самостоятельно изучи [Tile/SIMT interop](https://developer.nvidia.com/blog/combine-tile-code-and-simt-library-calls-in-one-kernel-with-nvidia-cuda-tile/) и [Tile IR 13.5](https://docs.nvidia.com/cuda/tile-ir/13.5/sections/prog_model.html).
