# Инженерия CUDA-ядер: 14 углублённых практических уроков


Из корня репозитория запусти `python3 lessons/05-memory/hardware_depth_lab.py` или `make cuda-depth-build ARCH=89` (RTX 4060; для A40 ARCH=86). После сборки на собственной GPU: `./build/cuda/hardware_depth_cuda`. В командах ниже с короткими именами файлов перейди в lessons/05-memory.

Этот блок продолжает базовые уроки CUDA. Здесь учимся не просто вызвать kernel, а объяснить конкретную причину его скорости, прочитать сгенерированный машинный код, посчитать локальные ограничения, исправить гонки и сохранить воспроизводимый результат. Опора — первичная документация NVIDIA CUDA 12.8 Update 1 (PTX 8.7), совместимая с основным CUDA Dev образом курса; для новых архитектур проверяйте аппаратные возможности, драйвер и поддержку конкретного Toolkit. Числа ниже являются **учебными моделями**, а не результатами профилирования физических GPU. Нужен реальный тест каждой целевой GPU — A40 (SM 8.6), RTX 4060 (SM 8.9), H100 (SM 9.0), B200 (SM 10.0) и desktop Blackwell (SM 12.0). CPU-лаборатория [hardware_depth_lab.py](lessons/05-memory/hardware_depth_lab.py) проверяет арифметику, а [hardware_depth_cuda.cu](lessons/05-memory/hardware_depth_cuda.cu) предлагает локальный hands-on для GPU (не используйте чужое или production-устройство без разрешения). Если установленный инструментарий не поддерживает конкретную функцию, fallback и отсутствие результата документируются честно.

## 01. Что компилятор реально сделал: PTX, SASS, cubin и fatbin

**Идея.** `nvcc` отделяет host code (код CPU) от device code (код GPU). PTX — виртуальный набор инструкций NVIDIA, текстовое промежуточное представление. `ptxas` превращает его в SASS — машинные инструкции конкретной GPU. Cubin — бинарный файл для GPU. Fatbin хранит варианты бинарников и/или PTX, а драйвер выбирает совместимый образ или выполняет JIT (компиляцию при запуске). PTX — не конечный машинный код: похожие строки PTX могут стать различным числом SASS инструкций на Ampere и Ada. Множество имён `%r*` в PTX не равно физическим регистрам после компиляции.

**Практика внутри CUDA Dev.** Откройте каталог с файлом `hardware_depth_cuda.cu`. Для A40 нужен `sm_86`, для RTX 4060 `sm_89`; сначала `nvcc --version`, `nvcc --list-gpu-code`, `nvcc --list-gpu-arch`. Убедитесь, что бинарные утилиты установлены, и создайте отдельный рабочий каталог. Три независимых артефакта:

```bash
# PTX: виртуальная цель, анализ промежуточного кода.
nvcc -O3 -std=c++17 -arch=compute_86 -ptx hardware_depth_cuda.cu -o depth.ptx
# CUBIN: конкретная архитектура, анализ реального машинного кода.
nvcc -O3 -std=c++17 -lineinfo -arch=sm_86 -cubin hardware_depth_cuda.cu -o depth.cubin
nvdisasm depth.cubin > depth.sass
# Fatbin в исполняемом приложении: две нативные цели + PTX.
nvcc -O3 -std=c++17 -lineinfo -Xptxas=-v \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_86,code=compute_86 \
  hardware_depth_cuda.cu -o depth
cuobjdump --dump-ptx depth > embedded.ptx
cuobjdump --dump-sass depth > embedded.sass
cuobjdump --dump-resource-usage depth
```

`-lineinfo` помогает привязать профилировщик к строкам исходника при release-оптимизации; `-G` включает device debug и может менять оптимизации, поэтому его нельзя незаметно использовать для сравнения скорости. `-Xptxas=-v` выводит ресурсы kernel: registers, static shared memory, stack, spill stores/loads (выгрузки регистров). `-maxrregcount` иногда помогает occupancy, но может создать spill; это не штатный режим ускорения всех ядер.

Учебный пример: если целевой SM 8.9 и архив содержит cubin 8.6 и 8.9, есть нативная сборка для RTX 4060. Для H100 cubin 8.x не гарантирует работу; содержащийся совместимый PTX может быть скомпилирован под 9.0 при поддерживаемом драйвере, но это не означает использования всех Hopper-specific инструкций и не отменяет ограничения архитектурно-специфичных целей вроде `sm_90a`. Обратная совместимость более новой PTX версии со старым драйвером не гарантируется. Если нет подходящего образа, получите диагностируемую ошибку (`no kernel image available` и т.п.), а не автоматическое CPU исполнение CUDA kernel.

**Как анализировать.** Сравните только одинаковый kernel в PTX и SASS для одного SM, затем измените один параметр, например tile. Ищите загрузки (LDG), вычисления, shared/local обращения, прыжки и predication (условное выполнение). Мнемоники могут меняться между архитектурами; не угадывайте назначение по имени без Instruction Set Reference. Не считайте инструкции в статическом файле готовым FLOP/s: циклы, данные, активные lane и исполнение важнее числа строк.

Источник: [NVIDIA nvcc 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-compiler-driver-nvcc/index.html), [Binary Utilities 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-binary-utilities/index.html), [PTX ISA 8.7](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html).

**Вопрос:** Почему нельзя определить реальное число аппаратных регистров kernel, просто посчитав регистры `%r` в PTX?
**Ответ:** PTX виртуален; allocation, оптимизация и возможные spill определяются при компиляции под конкретный SM. Нужно смотреть `ptxas -v` и resource usage соответствующего cubin.

## 02. Coalescing глубже: 32-байтовые секторы и различие между L1, L2, DRAM

**Идея.** При warp instruction (операции группы из 32 lane) запросы чтения global memory объединяются в минимальное число нужных 32-байтовых секторов на CC≥6.0 в типичной модели 4-байтового доступа. Sector — единица обслуживания запроса, а не утверждение, что вся глобальная память всегда физически переносится именно такими пакетами. L1/L2 могут сохранить данные и предотвратить часть повторных чтений из DRAM; уровни кэша и контроллер памяти имеют свои метрики. Например, L1 запросов может быть много, а DRAM трафика мало при переиспользовании.

Считаем 32 lane с одним `float` (4 B) на каждую:

| Адрес lane i относительно начала выровненного массива | Уникальные 32 B секторы | Запрошено полезных байтов / секторных байтов |
|---|---:|---:|
| `4*i` | 4 | 128 / 128 = 100% |
| `4+4*i` | 5 | 128 / 160 = 80% |
| `8*i` | 8 | 128 / 256 = 50% |
| `32*i` | 32 | 128 / 1024 = 12.5% |

Это анализ одной инструкции, без кэш-хитов, повторных загрузок, выравнивания шире scalar и ECC. Не умножайте таблицу на число warp и не выдавайте сумму за измеренный DRAM bandwidth; соседний warp иногда переиспользует уже загруженный сектор. `float4` может породить векторную инструкцию при корректных alignment и codegen, но если каждый lane читает всего один компонент массива структур (AoS), четыре соседних компонента могут быть бесполезны. Structure of arrays (SoA) расположит одинаковые компоненты рядом и улучшит coalescing. В другом kernel, которому нужны все компоненты каждого объекта, AoS иногда оказывается удобно. Решать надо по конкретным access patterns.

```python
def sectors(stride, offset=0, size=4):
    return len({a // 32 for i in range(32)
                for a in range(offset + i*stride, offset + i*stride + size)})
assert [sectors(4), sectors(4,4), sectors(8), sectors(32)] == [4,5,8,32]
```

**L2 persistence.** На устройствах CC≥8.0 CUDA 11.0+ может выделить часть L2 для данных с persisting access policy; поддержка и величина зависят от устройство/режимов. `accessPolicyWindow` — диапазон global memory с заданным hit policy, `hitRatio` помогает ограничить долю окна, а не гарантирует 100% удержание. Если условный резерв равен 4 MiB, а два kernel каждое требуют 4 MiB, обещать обоим бессрочный полный кэш нельзя. При слишком сильной конкуренции за окно настройка может ухудшить другой поток. MIG и MPS имеют отдельные ограничения; проверьте параметры устройства/runtime прежде, чем включать persistence. Не изменяйте кэш policy всего приложения ради незамеренного локального теста.

**Практика.** `hardware_depth_cuda.cu` содержит `copy_stride` для stride 1/2/8 и offset 0/1 с проверкой результата. Запустите только после компиляции под видимую GPU, Nsight Compute `--section MemoryWorkloadAnalysis` должен показать различия запросов/секторов. Отдельно измеряйте L1/L2 hits, DRAM bytes, duration. Материал официального Best Practices Guide демонстрирует, почему соседние warp могут смягчить потери misalignment. Источник: [CUDA Best Practices 12.8, раздел 9.2.1 и 9.2.2](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory), [Ampere tuning 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/ampere-tuning-guide/index.html).

**Вопрос:** Для 32 lane, адрес `32*i`, каждый читает один float. Сколько 32 B секторов и почему результат не равен автоматически трафику DRAM?
**Ответ:** 32 сектора, 12.5% полезных байтов в секторной модели. L1/L2 кэширование, соседние запросы и работа контроллера меняют фактически перенесённые DRAM байты.

## 03. Shared memory: банк, broadcast, padding и swizzle

**Идея.** Shared memory (разделяемая память потоков одного блока) организована в 32 банка на CC 5.x и новее, последовательные 32-битные слова переходят в следующий банк. Одновременный запрос разных слов в одном банке может разделяться на дополнительные операции (bank conflicts). Один адрес, запрошенный несколькими lane для чтения, является особым случаем broadcast, это не 32-way conflict. Для 32-bit scalar доступа bank=`(byte_address/4) mod 32`. Не переносите простое правило на произвольные 64/128-битные vector load/store без учёта числа транзакций и реального SASS.

Блок хранит матрицу `float tile[32][32]`. При чтении столбца `tile[i][0]` индекс равен `32*i`, каждая lane берёт разное слово банка 0: классический 32-way конфликт в этой модели. `float tile[32][33]` превращает индекс в `33*i`, bank=`i mod 32`, все 32 lane идут в разные банки. Пример стоимости памяти: `32*32*4=4096 B`, padded `32*33*4=4224 B`, доплата лишь 128 B на плитку. Но при большом числе таких буферов даже padding может уменьшить число резидентных блоков. Также обратите внимание: запись несколькими потоками в одно слово не превращается в гарантированную безвредную broadcast — корректность записи обеспечивается отдельно.

```python
from collections import Counter

def conflict(stride):
    # Distinct scalar words per bank; identical word reads broadcast.
    words = {i*stride for i in range(32)}
    return max(Counter(w % 32 for w in words).values())
assert [conflict(s) for s in (0,1,2,16,32,33)] == [1,1,2,16,32,1]
```

Padding — не единственный вариант. Swizzle (перестановка битов адреса внутри плитки) может сохранить размер и разложить логически соседние данные по разным банкам для заданной инструкции. Например, у простой квадратной 32×32 матрицы `physical_col = logical_col XOR (row & 31)` даёт bijection: каждый row остаётся перестановкой 32 колонок, при переходе вниз по одному логическому столбцу `physical_col` меняется. Но писатель и читатель обязаны согласовать mapping, а глобальные загрузки должны сохранять coalescing. TMA/WMMA layouts и CUTLASS swizzle требуют собственных правил, нельзя вставить этот XOR в них без пересмотра контракта.

**Практика.** Измерьте оригинальное `lessons/05-memory/04_transpose.cu` либо два варианта своего transpose, одинаковые размеры (включая 31×33 и 1025×513), оба корректны. В ncu проверьте shared load/store conflicts соответствующего kernel, а не просто GPU utilization. Если padding не улучшил wall time (другой bottleneck) — не выбирайте его только по одному счётчику. Источник: [Best Practices Guide 12.8, Shared Memory](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-best-practices-guide/index.html#shared-memory), [CUDA Programming Guide 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html).

**Вопрос:** В простом `float[32][32]` каждая lane читает своё слово одного столбца. Почему добавление одного столбца меняет число банков с 1 до 32?
**Ответ:** Шаг меняется с 32 на 33 слова. `32*i mod 32=0`, тогда как `33*i mod 32=i`, поэтому distinct accesses распределяются по отдельным банкам.

## 04. Registers, spills и реальная граница occupancy

**Идея.** SM (Streaming Multiprocessor) имеет ограниченные регистры, shared memory, warps/threads и число одновременно резидентных блоков. Occupancy — доля активных warp от аппаратного максимума. Для нагрузки важнее полезная работа и время, но occupancy помогает понять возможность скрывать задержку. Компилятор может увеличить число регистров из-за unroll (разворачивания цикла), нескольких аккумуляторов или inlining. При недостатке регистров spill сохраняет значения в local memory. Название local означает локальный адрес конкретного потока, а не обязательно быстрый физический регистр: эта память находится в памяти устройства и кэшируется, может создать лишний трафик/leak latency.

На A40 SM8.6 номинальные ограничения (Ampere tuning 12.8): 65536 32-bit регистров на SM, до 48 resident warps =1536 threads, до 16 блоков; shared-memory capacity зависит от carveout и ограничений на блок. Учебная задача: block=256 потоков (8 warps), R=64 regs/thread, S=32 KiB/block при условно доступных 100 KiB shared на SM. Грубые верхние границы резидентных блоков:

```text
Breg   = floor(65536 / (256*64)) = 4
Bwarp  = floor(48 / 8) = 6
Bsmem  = floor(100 / 32) = 3
Bblock = 16
верхняя граница = min(4,6,3,16)=3 блока -> 24 warp, <=50% occupancy
```

Это верхняя граница: реальный register allocation имеет дискретность и дополнительные архитектурные ограничения. В частности для CC7.0 NVIDIA показывает пример округления по 256 регистров на warp; не переносите автоматически эту дискретность на все SM. Даже 100 KiB physical shared memory capacity не равняется при любом режиме пользовательской shared memory — запросите фактический лимит и атрибуты. Реальный расчёт через Runtime `cudaOccupancyMaxActiveBlocksPerMultiprocessor` и Nsight Compute Occupancy calculator. Если R уменьшить до 32, Breg=8, Bsmem остаётся 3: occupancy по этой оценке не растёт, а ограничение register count способно ухудшить latency spill. Если уменьшить S, может появиться другое ограничение. На A100 SM8.0 в отличие от A40 SM8.6 до 64 warps/SM и другие shared/blocks limits; не рассчитывайте «Ampere одинаково».

**Практика.** Для kernel посмотрите `cudaFuncGetAttributes` (`numRegs`, `sharedSizeBytes`, `localSizeBytes`) и `-Xptxas=-v`; Nsight Compute сравнивает theoretical vs achieved occupancy, eligible warps (готовые к исполнению), register/spill и память. Измените unroll или tile — одно изменение в отдельном бинарнике. `-maxrregcount=32` — эксперимент, а не обязательный параметр. При одинаковой correctness сравните release duration, spill loads/stores и общую активность eligible warps. В `hardware_depth_cuda.cu` есть вывод реальной occupancy API при запуске; CPU математика в `hardware_depth_lab.py` моделирует только верхнюю границу.

Источник: [Ampere Tuning 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/ampere-tuning-guide/index.html), [Best Practices Guide 12.8, Occupancy](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-best-practices-guide/index.html#occupancy).

**Вопрос:** Если occupancy ограничена 32 KiB shared на блок, поможет ли гарантированно `-maxrregcount=32`, когда регистров раньше было 64?
**Ответ:** Нет. В примере лимит остаётся три блока shared, уменьшение регистров не повышает верхнюю occupancy и может добавить spill.

## 05. Warp mask, shuffle, ballot и независимое планирование потоков

**Идея.** Warp — 32 lane. На CC≥7.0 независимое планирование потоков (independent thread scheduling) не позволяет рассчитывать, что соседние lane автоматически достигнут следующей операции одновременно. `__ballot_sync(mask,predicate)` возвращает биты участвующих lane с true. `__shfl_sync(mask,value,src_lane)` читает значение из другой участвующей lane без shared. `__syncwarp(mask)` синхронизирует указанные lane и упорядочивает память между ними, но vote/shuffle сами по себе не являются общими memory barriers. Каждый участник collective должен иметь свой бит в mask; все не завершившиеся lane, названные маской, должны выполнить соответствующую collective с той же маской. Читать результат shuffle из inactive lane нельзя.

На неполном warp не делайте `return` у части lane и затем бездумно вызывайте коллектив с полной маской. Для grid block=32*n и хвоста n_elements, удобно вычислить predicate у всех lane без out-of-bounds, затем сформировать маску раньше divergence. Например, `[true,false,true,false,false,true]` среди первых шести lane дают биты 0,2,5: `1+4+32=37=0x25`; `__popc(0x25)=3`. Если далее нужно получить rank lane5 среди selected, используем `popc(mask & ((1u<<5)-1))=2`. Это основа компактной записи. `__activemask()` внутри разошедшейся ветви может показать лишь моментальный набор активных lane, не гарантируя все логические участники; он полезен при строго определённой семантике, не как универсальное лекарство.

```python
mask = sum(1 << i for i in [0,2,5])
assert mask == 0x25 and mask.bit_count() == 3
assert (mask & ((1 << 5)-1)).bit_count() == 2
```

**Warp shuffle reduction.** Если warp полностью участвует, используйте `__shfl_down_sync(0xffffffff,v,offset)` для offsets 16,8,4,2,1. При хвосте проще задать недействительным lane нейтральное значение (для суммы 0), **но не завершать их до коллективов**. Для общего произвольного набора selected lane reduce по смещениям не всегда корректен: нельзя брать значения inactive lane. Используйте подходящую Cooperative Groups group или алгоритм, явно обходящий маску. `__reduce_add_sync` для 32-bit целочисленных значений требует SM80+, float по нему автоматически не редуцируется. Для float порядок суммирования влияет на округление.

**Практика.** Представьте вход n=0,1,31,32,33,65 и проверьте CPU reference. `hardware_depth_cuda.cu` содержит корректный full-warp reduction с нулевым padding и ballot compaction. Для после-Volta безопасности применяйте synccheck; не оптимизируйте убиранием синхронизации, если данные передаются через shared/global. Источник: [CUDA Programming Guide 12.8, Warp Vote Functions](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#warp-vote-functions), [Warp Shuffle Functions](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#warp-shuffle-functions).

**Вопрос:** Можно ли вызвать `__activemask()` после условного выхода из ветви и считать, что получена маска всех потоков, логически удовлетворяющих условию?
**Ответ:** Нет. Это моментальный набор active lane; при независимом планировании он может отличаться. Участников нужного collective определяют явно до divergence.

## 06. Warp-aggregated atomics: уменьшаем конкуренцию без изменения результата

**Идея.** Atomic operation (атомарная операция) обеспечивает неделимое чтение-изменение-запись по одному адресу. Если 20 lane хотят добавить свой результат в глобальный output, наивно каждый делает `atomicAdd(counter,1)` и получает индекс. Все обращаются к одному счётчику. Warp aggregation сначала формирует маску selected lane. Лидер (`__ffs(mask)-1`) один раз резервирует весь диапазон `atomicAdd(counter,popc(mask))`, читает старый base, передаёт его shuffle другим selected lane; каждая получает `base+rank(mask,lane)`. Это не изменяет количество успешных результатов, уменьшает число атомиков счётчика, но гарантирует порядок только внутри текущего выбранного warp, не глобальный порядок между блоками.

Например, маска lane `[1,4,5,31]`, popc=4, старый counter=100. Резервируется `[100,104)`; lane1 пишет output[100], lane4 → 101, lane5 → 102, lane31 → 103. Наивно было 4 атомика, теперь один. Для 128 warp, если в каждом 20 selected, 2560 инкрементов → 128 резервирований; теоретическое отношение количества атомиков 20:1, **не ускорение 20×**. Возможны аппаратные оптимизации, L2 contention, дополнительные ballot/shuffle и другие bottleneck. Компилятор некоторых конструкций умеет автоматически агрегировать атомики; сравнивайте SASS, а не просто исходный код.

```python
chosen = [1,4,5,31]
mask = sum(1 << i for i in chosen)
base = 100
out_indices = [base+(mask & ((1 << i)-1)).bit_count() for i in chosen]
assert out_indices == [100,101,102,103]
```

**Корректность.** Лидер обязан быть selected lane, размер маски ноль — не вызываем `__ffs` с неверным результатом; среди участвующих shuffle должен иметь единый mask. Счётчик индексирует резервированные места, а не обязательно уже записанные значения: внешний потребитель не должен читать output только по тому, что `counter` вырос. После завершения всего kernel в правильной очереди память готова; для внутри-kernel producer/consumer нужны отдельные публикация состояния/синхронизация. Предвыделяйте output с достаточной вместимостью или реализуйте проверяемый reservation contract (иначе переполнение). Если нужна стабильная compaction, где порядок равен входному индексу, используйте prefix scan (например CUB) или deterministic порядок, а не атомарный tail.

**Практика.** В учебном CUDA файле сравните selected output после сортировки с CPU reference, проверьте counter. Нельзя считать порядок warp между блоками определённым по одному успешному запуску. Отдельно сравните на небольшом n, пустой маске, 1%, 50%, 100% selected и различных block sizes. Профилируйте global atomics и kernel duration, в CI проверяйте capacity и корректность независимо от производительности. Источник: [NVIDIA CUDA Programming Guide 12.8, Atomic Functions](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#atomic-functions), [NVIDIA developer: Warp-Aggregated Atomics](https://developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/).

**Вопрос:** Можно ли считать global `counter` числом уже готовых выходных элементов во время выполняющегося kernel?
**Ответ:** Нет, атомик резервирует диапазон; данные могут ещё записываться. Нужна отдельная гарантия завершения/публикации перед чтением потребителем.

## 07. Persistent kernels и динамическая очередь работы

**Идея.** Persistent kernel держит ограниченное число CTA (thread blocks), которые повторно берут работу из очереди, вместо создания огромного числа коротких kernel или статических блоков для каждого фрагмента. Это может сбалансировать задачи разной сложности (вариативная длина последовательности, sparse tensor) и сократить количество launch. Но лишнее spinning (активное ожидание) занимает SM, длинный kernel мешает другим streams, а общая очередь требует атомиков и правильной публикации. Не создавайте бесконечный kernel на пользовательской RTX для экспериментов: длительные GPU задания, особенно под WDDM/WSL, могут упереться в watchdog и повлиять на графическую систему. Лаборатория — только конечная очередь фиксированного размера.

**На пальцах.** Два условных worker, задачи `[9,1,1,1,1,1]` единиц времени. Статическое равное разбиение `[9,1,1]` и `[1,1,1]` — max(11,3)=11. Динамический worker0 получает 9, worker1 подряд остальные единицы =5; makespan (время окончания последней задачи) 9, если queue overhead отсутствует. При большом числе маленьких задач атомарная очередь добавит стоимость, поэтому полезно выдавать каждый раз пачку задач K, а не один индекс. Но большой K снова ухудшает баланс при слишком неодинаковых задачах.

```python
import heapq
free = [0,0]
for cost in [9,1,1,1,1,1]:
    heapq.heappush(free, heapq.heappop(free)+cost)
assert max(free) == 9
```

Как построить простой конечный CUDA worker: leader блока берёт `idx=atomicAdd(next,1)`; кладёт индекс в shared; `__syncthreads()`, все lane **одинаково** выходят, если `idx>=N`; иначе выполняют задачу внутри блока; затем `__syncthreads()`, только после этого следующий индекс. Это защищает переиспользование общего shared, не оставляет некоторые lane внутри барьера после выхода других. В `hardware_depth_cuda.cu` применён упрощённый вариант per-thread work queue (без внутри-block общих данных), поэтому там нет необходимости в блоковом барьере. Более сложный dynamic producer-consumer внутри GPU требует acquire/release (семантики видимости) или подходящей scoped atomic, отдельного done-условия и тестов, а не просто бесконечного spin по переменной. `__threadfence` — порядок памяти вызывающего потока, а не глобальная синхронизация всех CTA. В обычном запуске не все blocks гарантированно резидентны одновременно; попытка собственного grid-wide barrier может deadlock. Если нужен синхронный весь grid, изучайте cooperative launch и его ограничение размера запуска.

**Практика.** Сравните конечную очередь и статическое разбиение для задач с одинаковым и неоднородным количеством итераций, проверяя каждую позицию output. Смотрите очередь atomics, длительность tail blocks, occupancy, CPU wall time, kernel duration. Если работа однородна, grid-stride loop может быть дешевле. Источник: [CUDA Programming Guide 12.8, Cooperative Groups и Memory Fence Functions](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html), [Best Practices 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-best-practices-guide/index.html).

**Вопрос:** Почему общий глобальный барьер, ожидающий завершения всех CTA обычного kernel, может зависнуть?
**Ответ:** Часть CTA может ещё не быть запущена из-за ресурсов занятой GPU; уже резидентные blocks ждут тех, кому не освобождают место. Нужен поддерживаемый cooperative launch или другой алгоритм.

## 08. cp.async: конвейер global-to-shared без промежуточного регистра

**Идея.** На SM80+ (Ampere, Ada и более новых совместимых устройствах) CUDA может аппаратно асинхронно копировать данные из global memory в shared memory, например через `cp.async` PTX и поддерживаемые варианты `cuda::memcpy_async`. Вместо обычной пары load register / store shared потоки выдают копирование и продолжают работу, пока данные перемещаются. Это помогает перекрывать задержку памяти и избежать промежуточного использования регистров. Подъёмная асинхронность зависит от выравнивания, размера и формы доступа: не любой вызов библиотеки превращается в cp.async. В PTX 8.7 `cp.async` поддерживает copy-size 4/8/16 B и требования конкретного варианта инструкции; `cuda::aligned_size_t<Align>` — обещание компилятору, неверное выравнивание даёт undefined behavior. У предыдущих архитектур нужен корректный fallback.

**Два буфера.** Буфер A хранит текущий tile, B — следующий tile. `prefetch B` может идти одновременно с обработкой A. После окончания A и подтверждения готовности B меняем роли, но не перезаписываем прежний A, пока его потребители не закончили. В учебной модели N=10 плиток, copy=4 условных мкс, compute=6 мкс. Последовательно N*(4+6)=100; идеальный конвейер `4+(N−1)*max(4,6)+6=64 мкс`. Это верхняя оценка выгоды при полном перекрытии. На реальном SM одновременная работа потребляет ресурсы, а два shared буфера могут снизить occupancy; возможен проигрыш. Тройное buffering увеличивает workspace, поэтому измеряем варианты 1/2/3 ступени, а не угадываем оптимальный.

```text
время --->
copy:    A -> B -> C -> ...
compute:     A ----> B ----> C ...
слоты:   A[0], B[1], C[0] только после завершения чтения A
```

**Протокол PTX.** `cp.async.commit_group` завершает группу копирований текущего потока. `cp.async.wait_group N` ожидает окончания всех, кроме максимум N последних ещё ожидающих групп; `wait_group 0` дожидается ранее закоммиченных для данного потока. Он не является общим барьером всего блока и не гарантирует порядок любых других операций памяти. Когда shared tile читается потоками, отличными от тех, что выдавали копии, организуйте соответствующую синхронизацию группы/блока и освобождение слота. Высокоуровневый `cuda::pipeline` управляет producer/consumer стадиями. На Ampere shared pipeline может иметь warp entanglement: выдача commit из расходящихся путей может создать неожиданные последовательности stage, поэтому документация рекомендует согласованное исполнение warp вокруг commit/arrive. Для хвостов используйте законный guarded/padded copy; PTX предоставляет варианты частичного source size с zero-fill, но не делает произвольный выход за границу разрешённым.

**Практика.** В официальном [CUDA Programming Guide 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#asynchronous-data-copies) выполните пример `cuda::memcpy_async` + `cuda::pipeline` в отдельном коротком тесте и сравните с обычным copy. Compile `-arch=sm_86 -lineinfo`; убедитесь в `cuobjdump --dump-sass`, что действительно появился соответствующий асинхронный путь, а не fallback. Для ncu смотрите shared throughput/workspace и duration; в CPU lab проверьте арифметику pipeline. Не измеряйте kernel GPU с incomplete wait, такой кандидат неисправен. [PTX ISA 8.7, cp.async](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async), [Ampere tuning 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/ampere-tuning-guide/index.html).

**Вопрос:** Почему `cp.async.wait_group 0` в одной lane не доказывает, что другой поток может безопасно читать весь shared tile?
**Ответ:** Он ждёт копии соответствующего выдающего потока и не заменяет синхронизацию потребителей других lane/CTA. Нужен согласованный producer-consumer протокол.

## 09. Tensor Memory Accelerator, mbarrier и передача плиток Hopper

**Идея.** Hopper SM90 вводит TMA (Tensor Memory Accelerator) для крупной асинхронной передачи тензоров между global и shared, а некоторые режимы поддерживают обмен внутри cluster (группы blocks). В отличие от per-thread `cp.async`, маленькая группа или один агент выдаёт операции передачи целой плитки через tensor map descriptor (описатель формы, strides, layout, выравнивания). Освобождаются ресурсы issuing threads, но правильность зависит от корректного descriptor и асинхронной синхронизации. CUDA 12.8 PTX 8.7 описывает bulk operations (`cp.async.bulk` и `.tensor`) для SM90+; отдельные режимы имеют более строгие требования к архитектуре, например SM90a для специализированных matrix операций, а новые SM10.x режимы не становятся доступны на A40/RTX4060. Для Ampere/Ada используем cp.async/обычные копии, никогда не пытаемся исполнять TMA инструкцию без поддержки.

**Что ждёт mbarrier?** mbarrier — аппаратный объект синхронизации со стадиями (phase) и состоянием ожидаемых arrival/transaction count. Для TMA global→shared барьер должен знать, какую операцию ждём; соответствующий complete-tx уменьшает ожидание после завершения передачи, а потребитель проверяет соответствующую стадию. Например при условной плитке FP16 64×64 объём `64²*2=8192 B`; две таких плитки в одной фазе требуют ожидаемые 16384 байта в соответствующем протоколе. Ошибка ожидания 8192 вместо 16384 может закончиться некорректной синхронизацией, а завышение — ожиданием незавершившегося счётчика; точный API различается по выбранному виду барьера. Не программируйте mbarrier как обычный счётчик без документации.

**Proxy memory model (прокси памяти).** Обычный код пишет shared по generic пути, асинхронный движок TMA использует async proxy. Для некоторых направлений передачи требуется proxy fence, например `fence.proxy.async.shared::cta` в документированном протоколе shared→global, и барьеры между потоком-писателем и инициатором. Нельзя считать, что просто `__syncthreads()` всегда обеспечивает visibility асинхронного proxy или что завершённый transfer автоматически освобождает слот для следующей плитки. В PTX bulk async-groups отличаются от обычных cp.async-groups; при shared→global отделяйте окончание чтения shared от окончания записи global, как требует выбранный wait. Tensor map может иметь swizzle и alignment требования, отдельные границы тайлов, правила для out-of-bounds. Для ложного descriptor последствия не ограничиваются замедлением.

**Практика.** Не начинайте с ручной невнятной inline PTX. Возьмите официальный пример tensor bulk copy / barrier из [CUDA Programming Guide 12.8, Asynchronous Data Copies](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#asynchronous-data-copies), соберите отдельно под `sm_90` или явно требуемую автором цель на физической H100. Сравните с scalar copy и CPU reference на прямоугольных плитках, включая края. Проверяйте output, синхронизации, resource usage, Nsight duration. В противном случае реализуйте fallback на cp.async или традиционный load/store и подтвердите его результат. Отдельно изучите [Hopper Tuning Guide 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/hopper-tuning-guide/index.html) и [PTX ISA 8.7](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier). Не пытайтесь применять Hopper-specific аппаратную копию как «новую версию TMA» на A40 SM8.6.

**Вопрос:** Две FP16 плитки 64×64 в одной фазе transfer: какой суммарный полезный объём и почему нельзя просто ждать завершения первой?
**Ответ:** 16 384 байта. Потребитель должен дождаться корректно объявленной полной фазы и требуемой memory visibility, иначе он может читать ещё не готовую вторую плитку.

## 10. Matmul autotune: формы матриц, tile и выбор cuBLASLt алгоритма

**Идея.** GEMM (матричное умножение) на GPU требует согласования tile M,N,K (размеров плитки), форм warp/CTA, числа pipeline stages, dtype, выравнивания и стоимости редукции. Один размер плитки не оптимален для любого железа: decode GEMV (один/немного токенов) и prefill GEMM (много токенов) имеют разные формы и возможности переиспользования весов. В `C[M,N]=A[M,K]*B[K,N]` блок может считать BM×BN выхода, загружая A[BM,BK] и B[BK,BN].

Учебный расчёт: FP16, BM=64, BN=64, BK=32. На одну ступень shared нужен `(64*32+32*64)*2=8192 B` без padding, scale и metadata. Два stage →16 KiB, три →24 KiB. FLOP на одну плитку при этом BK `2*64*64*32=262144`; отношение к однократной загрузке A/B — 32 FLOP/B, без учёта записи C и повторного чтения соседними CTA. Если BM/BN увеличить, переиспользование растёт, но нужно больше аккумуляторов, регистров и workspace. При M=1 и BM=64 простое плиточное исполнение потенциально выполняет работу на 63 пустых строках (реализация может маскировать/не выполнять их иначе). А split-K (разделение K между несколькими CTA) помогает при малом M,N и большом K, но требует объединить частичные суммы, дополнительный workspace/atomic/reduction и может менять порядок суммирования.

**Heuristics vs autotune.** `cublasLtMatmulAlgoGetHeuristic()` возвращает варианты алгоритма для заданных descriptors, preference workspace и параметров. Это не результат проверки каждого варианта на ваших данных и текущей нагрузке. Выбираем несколько допустимых вариантов, проверяем статус, память, корректность, затем прогрев и тайминг каждого с CUDA events в нужном stream. `cublasLtMatmulAlgoCheck()` проверяет возможность алгоритма при заданной конфигурации, но фактическое выполнение тоже требует подходящих alignment/strides одного и того же окружения. Сохраняем tuning result по ключу `(GPU/архитектура, CUDA/cuBLAS version, dtype, M,N,K, leading dimensions, transposition, epilogue, alignment, workspace limit)`; не используем найденный opaque algorithm без проверки в другой CUDA версии или GPU. Epilogue (заключительная часть) может объединить bias/activation с записью результата и уменьшить память, но поддерживаемые варианты backend различаются.

```python
bm,bn,bk = 64,64,32
per_stage = 2*(bm*bk+bk*bn)
assert per_stage == 8192 and 3*per_stage == 24576
assert 2*bm*bn*bk/per_stage == 32
```

**Практика.** Возьмите имеющуюся `10_gemm.cu` из урока linear algebra, сравните корректность с CPU reference и cuBLAS. Для поддерживающей cuBLASLt среды найдите примеры в официальной [документации cuBLAS 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html). Исследуйте M=1/16/128 при фиксированных N/K, odd tail shapes (M=31,N=257,K=129), dtype и размер workspace. Выводите память, kernel name и med/p95 времени независимо по форме. Не используйте синхронизацию всего устройства между каждым вызовом в steady-state benchmark — измеряйте нужную работу stream с явными dependencies. А если ваша N/K не подходят Tensor Cores fast path, корректное обычное ядро лучше ошибочной padding обработке.

Источник: [cuBLAS 12.8 API и heuristics cache](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html), [NVIDIA CUTLASS official](https://github.com/NVIDIA/cutlass) (версию фиксировать отдельно под Toolkit и цель SM).

**Вопрос:** Почему нельзя кэшировать лучший cuBLASLt algorithm только по M,N,K?
**Ответ:** Выбор зависит от архитектуры, версии, dtype, layout/stride/alignment, epilogue и workspace. При несовпадении контракта ускорение и даже корректная работа не гарантируются.

## 11. CUDA Graphs и stream-ordered allocator: lifetime — часть корректности

**Идея.** Graph capture превращает операции (kernels, поддерживаемые memcpy и зависимости) в граф, который можно replay. CUDA graph может хранить аргументы kernel, включая адреса выделенной памяти; новый объект на CPU с тем же shape не обязательно имеет тот же device pointer. Graph replay не делает автоматически новый pointer valid. `cudaMallocAsync` / `cudaFreeAsync` (CUDA 11.2+) вводят lifetime, упорядоченный stream: указатель возвращается хосту сразу, но GPU-доступ должен быть после allocation в графе зависимостей; free начинает освобождение только после предусмотренных операций в этом порядке. Наличие pointer на хосте не говорит, что все операции с ним завершены. `cudaDevAttrMemoryPoolsSupported` проверяет поддержку pool.

```text
s0: mallocAsync(P) -> produce(P) -> record ready
                                    |
s1:                       wait ready -> consume(P) -> record consumed
                                                            |
s0:                                        wait consumed -> freeAsync(P)
```

Если free в s0 выполнить без dependency от `consumed`, другой stream может ещё читать P, а allocator уже отдать ту же память следующему запросу. Можно получить редкую ошибку данных вместо немедленного crash. Корректность обеспечивается `cudaEventRecord`, `cudaStreamWaitEvent` и порядке release. Схема применима и к не captured потокам. Память, выделенная вне графа обычным cudaMalloc, должна оставаться валидной для graph launches; для graph memory nodes (память выделена внутри capture через cudaMallocAsync) действует специальная модель связей/времени жизни — освобождение без правильных зависимостей также ошибочно. Не стройте graph вокруг динамического allocator или стороннего вызова, если он не поддерживает capture.

**Exercise.** Учебный граф захватывает 32-элементный вход размером128 B по адресу X. При replay мы копируем следующий запрос длиной 24 в X с безопасным padding, используем корректный n/mask или совместимый graph. Если вход длиной 64, размер X недостаточен, нельзя только изменить n на 64. Нужен больший валидный storage и совместимое обновление graph kernel node data/shape или новый capture. Для нескольких запросов одновременно нужны отдельные buffers или строгое расписание. Две graph-копии, использующие одинаковый mutable X в параллельных streams без зависимости, порождают data race; reuse одного graph object не решает пересечения данных.

**Диагностика.** Capture запрещает некоторые синхронные операции и API, включая ожидание active captured stream; не пытайтесь скрыть `cudaErrorStreamCapture...`. При invalidated capture завершите его корректно, проверьте ошибки API, уничтожьте недействительный граф, используйте обычный stream путь при поддерживаемом fallback. В CUDA runtime `cudaStreamBeginCapture` должен применяться к поддерживаемому stream, завершаться согласованно, cross-stream fork должен быть вновь соединён в capture stream. `cudaGraphExecUpdate`/node parameter updates имеют контракт совместимости; не все произвольные изменения topology допускаются. Если update неподдержан, пересоздаём граф и отражаем overhead в метриках.

**Практика.** Начните с простого kernel на фиксированном размерe и static buffers, затем переключайте допустимые shape/inputs. Добавьте тест освобождения/переиспользования при отмене запроса. Для 10000 replay сравните warm ROI, startup/capture time и peak VRAM с обычными stream launches. Используйте [CUDA 12.8 graph capture](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#cuda-graphs), [CUDA Runtime 12.8 Memory Pools](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html), [Stream API](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-runtime-api/group__CUDART__STREAM.html).

**Вопрос:** Если `cudaMallocAsync` сразу вернул pointer, можно ли использовать его в другом stream без зависимости от allocating stream?
**Ответ:** Нет. Нужна гарантия выполнения allocation до доступа (согласованный stream порядок или event dependencies); иначе use before allocation.

## 12. NCCL, P2P и топология: измеряем транспорт, а не только число карт

**Идея.** NCCL (NVIDIA Collective Communications Library) строит коллективные операции между ranks (участниками, обычно процессом/GPU): all-reduce, all-gather, reduce-scatter и другие. Peer-to-peer CUDA — возможность одной GPU обращаться к памяти другой напрямую при разрешённой топологии и драйвере. `cudaDeviceCanAccessPeer(a,b)` проверяет направленную возможность; она может отличаться для a→b и b→a. `cudaDeviceEnablePeerAccess(b,0)` включает доступ текущего device к peer b согласно API; операция copy может иметь отдельные требования и fallback. Наличие P2P не означает NVLink, а отсутствие P2P не обязательно означает отсутствие NCCL: библиотека может использовать SHM/host memory или другой поддерживаемый transport. Настройки драйвера, PCIe topology, ОС и виртуализация влияют на результат. Не отключайте IOMMU/ACS или другие защитные механизмы без разрешения администратора, и не подменяйте результат проверки P2P.

**Топология.** `nvidia-smi topo -m` показывает NV# (NVLink), PIX/PXB (PCIe switches), PHB (host bridge), SYS (межсокетный путь). `nvidia-smi nvlink -s` проверяет состояние линков там, где команда поддерживается. Но даже два устройства с PIX могут иметь конкурирующий NIC/storage и ограниченную пропускную способность. Используйте verified [CUDA samples v12.8 p2pBandwidthLatencyTest](https://github.com/NVIDIA/cuda-samples/tree/v12.8/Samples/5_Domain_Specific/p2pBandwidthLatencyTest), зафиксируйте матрицу обоих направлений enabled/disabled. Результат с одного направления не описывает топологию всего кластера. В NCCL 2.27.5, установленной через PyTorch-среду курса, `NCCL_DEBUG=INFO` и `NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET` помогают увидеть выбор пути. `NCCL_P2P_DISABLE=1` — изолированный A/B тест fallback, не default ускорение. `NCCL_P2P_LEVEL=NVL` ограничивает указанный путь NVLink, а `PIX/PHB/SYS` имеют конкретный топологический смысл: библиотека не приобретает новую физическую возможность при изменении переменной.

**Числовая модель.** Для ring all-reduce N ranks, payload S, один rank передаёт примерно `2*(N−1)/N*S` байт (reduce-scatter + all-gather, без протокольной надбавки). На N=4, S=256 MiB →384 MiB на rank. Для условного линка effective 20 GB/s это `384*2^20/20e9=20.13 ms` только объём/скорость; latency каждого шага и contended links могут увеличить время. Если ranks используют другой алгоритм (tree/NVLS и т. п.), эта формула не описывает его. У NCCL-Tests `algbw` относится к payload/time, `busbw` для коллективов нормирует алгоритмный объём; это разные величины, не суммируйте их как физические GB/s всех карт.

**Практика.** В отдельном тестовом окружении при наличии двух видимых GPU и правильно собранной официальной [NCCL tests](https://github.com/NVIDIA/nccl-tests) зафиксируйте версию/commit (не скачивайте бесконтрольно master на production). Пример одного процесса с двумя GPU: `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET ./build/all_reduce_perf -b 8 -e 128M -f 2 -g 2`, затем повтор с `NCCL_P2P_DISABLE=1`. Выбирайте размер с учётом свободной VRAM. Убедитесь в нулевом числе ошибок проверки и фактическом transport; сохраняйте latencies по размерам, p50/p95. Для процесса на одну GPU на нескольких узлах нужен согласованный MPI launcher/rank mapping и разрешённая тестовая сеть. Не объявляйте двухкарточный benchmark успешным, если использовалась одна карта или NCCL fallback на другой transport без отражения в отчёте. [NCCL 2.27.5 env docs](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2275/user-guide/docs/env.html).

**Вопрос:** Почему `NCCL_P2P_DISABLE=1` полезна при диагностике, но не должна оставаться включённой автоматически?
**Ответ:** Она принудительно исключает прямой transport, позволяет сравнить fallback и локализовать дефект. Реальный эффект зависит от topology; исправный прямой путь может быть значительно быстрее.

## 13. CUDA ошибки: различаем ошибки запуска, асинхронное выполнение и отравленный контекст

**Идея.** GPU операция обычно enqueued асинхронно: CPU может продолжить работу, пока kernel ещё исполняется. `cudaPeekAtLastError()` / `cudaGetLastError()` после запуска помогают увидеть ошибки конфигурации/runtime, например неподдерживаемый launch, но не доказывают отсутствие ошибки памяти внутри отложенного kernel. Последующий `cudaStreamSynchronize`, `cudaEventSynchronize` или другое согласованное ожидание может вернуть отложенную ошибку. `cudaGetLastError()` очищает thread-local last-error status, не чинит ошибочный kernel и не восстанавливает отравленный контекст. Внимательно проверяйте возвраты всех CUDA API и логируйте место операции, device id, stream, входные размеры и commit; не пишите в лог секретные или приватные данные.

Error categories:

| Пример | Что делать |
|---|---|
| `cudaErrorMemoryAllocation` | Отказ allocation при нехватке ресурса; корректно освободить разрешённые невостребованные буферы, уменьшить batch, вернуть контролируемый отказ. Не считать, что любой OOM можно бесконечно повторять. |
| `cudaErrorInvalidConfiguration` / `cudaErrorLaunchOutOfResources` | Проверить block/grid, registers/shared, kernel аргументы; не игнорировать. |
| `cudaErrorIllegalAddress`, `cudaErrorIllegalInstruction`, device assert | Фатальный или требующий перезапуска процесс согласно типу ошибки; память и результат считать недостоверными, остановить worker и восстановиться в новом процессе, не возвращать успешный ответ. |

**Мини пример:** хост записал launch success, затем `cudaStreamSynchronize(s)` вернул illegal address. Нельзя сообщить «рендер готов» только по первому статусу. Последующая попытка `cudaFree`, launch или memcpy также может сообщить старую ошибку; это не доказывает дефект конкретно новой операции. Если ошибка произошла в потоке, локализуйте участок через проверенные sync границы или `CUDA_LAUNCH_BLOCKING=1` во время отладки (не для benchmark). Отдельно обычный code path без принудительных sync нужен для оценки скорости.

**Отладка по инструментам CUDA12.8**: `memcheck` (недопустимые или misaligned accesses), `initcheck` (неинициализированные обращения к global memory в доступном режиме), `racecheck` (прежде всего shared-memory hazards, поддержка дополнительных async features зависит от версии), `synccheck` (неправильное использование синхронизаций). Эти инструменты применяют к маленькому локальному тесту, а не долгой production задаче.

```bash
nvcc -O2 -lineinfo -std=c++17 -arch=sm_86 hardware_depth_cuda.cu -o depth
compute-sanitizer --tool memcheck --error-exitcode 2 ./depth
compute-sanitizer --tool initcheck --error-exitcode 2 ./depth
compute-sanitizer --tool racecheck --error-exitcode 2 ./depth
compute-sanitizer --tool synccheck --error-exitcode 2 ./depth
```

Сначала memcheck; racecheck/initcheck сами не заменяют его. `-G` иногда полезен для глубокого debugger анализа, но меняет codegen, а профилируемые release результаты с ним не сравниваются. При воспроизводимом defection проверяем размер 0 (не запускать zero grid), n=1, n=31/32/33, большие размеры, odd strides, overflow индексов, dtype и потоки; host reference должна сравнивать каждый элемент, а не только checksum, иногда случайно совпадающий при перестановке. Отладки не должны добавлять передачу постороннего secret, отключать изоляцию или выполнять неисправный код на рабочем production GPU.

Источники: [CUDA Runtime Error Types 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-runtime-api/group__CUDART__TYPES.html), [Compute Sanitizer docs](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) (опции зависят от установленной версии, `compute-sanitizer --version`/`--help`).

**Вопрос:** Почему после `cudaGetLastError()==cudaSuccess` всё равно может понадобиться проверка `cudaStreamSynchronize` для отладки?
**Ответ:** Launch может быть только поставлен в очередь; ошибки фактического асинхронного исполнения становятся видны при соответствующем ожидании/проверке. Очистка last-error не восстанавливает фатальный контекст.

## 14. Nsight counters и regression gate разных устройств: проверяем причину и результат

**Идея.** Профиль — инструмент выяснения bottleneck, а не сам критерий выигрыша. Nsight Systems показывает timeline launch/copy/wait CPU/GPU; Nsight Compute показывает измерения kernel SM/memory/cache/scheduler. `sm busy` или высокий utilization не объясняет, какое звено ограничивает скорость. NCU метрики зависят от GPU и версии профайлера (`ncu --query-metrics` и `--list-sections` — проверяем на конкретном окружении); не копируйте неподдержанные имена. Современный NCU Profiling Guide объясняет SOL (Speed Of Light, близость к потолку), memory workload, occupancy и stalls. Если доступ к performance counters запрещён, не обходите механизм безопасности: используйте доступные timeline, CUDA events и отчёт об ограничении.

**Как читать:**

| Наблюдение | Следующий вопрос |
|---|---|
| L1 sectors/request высоко относительно access shape | Stride/permutation, alignment или плохая полезность — сравнить с CPU sector model |
| L2 hit высокий, DRAM bytes низки | Повторная выборка могла кэшироваться; отдельно test cold/warm, не считать `requested bytes` = DRAM bytes |
| Long scoreboard stalls высоки | Warp ждёт зависимость памяти (нужно подтвердить контекст счётчика), исследуем доступы/latency/ILP |
| Theoretical occupancy высока, achieved низкая | Дисбаланс работы CTA/wave, хвосты, divergence; профиль eligible warps и duration |
| DRAM throughput низкий, SM throughput низкий | Это может быть latency/host overhead или зависимость; nsys timeline помогает выяснить причину |

Счётчики нельзя арифметически сравнивать между SM86 и SM90 только по названию метрики, не проверив её semantics/per-unit normalization. Если длительность kernel уменьшилась с 20 до 15 мкс и SOL% снизился с 70 до 60, кандидат может быть лучше, потому что выполняется меньше работы; снижение SOL% не является автоматически regression. Фактическое ускорение `20/15=1.333×`; уменьшение latency 25%. Не смешивайте GPU utilization (доля времени занятости), occupancy (активные warp) и SM throughput (выполнение относительно потолка выбранной операции).

**Процедура**: соберите release бинарники с явной целевой архитектурой и `-lineinfo`, `./depth` проверяет correctness. На машине с разрешённым GPU профилируем:

```bash
nsys profile --sample=none --trace=cuda,nvtx -o depth-timeline ./depth
nsys stats depth-timeline.nsys-rep
ncu --list-sections
ncu --query-metrics
ncu --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \
    --kernel-name regex:copy_stride --launch-count 3 -o depth-counters ./depth
```

В зависимости от версии `ncu --kernel-name` фильтр может требовать demangled/base name; сначала подтвердите имя в `nsys` и `ncu --help`. Replay инструмента может изменять кэш и время; profiling run не используется как итоговая latency. Для final benchmark — одинаковый input/output, warm-ups, CUDA events на той же очереди, минимум несколько повторов в чередующемся порядке A/B, без профайлера. Измеряйте отдельно kernel, copies, end-to-end. Сохраняйте median + dispersion, не только «быстрейший из 100». p95 требует достаточного количества повторов. CI CPU compile/reference и GPU test образуют разные статусы; отсутствие physical GPU — SKIP с объяснением.

**Regression gate** (критерий принятия изменений): на контролируемых SM86 и SM89 (если физически доступны) с одинаковой версией Toolkit, shape coverage и эталонной точностью. Допустим учебный порог «не медленнее baseline более 5% по median kernel duration при каждой существенной форме», plus correctness and memory constraints. Условные baseline median 20 мкс, candidate 22 мкс →+10% regression, даже если на другой карте 15 мкс. Если SM86 отсутствует, не объявляем оба PASS; устанавливаем результат SM86 unsupported/unverified, оставляем безопасный default либо feature под явно проверенной capability. Фиксируем GPU UUID/CC, driver, native kernel image, режим clocks/thermal, versions, CUDA flags, tile, layout и raw JSON. Не профилируйте чужой рабочий процесс без согласия. Источники: [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html), [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html), [CUDA Best Practices 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-best-practices-guide/index.html).

**Вопрос:** Кандидат быстрее на RTX4060, но медленнее на A40 на 10% при допустимой регрессии 5%. Можно ли включить его одинаковым default сразу на обеих GPU?
**Ответ:** Нет. Нужно понять и исправить регрессию либо применять проверенный device-specific путь с безопасным fallback, сохраняя честный статус тестов каждой GPU.
