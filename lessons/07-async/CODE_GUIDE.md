# Разбор кода — streams, перенос данных, CUDA Graph

Сначала [справочник C++/CUDA](../../CPP_SYNTAX.md), особенно API stream/event, указатели и время жизни буферов.

## [08_streams.cu](08_streams.cu)

CUDA stream («поток», очередь команд GPU) позволяет задавать порядок зависимых операций. Здесь две независимые цепочки: Host → Device → twice → Device → Host.

| Имя / функция | Где | Роль |
|---|---|---|
| `twice(float*x,int n)` | GPU-ядро | x — device-массив, n — число элементов, `i` — глобальный индекс. При i<n, x[i]*=2 — изменение буфера на месте. |
| `N=100003`, `S=2` | CPU constexpr | Длина каждого буфера и число независимых очередей. |
| `float* h[S]` | CPU | Массив из двух адресов host pinned memory. h[s][i] — CPU-элемент. |
| `float* d[S]` | CPU | Массив из двух device-указателей, передаются в ядро. CPU их не разыменовывает напрямую. |
| `cudaStream_t streams[S]` | CPU | Два handle CUDA streams. |
| `s` | CPU | Индекс очереди 0,1. Не один GPU-thread. |
| `cudaMallocHost(reinterpret_cast<void**>(&h[s]),N*sizeof(float))` | CPU | Выделить закреплённый host-буфер и записать его адрес в h[s]. |
| `cudaMalloc(...&d[s]...)` | CPU | Выделить device-буфер такого же размера. |
| `cudaStreamCreateWithFlags(&streams[s],cudaStreamNonBlocking)` | CPU | Создать очередь, которая не использует часть неявных зависимостей legacy default stream. |
| `i` (заполнение) | CPU | h[s][i]=i%13, исходные данные для обеих очередей. |
| `start` | CPU | Монотонная метка до постановки копий и ядер. Не включает allocation/инициализацию. |
| `cudaMemcpyAsync(d[s],h[s],...,cudaMemcpyHostToDevice,streams[s])` | CPU/API | Поставить H2D копирование. d[s] — назначение, h[s] — источник. |
| `twice<<<divup(N,256),256,0,streams[s]>>>(d[s],N)` | CPU launch/GPU execution | После предыдущей копии в той же очереди удваивает элементы. 0 — динамическая shared memory не нужна. |
| `cudaGetLastError()` | CPU | Проверить launch. |
| `cudaMemcpyAsync(h[s],d[s],...,cudaMemcpyDeviceToHost,streams[s])` | CPU/API | Скопировать обратно результат после ядра той же очереди. |
| `cudaStreamSynchronize(streams[s])` | CPU | Дождаться окончания каждой очереди. Только затем CPU получает право читать h[s]. |
| `elapsed` | CPU | `steady_clock` после всех sync минус start → миллисекунды end-to-end указанного интервала, включая переносы и ожидание. |
| `i` (проверка) | CPU | Сравнение h[s][i] == 2*(i%13). |
| `cudaStreamDestroy/cudaFree/cudaFreeHost` | CPU | Освободить queue handle, device-память и pinned host-память соответствующими API после завершения. |

Копирование и вычисления разных очередей могут перекрываться, если оборудование и все зависимости это позволяют. По одному elapsed наличие overlap не доказывается: нужна timeline Nsight Systems. Память h[0] и h[1] отдельная, поэтому CPU-буферы очередей не конфликтуют.

## [09_graph.cu](09_graph.cu)

Граф CUDA — описание зависимых операций, которое можно инстанцировать и повторно запускать с меньшими накладными расходами постановки. Здесь простой граф из одного ядра, а не целая нейросеть.

| Имя / функция | Где | Роль |
|---|---|---|
| `scale(const float*x,float*y,int n)` | GPU | x — вход, y — выход, n — длина; i — глобальный индекс. Вычисляет y[i]=2*x[i]. |
| `n=1027` | CPU | Размер с хвостом. |
| `a(n,3),ref(n,6)` | CPU | Вход из троек и эталон из шестёрок. Конструктор vector(size,value) заполняет все элементы. |
| `x,y` | CPU-владельцы GPU-буферов | Вход/выход; `x.from(a)` готовит вход один раз. |
| `s` | CPU | cudaStream_t, очередь захвата и исполнения. |
| `graph` | CPU | cudaGraph_t, handle описания графа. |
| `exec` | CPU | cudaGraphExec_t, исполняемый экземпляр подготовленного графа. |
| `cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal)` | CPU/API | Начинает захват операций очереди. Следующий launch записывается в граф. |
| `cudaStreamEndCapture(s,&graph)` | CPU/API | Заканчивает запись, создаёт описание в graph. |
| `cudaGraphInstantiate(&exec,graph,0)` | CPU/API | Подготовка исполняемого экземпляра. 0 — флаги, в примере нет специальных. |
| `plain` | CPU-лямбда | Запускает обычное scale-ядро в s с теми же указателями. |
| `g` | CPU-лямбда | `cudaGraphLaunch(exec,s)`, запускает подготовленный граф. |
| `g();cudaStreamSynchronize(s);check_close(y.to(),ref)` | CPU | Сначала убедиться, что граф вычисляет правильный результат. Контрольный эталон тоже подходит для plain. |
| `time_ms(plain,100,s),time_ms(g,100,s)` | CPU | GPU-events поставлены именно в s, 100 повторов; захват/инстанциация исключены, потому что перед измерениями уже закончены. |
| `cudaGraphExecDestroy, cudaGraphDestroy, cudaStreamDestroy` | CPU | Освободить исполнение, описание, затем очередь после завершения измерений. |

Указатели x.p и y.p должны оставаться валидными в течение capture/instantiate/replay. Если освободить или изменить параметры, сохранённый graph не понимает произвольно новую память; нужен корректный update или новый capture. Сопоставляй GPU-event latency и CPU submission, не обещай ускорение любой цепочки.

## [math_lab.py](math_lab.py)

`pipeline(stages,batches)`: stages — времена стадий, batches — число рабочих порций. `sum(stages)` — заполнение первого конвейера, `(batches-1)*max(stages)` — выпуск остальных с темпом самой медленной стадии. Для [3,5,2] и четырёх порций формула 10+3×5=25 условных ms, последовательный вариант 40. Модель assumes идеальные независимые ресурсы, без launch overhead и конкуренции за память. Реальная timeline может отличаться.

**Ловушка:** асинхронный API быстро возвращает управление CPU, но это не значит, что результат уже готов. Не освобождай pinned/device buffer до окончания операций, использующих его.
