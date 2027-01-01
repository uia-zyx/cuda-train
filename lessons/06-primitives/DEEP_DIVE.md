# Урок 06. Подробный учебник

[Краткое содержание](README.md) · [Практикум](PRACTICE.md) · [Вопросы](QUESTIONS.md)

## 1. Примитивы: почему это фундамент
Reduction объединяет N значений в одно (sum, max, min); scan даёт все prefix sums; histogram распределяет по bins. Эти операции встречаются в softmax, normalization, сортировке, compaction, sparse tensors. Последовательное CPU суммирование N−1 additions. Tree reduction пары на первом шаге, затем пары сумм. Для N=8 stages: 4,2,1 additions (всего7), depth log₂8=3. При N=5 дополни нулями до степени двух или обработай маской, не выходи за границы. Для max нейтральное −∞, для min +∞, для sum0.

## 2. Конкуренция и атомики
Если каждый thread пишет sum+=x одновременно, обычный read-modify-write теряет обновления. atomicAdd сериализует изменение конкретного адреса с определённым scope; не превращает весь алгоритм в транзакцию. Один bin с 1000 events — много contention; per-block histograms распределяют нагрузку и merge. При равномерном распределении B bins примерно N/B на bin; skew может почти всё направить в один. FP atomicAdd порядок недетерминирован, округления меняют последний бит. Для deterministic результата фиксируй порядок reduction и контракт точности.

## 3. Scan и compaction вручную
Inclusive scan [2,3,1,4]→[2,5,6,10]; exclusive→[0,2,5,6]. Маска valid=[1,0,1,1], exclusive=[0,1,1,2]. Для каждого valid=1 записать output[prefix[i]]=input[i]. Так [a,b,c,d]→[a,c,d], объём 3. Blelloch scan: upsweep суммирует дерево, downsweep распределяет prefix, work O(N), depth O(log N); Hillis-Steele work O(Nlog N), depth O(log N). Для нескольких blocks: local scan, scan сумм блоков, add block offsets. Не считать одного block достаточным для всего N.

## 4. Код из папки
05_reduce.cu: partial sums в блоках, второй launch сворачивает partials. Между kernels в одном stream есть ordering, а не глобальный barrier внутри блока. 06_histogram.cu: сравни глобальную atomic и shared bins, обязательно обнуляй bins до update; тест uniform и skew. 07_scan.cu: учебный single-block inclusive scan, ограничен <=256, проверь, почему нельзя запускать N больше. Пиши отдельные tests против CPU для N=1,31,32,33,255,256,257,1025. Используй warp shuffle (__shfl_down_sync) только с маской существующих lanes; внутри warp не полагайся на неявную синхронизацию. __syncwarp(mask) нужен при определённых обменах через shared, __syncthreads — block. Cooperative groups и CUB DeviceReduce/DeviceScan — библиотеки/абстракции для production.

## 5. Уровень интервью
Докажи корректность: инвариант partial каждого шага равен сумме непересекающегося диапазона. Опиши speed vs accuracy, Kahan/pairwise sum, neutral handling и пустой input. Для prefix sum объясни почему offsets уникальны, проверь count output. Для histogram сравни uniform vs one-hot, сколько атомиков, память, occupancy. Выбери CUB прежде чем писать production clone, сравни с него. Сильный кандидат умеет отладить OOB и divergent barrier, объяснить when atomic better, when local reduction better.

## Лабораторная по математике

Выполни `python3 math_lab.py` из этой папки. Программа проверяет вычисления на CPU; она не измеряет CUDA. Предскажи ответ на бумаге до запуска, затем измени числа и добавь проверку.

[Исходник](math_lab.py)
