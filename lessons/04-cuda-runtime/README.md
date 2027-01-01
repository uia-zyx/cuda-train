# Урок 04 · CUDA runtime и SIMT

**Начни здесь:** [объяснение простыми словами](START_HERE.md). Не пропускай вводный этап.

[← Математика](../03-math/README.md) · [Память →](../05-memory/README.md)


**Полный урок:** [подробное объяснение и математика](DEEP_DIVE.md) · [математический пример](math_lab.py) · [вопросы собеседования](QUESTIONS.md) · [ответы](ANSWERS.md).

[Наглядные схемы](VISUAL.md) · [Термины по-русски](TERMS.md) · [Подробный разбор исходников](CODE_GUIDE.md) · [Практика и самопроверка](PRACTICE.md) · [Общий маршрут](../../PLAN.md)

Команды в теории запускай из корня репозитория. Чтобы запускать только этот урок из его папки, используй `make run`.

GPU состоит из SM. Block исполняется на одном SM, warp обычно 32 потока. Grid содержит блоки. CUDA kernel объявляется __global__, вызывается <<<grid,block,shared_bytes,stream>>>. Host вызов асинхронный. Индекс i=blockIdx.x*blockDim.x+threadIdx.x; при grid-stride цикл покрывает произвольный N. У каждого thread свои регистры, threads блока могут синхронизироваться, между блоками общего __syncthreads нет.

Порядок: allocate cudaMalloc → H2D → kernel → check launch (cudaGetLastError) → synchronize/копирование → D2H → free. CUDA launch может завершиться успешно, а execution fault обнаружится позже; проверяй оба. RAII в include/lab.cuh предотвращает пропущенное освобождение. Ошибка может остаться sticky после illegal access; не продолжай измерения.

## Практика
```bash
make cuda-build
./build/cuda/01_index
./build/cuda/02_vector
./build/cuda/03_fusion
```
[01_index](01_index.cu) проверяет 8 хвостов. [02_vector](02_vector.cu) ограничивает число блоков и покрывает массив grid-stride. [03_fusion](03_fusion.cu): две стадии vs одно ядро, промежуточный global buffer исчезает. Не утверждай ускорение до замера.

**Задачи:** N=1000,B=256 — сколько блоков? Что произойдёт без i<n? Измени B на 32,64,128,256,512; сохраняй CSV и check_close. Сделай SAXPY y=a*x+y и сравни с CPU. 
**Ответ:** ceil(1000/256)=4; 24 лишних thread пишут за границей без условия. Gate: sanitizer проходит, объясни launch/execute ошибку и почему больше blocks не всегда быстрее.
