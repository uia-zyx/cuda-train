# 04 · Память, coalescing, банки
[← Runtime](03-runtime.md) · [Примитивы →](05-primitives.md)

Регистры приватны потоку; shared — блоку; global VRAM доступна устройству, но выше latency. Local memory может находиться в global (spill). L1/L2 — аппаратные кеши, постоянная память полезна для broadcast read-only. CPU pageable и pinned host memory отличаются возможностями DMA/async transfers. Для warp соседние адреса часто дают меньше транзакций (coalescing); stride расточает пропускную способность. Shared memory разбита на банки: при чтении колонок плитки 32×32 потоки могут конфликтовать; padding +1 меняет stride. Occupancy — доля активных warps от аппаратного максимума, зависит от регистров, shared и размера block; это не синоним полезной загрузки.

## Практика
```bash
./build/cuda/04_transpose
ncu --set basic ./build/cuda/04_transpose
```
[04_transpose](../examples/cuda/04_transpose.cu) сначала пишет strides, затем загружает coalesced tile и пишет транспонированную. Условные загрузки/выгрузки защищают неполные tiles; все threads вызывают barrier.

**Упражнения:** убери +1 у shared, сохрани correctness, сравни Nsight; размеры 37×65 и 1021×513 плюс квадратный 1024²; придумай 32×8 threads, где каждый обрабатывает 4 строки. Измеряй effective bandwidth (2*N*4 / t, bytes/s), сравни с профилированным DRAM трафиком (они не равны). Рассчитай, влезают ли 32×33×4 байта в shared.
**Ответ:** 4224 B на блок. Gate: можешь объяснить, почему tiled не обязана выигрывать для маленьких матриц, и подтверждаешь отсутствие неверного доступа.
