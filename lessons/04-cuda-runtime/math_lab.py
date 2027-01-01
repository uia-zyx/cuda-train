"""Учебный CPU-эталон первой CUDA-задачи. Без CUDA, потоков и измерений GPU."""


def block_count(n, threads):
    """Число одинаковых блоков для n элементов, математическая модель."""
    if n < 0 or threads <= 0:
        raise ValueError("n >= 0 and threads > 0 required")
    # // — целая часть деления положительных чисел.
    return (n + threads - 1) // threads


def simulate_add_one(values, threads, reverse=False, trace=False):
    """Последовательный CPU расчёт индексов и отдельных копий host/device.

    reverse меняет порядок обхода логических потоков, не планирование GPU.
    d — список Python, а не указатель CUDA. None моделирует ещё не записанную
    ячейку; это НЕ утверждение, что cudaMalloc инициализирует память None/0.
    """
    host = list(values)                # исходный список CPU
    n = len(host)
    original = host.copy()
    blocks = block_count(n, threads)

    device = [None] * n                # модель отдельного буфера
    device[:] = host                   # модель H2D: перенести все значения
    if trace:
        print(f"Модель: n={n}, threads={threads}, blocks={blocks}, bytes={n * 4}")
        print("H2D: host =", host, "device =", device)

    # Сначала составим список всех созданных логических исполнителей.
    logical_threads = []
    for block_id in range(blocks):
        for thread_id in range(threads):
            logical_threads.append((block_id, thread_id))
    if reverse:
        logical_threads.reverse()

    written = []
    skipped = []
    for block_id, thread_id in logical_threads:
        i = block_id * threads + thread_id
        if i < n:
            device[i] = device[i] + 1
            written.append(i)
            decision = "обрабатываем"
        else:
            skipped.append(i)
            decision = "пропускаем"
        if trace:
            print(f"block={block_id}, thread={thread_id}, i={i}: {decision}")

    # Эталон подтверждает, что обычная отдельная копия h ещё не обновилась.
    assert host == original
    assert device == [v + 1 for v in original]
    assert sorted(written) == list(range(n))
    assert sorted(skipped) == list(range(n, blocks * threads))
    if trace:
        print("До D2H:  host =", host, "device =", device)

    host[:] = device                   # модель D2H: перенос результата обратно
    if trace:
        print("После D2H: host =", host)
    # Отдельная область больше не нужна. Python освободит ссылку, это
    # не реальный cudaFree и не моделирование работы драйвера.
    device = None
    return host


def indices(n, b, g):
    """Позже: CPU расчёт grid-stride индексов, старое упражнение курса."""
    return [i for t in range(b * g) for i in range(t, n, b * g)]


if __name__ == "__main__":
    assert block_count(10, 4) == 3
    assert block_count(8, 4) == 2
    assert block_count(0, 4) == 0
    assert simulate_add_one(range(10), 4, trace=True) == list(range(1, 11))

    for n in [0, 1, 8, 9, 10, 13, 17, 31, 32, 33, 257, 1025]:
        for threads in [1, 4, 8, 32, 128]:
            values = [i * 3 - 10 for i in range(n)]
            expected = [v + 1 for v in values]
            assert simulate_add_one(values, threads) == expected
            assert simulate_add_one(values, threads, reverse=True) == expected
    print("CPU: размеры, границы, H2D/D2H-копии, прямой/обратный порядок: PASS")

    # Сохраняем старое упражнение о покрытии произвольного массива.
    for n in [0, 1, 31, 32, 33, 1025, 10003]:
        assert sorted(indices(n, 128, 3)) == list(range(n))
    assert (1000 + 255) // 256 == 4
    print("Grid-stride covers every element exactly once: PASS")
    print("CUDA/GPU не запускались: это CPU-проверка арифметики.")
