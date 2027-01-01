# 01 · C++: память и программа
[← Среда](00-environment.md) · [Математика →](02-math.md)

**Цель:** писать код без неопределённого поведения и понимать стоимость операций. Изучи целые типы, float/double, области видимости, const, указатели и ссылки, std::vector, std::span (C++20), copy/move, исключения, RAII. В CUDA часто нужна непрерывная память, доступ по указателю, явное управление lifetime.

`vector<float> x(n)` владеет непрерывным массивом; `x.data()` не владеет, становится невалидным при strong reallocation. `unique_ptr` переносит владение, не копирует. В указателях выражение p+i измеряется в элементах T, не в байтах. Сырой memcpy не копирует сложные C++ объекты корректно. Следи за overflow размера n*sizeof(T).

## Практика
```bash
make cpu-test
g++ -std=c++17 -O1 -g -fsanitize=address,undefined examples/cpp/01_raii.cpp -o /tmp/cuda-train-raii
/tmp/cuda-train-raii
```
Открой [01_raii.cpp](../examples/cpp/01_raii.cpp): перенеси unique_ptr, проверь изменения в копии vector. [02_parallel.cpp](../examples/cpp/02_parallel.cpp) делит N не кратное 4 без data race: потоки пишут непересекающиеся диапазоны. [03_layout.cpp](../examples/cpp/03_layout.cpp) транспонирует прямоугольную матрицу.

**Упражнения:** 
- Напиши `Buffer<T>` с move constructor, без copy, обработкой пустого массива. Тестируй ASan/UBSan.
- Реализуй vector add последовательно и с N worker threads, сравни времена отдельно от аллокаций. N=1,33,1e6. Не допускай деления на ноль.
- Сравни обход матрицы row-major и column-major, при одинаковой сумме. Объясни cache lines и prefetch.
- Напиши CPU GEMM для M=37,K=19,N=23, затем tile. Сравни с эталоном.

**Самопроверка:** при N=17,k=4 диапазоны [0,4),[4,8),[8,12),[12,17); все покрыты. Сложность transpose O(MN), GEMM O(MKN); память результата M×N. Gate: можешь объяснить race, lifetime, move и bounds без подсказки.
