# C++ для CUDA: память, владение и границы низкоуровневой системы

Продолжение базового синтаксиса C++. Все самостоятельные примеры рассчитаны на C++17. В CPU-лаборатории [cpp_depth_lab.cpp](lessons/02-cpp/cpp_depth_lab.cpp) те же свойства проверяются небольшими тестами. Из корня курса запусти `make cpu-depth-test`. Остальные команды, содержащие только имена файлов, выполняются из lessons/02-cpp. Примеры с CUDA выделены отдельно: требуют установленного Toolkit и GPU. Не нужно запускать специально приведённый ошибочный код, кроме отдельной диагностики под инструментом проверки памяти.

## 01. Где находится объект и когда он живёт

Хранение (storage duration) отвечает на вопрос, как долго выделена память; время жизни (lifetime) — когда в этой памяти существует объект конкретного типа. Это не одно и то же. Область видимости (scope) определяет, где можно написать имя объекта.

- Автоматическая память: локальная переменная существует до выхода из области; обычно компилятор использует стек, но это не гарантия стандарта.
- Статическая: глобальная или `static` локальная переменная; хранение продолжается до завершения программы.
- Потоковая: `thread_local` создаёт отдельный экземпляр для каждого CPU-потока.
- Динамическая: память выделяется по запросу; её освобождение зависит от владельца, например `unique_ptr`.

```cpp
#include <cassert>
#include <memory>
int calls() {
    static int n = 0;
    return ++n;
}
int main() {
    auto owner = std::make_unique<int>(42);
    int* borrowed = owner.get();
    { int value = 5; assert(value == 5); }
    assert(calls() == 1 && calls() == 2);
    assert(*borrowed == 42); // owner всё ещё существует
}
```

Переменная `borrowed` хранит адрес; она не владеет ресурсом. `owner.get()` не увеличивает срок жизни. Когда владелец уничтожится, читать `*borrowed` запрещено. Объект `value` после блока исчезает, а `n` сохраняет значение.

Для CUDA важны две независимые стороны: жизнь host-объекта/буфера и жизнь GPU-выделения. Не путайте существование C++-указателя с доступностью памяти на устройстве. После `cudaFree` адрес сам по себе не становится безопасным лишь потому, что его переменная ещё существует.

Источник: [проект стандарта C++17, basic.life](https://timsong-cpp.github.io/cppwp/n4659/basic.life), [basic.stc](https://timsong-cpp.github.io/cppwp/n4659/basic.stc).

## 02. Висячие адреса: ссылки, перераспределение и use-after-free

Висячий указатель (dangling pointer) содержит адрес, но объекта по этому адресу больше нет. Даже если программа «пока работает», обращение к мёртвому объекту может иметь неопределённое поведение (UB). Компилятор не обязан диагностировать UB.

```cpp
#include <vector>
#include <cassert>
int main() {
    std::vector<int> v{3, 5};
    int* old = v.data();
    // Не используйте old после следующей строки:
    v.reserve(v.capacity() + 1);
    auto* current = v.data();
    assert(current[1] == 5);
}
```

`reserve` при увеличении ёмкости перемещает элементы в новое размещение, а старые указатели, ссылки и итераторы становятся недействительными. Само значение переменной `old` не очищается.

Ещё типовые ошибки: вернуть ссылку на локальную переменную, вызвать `delete` дважды, захватить `[&local]` в асинхронном задании, которое переживёт блок. Передача `&local` в CUDA API не отменяет правила lifetime: передача данных может ещё идти после выхода функции.

Исправление зависит от задачи: вернуть значение, передать владение через `unique_ptr`, закрепить объект в области до завершения работы, хранить индекс вместо адреса при изменении `vector`. Индекс тоже проверяйте после удаления элементов: он не является уникальным идентификатором.

Источник: [C++17 vector.capacity](https://timsong-cpp.github.io/cppwp/n4659/vector.capacity), [basic.life](https://timsong-cpp.github.io/cppwp/n4659/basic.life).

## 03. RAII и время жизни асинхронного задания

RAII (Resource Acquisition Is Initialization) — ресурс приобретается при создании владельца и освобождается при уничтожении. Например `vector` освобождает своё хранилище, `unique_ptr` вызывает deleter, `lock_guard` разблокирует mutex.

Но освобождение должно происходить после **последнего использования**, а не просто в конце функции, запустившей работу.

```cpp
#include <future>
#include <vector>
#include <cassert>
int main() {
    std::vector<int> data{4, 9};
    auto job = std::async(std::launch::async, [&data] {
        return data[0] + data[1];
    });
    assert(job.get() == 13);
} // data уничтожается после get()
```

`std::launch::async` явно выбирает асинхронный запуск; `get()` ждёт результат. Нельзя считать, что все виды future и задач ведут себя одинаково. CPU-работник только читает `data`, поэтому параллельной модификации нет.

В CUDA аналогичный контракт: создать выделение и поток, поставить копирование/ядро в очередь, дождаться события или потока, затем освобождать host/device ресурсы. Pinned host memory (`cudaMallocHost`) позволяет асинхронную передачу, но нельзя менять или освобождать её до завершения соответствующей операции.

```cpp
// Фрагмент CUDA: stream, host и device успешно созданы.
CUDA_CHECK(cudaMemcpyAsync(device, host, bytes,
                           cudaMemcpyHostToDevice, stream));
CUDA_CHECK(cudaStreamSynchronize(stream));
// Только после успешного ожидания host можно переиспользовать.
```

`CUDA_CHECK` здесь означает проверку каждого `cudaError_t`, а не встроенный API. В реальной библиотеке RAII-владелец потока, события и буфера должен иметь явный контракт завершения. Не полагайтесь на неявную синхронизацию в освобождении CUDA-памяти; для stream-ordered allocation/free изучайте их отдельный контракт.

Источник: [CUDA Programming Guide, asynchronous execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html), [C++17 futures.async](https://timsong-cpp.github.io/cppwp/n4659/futures.async).

## 04. Перемещение: unique_ptr, shared_ptr и weak_ptr

Копирование ресурса создаёт второй независимый объект или запрещено. Перемещение передаёт состояние/владение другому объекту. `std::move(x)` лишь преобразует выражение в категорию, позволяющую вызвать перемещающий конструктор — само по себе оно ничего не перемещает.

```cpp
#include <cassert>
#include <memory>
#include <utility>
int main() {
    auto a = std::make_unique<int>(7);
    auto b = std::move(a);
    assert(!a && *b == 7);

    auto shared = std::make_shared<int>(11);
    std::weak_ptr<int> observer = shared;
    {
        auto other = shared;
        assert(shared.use_count() == 2);
    }
    assert(shared.use_count() == 1);
    shared.reset();
    assert(observer.expired());
}
```

`unique_ptr` — единственный владелец. `shared_ptr` разделяет срок жизни объекта между владельцами с помощью контрольного блока. `weak_ptr` не удерживает объект; `lock()` безопасно пытается получить временное владение. Это устраняет циклы сильных ссылок, когда два объекта иначе никогда не уничтожаются.

Объект, из которого переместили, обычно пригоден для уничтожения/присваивания; конкретное состояние зависит от типа. Для `unique_ptr` после передачи он пуст, но для перемещённого `vector` нельзя универсально обещать пустоту. Сам счётчик shared-владения не делает данные объекта потокобезопасными.

В CUDA RAII-выделение разумно делать move-only: копирование одного адреса в двух владельцев привело бы к двойному освобождению. Даже перемещение владельца не отменяет уже поставленное в очередь использование памяти.

Источник: [C++17 unique.ptr](https://timsong-cpp.github.io/cppwp/n4659/unique.ptr), [util.smartptr](https://timsong-cpp.github.io/cppwp/n4659/util.smartptr).

## 05. Значение, ссылка и const: контракт функции

Когда передаём `int x`, функция получает значение. `int& x` — имя уже существующего объекта; изменения видны вызывающему. `const int& x` — доступ для чтения через эту ссылку, но она не владеет объектом. Для больших объектов const-ссылка позволяет избежать копии; для маленького числа обычно понятнее просто значение.

```cpp
#include <cassert>
void increment(int& x) { ++x; }
int doubled(int x) { return x * 2; }
int main() {
    int a = 4;
    int b = doubled(a);
    assert(a == 4 && b == 8);
    increment(a);
    const int* ptr = &a;    // данные нельзя менять через ptr
    int* const fixed = &a;  // сам указатель нельзя переназначить
    ++*fixed;
    assert(*ptr == 6);
}
```

`const int* p` разрешает менять адрес в `p`, но не объект через `p`; `int* const p` обратное. `const int* const p` запрещает оба изменения через это имя. `const` не означает, что другие потоки не могут изменить исходный объект; синхронизация по-прежнему нужна.

`T&` обычно связывается с живущим lvalue; `const T&` может связаться с временным объектом. Особые правила продления жизни временных не распространяются автоматически через возвращённые функции ссылки.

На границе CUDA `const float* input` указывает на намерение читать массив, `float* output` — писать. Оба адреса должны быть валидны в соответствующем адресном пространстве, а диапазоны известного размера. 

Источник: [C++17 dcl.ref](https://timsong-cpp.github.io/cppwp/n4659/dcl.ref), [dcl.type.cv](https://timsong-cpp.github.io/cppwp/n4659/dcl.type.cv).

## 06. Alignment, padding и sizeof: почему структура весит больше суммы полей

Alignment (выравнивание) — требование к допустимому адресу объекта. Padding — скрытые байты между полями или в конце структуры для выполнения требований выравнивания. `sizeof(T)` включает эти байты, `alignof(T)` показывает требуемое выравнивание, `offsetof(T, field)` — смещение поля у standard-layout структуры.

```cpp
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <iostream>
struct Record { std::uint8_t kind; std::uint32_t count; };
int main() {
    static_assert(std::is_standard_layout_v<Record>);
    std::cout << sizeof(Record) << " "
              << alignof(Record) << " "
              << offsetof(Record, count) << "\n";
}
```

На типичной x86-64 ABI это `8 4 4`: kind в байте 0, padding занимает 1–3, count — 4–7. Это ожидаемый пример, а не всеобщая гарантия платформ. Для миллиона таких записей 8 000 000 байт против 5 000 000 байт полезных полей. Перестановка полей иногда уменьшает padding. 

`alignas(16)` задаёт усиленное выравнивание. Это может увеличить `sizeof` и объём передачи. Standard-layout помогает совместимости и использованию `offsetof`, но не гарантирует одинаковый layout/endianness разных ABI. Переносимый файл или протокол лучше сериализовать по полям.

Для CUDA при копировании массива структур проверяйте размер, offsets и требования alignment с обеих сторон. Нельзя просто выполнить `reinterpret_cast<float4*>` на произвольный адрес: требования к выравниванию и допустимому доступу должны выполняться.

Источник: [C++17 basic.align](https://timsong-cpp.github.io/cppwp/n4659/basic.align), [class.mem](https://timsong-cpp.github.io/cppwp/n4659/class.mem).

## 07. Байты, двоичные числа и порядок записи

Байт — минимальная единица адресуемой памяти; на распространённых системах 8 бит. `std::uint32_t`, если доступен, — беззнаковое 32-битное число. Представление числа в памяти зависит от порядка байтов (endianness). Число 0x01020304 имеет четыре байта: little endian обычно хранит 04 03 02 01, big endian — 01 02 03 04.

```cpp
#include <array>
#include <cassert>
#include <cstdint>
int main() {
    std::uint32_t v = 0x01020304u;
    std::array<unsigned char, 4> wire{};
    for (unsigned i = 0; i < 4; ++i)
        wire[i] = static_cast<unsigned char>((v >> (8*i)) & 0xFFu);
    assert(wire[0] == 4 && wire[3] == 1);
    std::uint32_t result = 0;
    for (unsigned i = 0; i < 4; ++i)
        result |= std::uint32_t(wire[i]) << (8*i);
    assert(result == v);
}
```

`>>` сдвигает вправо, `& 0xFFu` оставляет младшие 8 бит, `<<` переносит байт обратно, `|=` объединяет. Пример формирует little-endian протокол независимо от порядка native-памяти на системе с 8-битным байтом. Для чтения байтов обычного объекта используйте `unsigned char` или `std::memcpy`; не выдавайте несовместимые указатели за одинаковые типы.

Практика: два беззнаковых числа по 16 бит помещаются в одно uint32: старшие 16 бит — первое, младшие — второе. Маской 0xFFFF и сдвигом на 16 извлеките их. Так становятся понятнее упакованные форматы квантования; но layout каждого формата надо изучать отдельно.

Источник: [C++17 basic.types](https://timsong-cpp.github.io/cppwp/n4659/basic.types), [expr.shift](https://timsong-cpp.github.io/cppwp/n4659/expr.shift).

## 08. C++ memory model: конкурентное чтение и запись

CPU-потоки могут исполняться одновременно. Data race возникает, когда два потенциально одновременных конфликтующих доступа к одной memory location содержат запись, хотя бы один не атомарный, и между ними нет happens-before. Data race — UB. Два независимых чтения не являются конфликтом. `volatile` не заменяет mutex или atomic.

```cpp
#include <cassert>
#include <mutex>
#include <thread>
int main() {
    int count = 0;
    std::mutex m;
    auto work = [&] {
        for (int i=0;i<10000;++i) {
            std::lock_guard<std::mutex> lock(m);
            ++count;
        }
    };
    std::thread a(work), b(work);
    a.join();
    b.join();
    assert(count == 20000);
}
```

`lock_guard` блокирует mutex при создании и разблокирует в деструкторе. `++count` состоит из чтения, изменения и записи; mutex защищает весь составной шаг. `join` ждёт завершение задачи; только после обоих join безопасно читать count без блокировки в этом примере.

GPU тоже требует соблюдения порядка и видимости. CUDA `__syncthreads()` координирует только потоки блока, а не все блоки или CPU. CPU mutex не синхронизирует GPU-потоки. Для обмена между CPU и GPU нужны CUDA runtime synchronization или документированные атомарные операции с подходящими областями действия.

Источник: [C++17 intro.races](https://timsong-cpp.github.io/cppwp/n4659/intro.races), [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html).

## 09. Atomics: relaxed, acquire и release без магии

Atomic означает, что конкретная атомарная операция не наблюдается наполовину выполненной. Порядок (memory order) отдельно задаёт, какие окружающие операции должны стать видимы. Relaxed даёт атомарность и порядок модификаций одного атомика, но не публикует другие данные. Release/acquire могут создать связь синхронизации, если чтение acquire получает значение от соответствующей release-записи (или release sequence).

```cpp
#include <atomic>
#include <cassert>
#include <thread>
int main() {
    int data = 0;
    std::atomic<bool> ready{false};
    std::thread worker([&]{
        data = 73;
        ready.store(true, std::memory_order_release);
    });
    while (!ready.load(std::memory_order_acquire))
        std::this_thread::yield();
    assert(data == 73);
    worker.join();
}
```

Публикация: запись data происходит до store-release, успешный load-acquire синхронизируется с store-release, последующее чтение data получает гарантию happens-before. Если оба порядка заменить на relaxed, эта гарантия исчезнет, чтение неатомарного data может стать data race. Неверный вариант не требуется запускать.

Relaxed подходит для счётчика независимых событий `counter.fetch_add(1, std::memory_order_relaxed)`, итог которого читается после join всех работников. Для составного инварианта из нескольких полей часто проще mutex. Порядок seq_cst — стандартный по умолчанию, сильнее relaxed/acquire-release; выбор weaker order обязан опираться на доказательство корректности, а не на обещание скорости.

Эта программа — учебная модель CPU. На GPU учитывайте CUDA memory scopes (block, device, system) и поддерживаемые атомарные примитивы; `std::atomic` из host C++ не становится GPU-публикацией автоматически.

Источник: [C++17 atomics.order](https://timsong-cpp.github.io/cppwp/n4659/atomics.order), [intro.races](https://timsong-cpp.github.io/cppwp/n4659/intro.races).

## 10. Cache lines и false sharing: независимые данные тормозят друг друга

CPU-кэш переносит данные группами байтов (cache lines), часто по 64 байта на современных x86-64 CPU. Два потока могут изменять разные переменные в одной линии; данные независимы, но когерентность кэша заставляет перемещать право записи всей линии между ядрами. Это false sharing: не ошибка вычисления, а потенциальная потеря производительности.

```cpp
#include <atomic>
#include <cstdint>
#include <cassert>
struct alignas(64) Counter {
    std::atomic<std::uint64_t> value{0};
};
int main() {
    Counter counters[2];
    counters[0].value.fetch_add(3, std::memory_order_relaxed);
    counters[1].value.fetch_add(5, std::memory_order_relaxed);
    assert(counters[0].value.load()==3);
    assert(counters[1].value.load()==5);
    static_assert(sizeof(Counter)>=64);
}
```

`alignas(64)` здесь экспериментальная стратегия для системы с линией 64 байта, не универсальная настройка. Размер массива двух записей будет не меньше 128 байт. Уменьшение false sharing оплачивается дополнительной памятью. Чтобы оценить выигрыш, вариант packed и padded должны выполнять одинаковое число атомарных операций, измеряться несколько раз под одинаковой нагрузкой, с проверкой числа событий. Лабораторная проверяет результат, а не обещает ускорение.

Аналогии GPU не буквальны: там важно совместное чтение/запись warp (coalescing), а также атомы и конфликты shared memory. Не переносите padding CPU-кэша в CUDA без профилирования.

Источник: [C++17 hardware interference size](https://timsong-cpp.github.io/cppwp/n4659/hardware.interference), [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html).

## 11. Ошибки, исключения и граница API

Ошибка в программе может быть штатным событием (например, файл отсутствует) или нарушением инварианта. Исключения C++ позволяют передать ошибку вызывающему кадру, пока деструкторы локальных объектов освобождают ресурсы. Код возврата делает ошибку явной частью интерфейса.

```cpp
#include <cassert>
#include <stdexcept>
#include <limits>
int safe_div(int a,int b) {
    if (b==0) throw std::invalid_argument("zero denominator");
    if (a == std::numeric_limits<int>::min() && b == -1)
        throw std::overflow_error("division overflow");
    return a/b;
}
int main() {
    bool caught=false;
    try { (void)safe_div(8,0); }
    catch (const std::invalid_argument&) { caught=true; }
    assert(caught && safe_div(8,2)==4);
}
```

Проверка переполнения через `std::numeric_limits<int>::min()` не зависит от того, сколько бит в int. `noexcept` — обещание, что исключение не покинет функцию; нарушение приводит к `std::terminate`. Деструкторы не должны выпускать ошибки наружу при раскрутке стека.

CUDA Runtime функции возвращают `cudaError_t`. Запуск kernel имеет асинхронный характер: немедленный вызов `cudaGetLastError()` позволяет проверить ошибки запуска, а успешная синхронизация (например, `cudaStreamSynchronize`) подтверждает завершение работы без обнаруженных runtime ошибок. Проверять нужно обе стороны. Через C ABI обычно возвращают стабильный код ошибки, не выпускают исключения C++ через границу.

Источник: [C++17 except](https://timsong-cpp.github.io/cppwp/n4659/except), [CUDA Runtime error handling](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__ERROR.html).

## 12. Шаблоны, constexpr, перегрузки и специализация без лишнего кода

Шаблон (template) задаёт семейство функций или типов. Компилятор подставляет конкретные типы и инстанцирует требуемую реализацию. Перегрузка — одинаковое имя функций с допустимо различающимися параметрами; выбор делается по аргументам. `constexpr` позволяет вычислять функцию на этапе компиляции, если контекст и аргументы позволяют это.

```cpp
#include <cassert>
#include <cstddef>
template <class T>
constexpr T twice(T value) { return value + value; }
constexpr std::size_t blocks(std::size_t n,std::size_t block) {
    return n / block + (n % block != 0);
}
int kind(int) { return 1; }
int kind(double) { return 2; }
int main() {
    static_assert(twice(3)==6);
    static_assert(blocks(1025,256)==5);
    assert(kind(2)==1 && kind(2.0)==2);
}
```

`class T` — параметр типа; `static_assert` — проверка на этапе компиляции. `blocks` использует деление и остаток, избегая потенциального переполнения в формуле `(n + block - 1) / block`. Предусловие: block больше нуля. `1025 = 4*256 + 1`, нужен пятый блок. 

В CUDA шаблон может параметризовать dtype, размер тайла или число потоков, а `if constexpr` убрать ветви неиспользуемого варианта. При этом много комбинаций увеличивает время компиляции и бинарник. Шаблон не гарантирует ускорения: сравнивайте с обычным кодом, сохраняя точность и корректность.

Источник: [C++17 temp](https://timsong-cpp.github.io/cppwp/n4659/temp), [dcl.constexpr](https://timsong-cpp.github.io/cppwp/n4659/dcl.constexpr).

## 13. Сборка, линковка, ABI и граница host/device

Компиляция переводит translation unit (обычно один .cpp после включения заголовков) в объектный файл. Линковщик соединяет объектные файлы и разрешает ссылки на символы. ABI (application binary interface) определяет машинные соглашения: как передаются аргументы, именуются и связываются символы, представляются типы.

```cpp
// api.hpp
#pragma once
extern "C" int add_numbers(int a, int b) noexcept;

// api.cpp
#include "api.hpp"
int add_numbers(int a, int b) noexcept { return a + b; }

// main.cpp
#include "api.hpp"
#include <cassert>
int main() { assert(add_numbers(2, 5)==7); }
```

Сохраните три файла отдельно (не объединяйте их как один), затем:

```bash
g++ -std=c++17 -c api.cpp -o api.o
g++ -std=c++17 -c main.cpp -o main.o
g++ api.o main.o -o abi_lab
./abi_lab
```

`-c` — компиляция без линковки, `-o` именует результат. Если убрать api.o на последнем шаге, получите unresolved/undefined reference. `extern "C"` задаёт C language linkage, обычно меняет привязку имени символа, но сам по себе не делает все C++ типы переносимыми между компиляторами. Стабильному API нужны согласованные типы, версии, владельцы памяти и соглашения об ошибках.

CUDA компилятор nvcc организует host и device compilation; `__global__` обозначает kernel, `__device__` — функцию для устройства, `__host__ __device__` — отдельные host/device версии. Нельзя автоматически вызывать произвольную host-функцию из device-кода. Для отдельных device translation units может потребоваться relocatable device code и device linking (`-rdc=true` в соответствующем сценарии). Проверяйте host compiler compatibility и архитектуры целевых GPU.

Источник: [C++17 basic.link](https://timsong-cpp.github.io/cppwp/n4659/basic.link), [dcl.link](https://timsong-cpp.github.io/cppwp/n4659/dcl.link), [NVIDIA nvcc: separate compilation](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#using-separate-compilation-in-cuda).

## 14. Санитайзеры и тесты: найти ошибку раньше профилирования

Тест сравнивает фактический результат с ожидаемым. AddressSanitizer (ASan) обнаруживает ряд неверных обращений к памяти, UndefinedBehaviorSanitizer (UBSan) — некоторые виды UB, ThreadSanitizer (TSan) — множество data races. Они не доказывают отсутствие всех ошибок и замедляют программу. Обычная сборка для измерения скорости выполняется отдельно.

```bash
g++ -std=c++17 -O1 -g -pthread -Wall -Wextra \
    -fsanitize=address,undefined -fno-omit-frame-pointer \
    cpp_depth_lab.cpp -o cpp_depth_asan
./cpp_depth_asan
# TSan собирайте отдельно, не вместе с ASan.
g++ -std=c++17 -O1 -g -pthread -fsanitize=thread \
    cpp_depth_lab.cpp -o cpp_depth_tsan
./cpp_depth_tsan
```

`-g` добавляет отладочную информацию; `-O1` — умеренная оптимизация; `-pthread` — поддержка CPU-потоков. TSan может не работать в некоторых окружениях; ошибка запуска инструмента не считается пройденным тестом.

Для CUDA device-кода используйте NVIDIA Compute Sanitizer:

```bash
compute-sanitizer --tool memcheck ./cuda_example
compute-sanitizer --tool racecheck ./cuda_example
```

Memcheck обнаруживает ряд некорректных доступов, racecheck ориентирован на hazards в shared memory, а не на любые data races. Для `initcheck` и `synccheck` существуют отдельные режимы. CPU ASan не анализирует все записи GPU; CUDA-тесты отдельно требуют совместимого GPU.

Перед оптимизацией проверьте 0, 1, N и длину, не кратную блоку; граничные числа; ошибочные входы; результат CPU-эталона; повторный запуск. Для float сравнивайте абсолютную и относительную погрешности осмысленно. Только после корректности измерьте throughput и latency в релизной сборке.

Источник: [GCC Instrumentation Options](https://gcc.gnu.org/onlinedocs/gcc/Instrumentation-Options.html), [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html).
