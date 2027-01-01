# Урок 07. Разбор ответов

Не читай до решения. Для практических задач эталон — критерии корректности и воспроизводимый эксперимент, а не единственный кусок кода.

### 1. Начальный
Отправленные в него операции; они не обязаны завершиться до возврата host launch.

### 2. Junior
Записать event после producer и cudaStreamWaitEvent в consumer, затем запуск dependent op.

### 3. Middle
Первый 14ms, далее четыре×7=28, итого42ms; без overlap 70ms.

### 4. Middle
Накладные submission/launch при replay графа, не гарантирует ускорения kernel.

### 5. Senior
Она не вытесняется обычным paging, может ухудшить состояние host RAM, выделение дорого; bounded pool + lifetime + measure.

### 6. Практика
Одинаковый объём/output и warmup; wall/event отдельно, Nsight timeline. Producer event consumer wait, освобождение buffers после completion, no races.
