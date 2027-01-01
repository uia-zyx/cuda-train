# Урок 06. Разбор ответов

Не читай до решения. Для практических задач эталон — критерии корректности и воспроизводимый эксперимент, а не единственный кусок кода.

### 1. Начальный
[1,3,7] и [0,1,3].

### 2. Junior
log₂1024=10 stages, additions=1023.

### 3. Middle
Exclusive [0,1,1,1,2]; valid indices 0,3,4 → positions 0,1,2.

### 4. Middle
Очень много разных threads обновляют один адрес, contention; local partial bins могут уменьшить число global updates.

### 5. Senior
Определить numeric contract; фиксированный tree/order и deterministic input, accumulation higher precision при необходимости, тесты adverse magnitudes, NaN/Inf, compare reference; измерить стоимость.

### 6. Практика
Scan блоков с tail protection, scan block totals, uniform add, valid scatter, CPU oracle и memcheck; пустой массив, all true/all false, random masks, сравнение CUB.
