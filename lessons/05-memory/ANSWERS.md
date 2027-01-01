# Урок 05. Разбор ответов

Не читай до решения. Для практических задач эталон — критерии корректности и воспроизводимый эксперимент, а не единственный кусок кода.

### 1. Начальный
128 B.

### 2. Junior
97 mod32=1; упрощённая модель.

### 3. Middle
Столбец ранее word32×lane, все bank0. После word33×lane banks lane mod32.

### 4. Middle
8,388,608 bytes/0.0002s=41.943 GB/s.

### 5. Senior
Снижение register count вызвало spills, ухудшилось ILP/cache, больше atomic contention/инструкций; сравнить unified profile, корректность, clocks.

### 6. Практика
Сверка с CPU, memcheck/synccheck, одинаковые inputs/launch metrics, coalescing и shared conflict report; показать оба timings и uncertainty.
