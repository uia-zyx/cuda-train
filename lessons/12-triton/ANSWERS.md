# Урок 12. Разбор ответов

Не читай до решения. Для практических задач эталон — критерии корректности и воспроизводимый эксперимент, а не единственный кусок кода.

### 1. Начальный
3; последний valid один элемент.

### 2. Junior
Нет: 0 может стать ложным max. Используй −∞ для float max.

### 3. Middle
ceil(37/16)=3, ceil(23/16)=2, всего6.

### 4. Middle
Она одноразовая/зависит от shape cache; first-use latency отдельно, steady performance отдельно.

### 5. Senior
Noise/thermal, неподходящие reps, неверный key shapes/dtype/hardware, correctness различия, workload mismatch. Повторить и validate.

### 6. Практика
Masked load sum, invalid lanes zero for sum, divide на actual N, eps; compare PyTorch and tails; measure eager/compile/custom, dtype and error; use documented stride contract.
