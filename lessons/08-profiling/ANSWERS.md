# Урок 08. Разбор ответов

Не читай до решения. Для практических задач эталон — критерии корректности и воспроизводимый эксперимент, а не единственный кусок кода.

### 1. Начальный
Speedup=1.25×; снижение20%.

### 2. Junior
ceil(.95×5)=5 →100. Маленькая выборка ненадёжна для tail.

### 3. Middle
I=2; BW×I=400 GFLOP/s=0.4 TFLOP/s, меньше peak.

### 4. Middle
CUDA events на stream для kernel, synchronized monotonic host clock для полной операции, отдельно transfer/queue.

### 5. Senior
1/(.8+.2/5)=1/.84≈1.1905×, Amdahl.

### 6. Практика
Одинаковый GPU/input/dtype/reps, warmup; randomized or ABBA sequence, raw times, mean/median/p95, no errors; hypothesis from counters, one change, same oracle.
