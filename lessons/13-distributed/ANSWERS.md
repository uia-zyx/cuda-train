# Урок 13. Разбор ответов

Не читай до решения. Для практических задач эталон — критерии корректности и воспроизводимый эксперимент, а не единственный кусок кода.

### 1. Начальный
[11,22] на обоих ranks.

### 2. Junior
Ranks должны участвовать в одной и той же collective; mismatch может зависнуть/ошибиться.

### 3. Middle
2×3/4×256=384 MB. Approx for ring all-reduce.

### 4. Middle
4×2×8=64 samples.

### 5. Senior
Split compute/VRAM benefit versus communication overhead, bandwidth/latency, synchronization, topology/imbalance. Profile real workload, compare baseline and memory cap.

### 6. Практика
Split K dimension; per rank A[:,K_i]×B[K_i,:]; all_reduce sum, equal to full matmul; handle or reject uneven splits, verify device/rank and cleanup, profile Gloo and actual NCCL separately.
