# Урок 09. Разбор ответов

Не читай до решения. Для практических задач эталон — критерии корректности и воспроизводимый эксперимент, а не единственный кусок кода.

### 1. Начальный
2×2×3×4=48.

### 2. Junior
5×11, каждая ячейка dot длины 7.

### 3. Junior
Квантизация входных значений уже потеряла информацию; accumulation уменьшает следующий roundoff.

### 4. Middle
3×1024²×4=12,582,912 B; 2×1024³ / bytes≈170.667 FLOP/B, предполагаем одну загрузку.

### 5. Senior
Сопоставить dtype/shape, реальный quantization overhead, соответствующий packed matmul kernel и profiler, quality after dequant, end-to-end, VRAM. Простое quant/dequant не доказательство.

### 6. Практика
Rectangular tails, CPU double oracle, alpha/beta semantics, ld mapping; sanitizer; warmup/runs and GFLOP/s, запись dtype/math mode, отсутствие ложных Tensor Core claims.
