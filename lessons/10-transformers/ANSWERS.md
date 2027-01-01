# Урок 10. Разбор ответов

Не читай до решения. Для практических задач эталон — критерии корректности и воспроизводимый эксперимент, а не единственный кусок кода.

### 1. Начальный
1/√16=0.25.

### 2. Junior
Autoregressive prediction при генерации не знает будущего, training должен соблюдать ту же причинность.

### 3. Middle
2×24×4×128×4096×2×2 = 402,653,184 B =384 MiB.

### 4. Middle
Все старые exp должны иметь одинаковый новый denominator scale: множитель exp(m−m′) рескейлит old l и a.

### 5. Senior
MHA Hkv=Hq, GQA Hkv<Hq группами, MQA Hkv=1. При прочих равных KV линейно по Hkv; качество, attention kernels, TP mapping обсуждать отдельно.

### 6. Практика
Compute full causal for T=1,2,17; decode сохраняет K/V, query last position uses same prefix; stable softmax, compare all positions with tolerance, mask never future, reset and overflow tests.
