# Урок 14. Разбор ответов

Не читай до решения. Для практических задач эталон — критерии корректности и воспроизводимый эксперимент, а не единственный кусок кода.

### 1. Начальный
Время до первого токена; клиент first nonempty chunk — приближение, не обязательно ровно токен.

### 2. Junior
200/4=50 output tok/s aggregate.

### 3. Middle
Little’s law: 8×.25=2 при стабильной системе и одинаковых границах.

### 4. Middle
128KiB×4096=512MiB/seq; ×3=1536MiB=1.5GiB.

### 5. Senior
Memory admission budget with per-request token caps, bounded queue + deadlines/rate limit, backpressure, release on cancel, metrics, fail gracefully. Investigate memory breakdown and no uncontrolled retries.

### 6. Практика
Один совместимый реальный runtime, actual server endpoint, fixed prompt/load/model parameters, concurrency1/2/4/8/16, TTFT proxy and usage, p95/errors/VRAM, queue vs active. Simulate disconnect and prove release, document limitations.
