# Урок 11. Разбор ответов

Не читай до решения. Для практических задач эталон — критерии корректности и воспроизводимый эксперимент, а не единственный кусок кода.

### 1. Начальный
24.

### 2. Junior
Меняются strides и логический порядок, storage может быть тем же.

### 3. Middle
z=1>0, dy/dx=2, dL/dx=8.

### 4. Middle
opcheck проверяет регистрацию/contract, gradcheck численное соответствие производной. Оба полезны, одно не заменяет другое.

### 5. Senior
Producer tensors записаны на текущем stream; другой default stream не обязательно ждёт их, allocator lifetime/order может нарушиться. Guard device/current stream, test non-default.

### 6. Практика
Для r=sqrt(mean(x²)+eps), z=x/r,w: g_scaled=g*w; dx=g_scaled/r−x*sum(g_scaled*x)/(N*r³), dw=g*x/r with appropriate reduction. Test gradcheck double reference, shapes/dtype/empty, CUDA current stream; verify error tolerance.
