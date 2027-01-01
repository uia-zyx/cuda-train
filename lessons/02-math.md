# 02 · Математика и численная точность
[← C++](01-cpp.md) · [CUDA →](03-runtime.md)

**Цель:** знать операции, которые реально ускоряются. Матрицы X[M,K] и W[K,N] дают Y[M,N], Y[i,j]=sum_k X[i,k] W[k,j]. Скалярное произведение предполагает accumulation; floating point не ассоциативен: (1e20 + -1e20)+1 и 1e20+(-1e20+1) отличаются в FP32. Разность CPU/GPU не обязательно баг, сравнивай с atol+rtol*abs(reference), проверяй NaN/Inf.

Softmax: exp(x_i-max(x))/sum_j exp(x_j-max(x)). Сдвиг предотвращает overflow. RMSNorm: x_i w_i / sqrt(mean(x²)+eps), не вычитает среднее как LayerNorm. FP16 имеет меньше диапазон, BF16 больше диапазон, меньше мантиссу; аккумуляция FP32 часто нужна для точности. Числа NaN, Inf, subnormal и округление анализируй отдельно.

## Практика
```bash
python3 examples/python/reference.py
make python-test
```
[reference.py](../examples/python/reference.py) — независимый простой CPU-оракул (GEMM, softmax, RMSNorm, RoPE, attention, KV, quant, roofline). Не заменяй oracle тем же алгоритмом GPU, иначе общая ошибка может пройти оба теста.

**Задачи:** руками посчитать [[1,2],[3,4]] × [[5],[6]]; stable softmax [1000,1001,1002]; FP16 rounding на маленьких и больших значениях; quantize INT8 для [-1,0,1]. Сравни CPU float64 с FP32 на случайных и крайних случаях.
**Ответы:** [[17],[39]]; приблизительно [0.0900,0.2447,0.6652]; scale=1/127, номера [-127,0,127]. Gate: можешь выводить размерность, погрешность, проверять конечность и инварианты (softmax sum=1).
