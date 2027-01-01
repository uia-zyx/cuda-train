# 09 · Внутри Transformer и LLM
[← GEMM](08-linear-algebra.md) · [PyTorch →](10-pytorch.md)

Token → embedding → attention/MLP blocks → logits. Q,K,V = X Wq/Wk/Wv. Attention scores QKᵀ/sqrt(d); causal mask запрещает смотреть будущее; row softmax; out = P V. RoPE вращает пары координат Q/K по позиции (конкретное расположение зависит от модели). RMSNorm стабилизирует масштаб. SwiGLU и MLP — важные потребители GEMM.

Prefill обрабатывает всю входную последовательность; decode добавляет токен за шаг и использует cached K,V. KV memory ≈ 2×layers×kv_heads×head_dim×tokens×batch×bytes_per_element; при GQA kv_heads меньше числа query heads. В онлайн softmax поддерживаются running max m, normalizer l, weighted sum acc. Новый score s: m'=max(m,s), alpha=exp(m-m'), p=exp(s-m'), l'=alpha*l+p, acc'=alpha*acc+p*v. Такой алгоритм избегает полной матрицы scores, но GPU FlashAttention дополнительно использует tiled/memory movement и parallelism.

```bash
python3 examples/python/reference.py
python3 examples/python/paged_cache.py
./build/cuda/12_softmax
./build/cuda/13_rmsnorm
./build/cuda/14_online_attention
```
[12_softmax](../examples/cuda/12_softmax.cu) большие logits, [13_rmsnorm](../examples/cuda/13_rmsnorm.cu), [14_online_attention](../examples/cuda/14_online_attention.cu) causal serial baseline; CPU reference и KVCache parity.
**Упражнения:** сравни naive/online при экстремальном score, добавь batch и heads; реализуй RoPE для выбранного interleaved layout и проверь сохранение нормы. Просчитай KV для L32,H8,D128,T8192,B1,FP16. 
**Ответ:** ≈1 GiB без allocator/metadata/weights. Gate: объясни O(T²D) attention, почему decode часто bandwidth bound, различие GQA/MQA/MHA и зачем cache.
