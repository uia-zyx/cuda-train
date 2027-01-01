# Урок 10 · Внутри Transformer и LLM

**Начни здесь:** [объяснение простыми словами](START_HERE.md). Не пропускай вводный этап.

[← GEMM](../09-linear-algebra/README.md) · [PyTorch →](../11-pytorch/README.md)


**Полный урок:** [подробное объяснение и математика](DEEP_DIVE.md) · [математический пример](math_lab.py) · [вопросы собеседования](QUESTIONS.md) · [ответы](ANSWERS.md).

[Наглядные схемы](VISUAL.md) · [Термины по-русски](TERMS.md) · [Подробный разбор исходников](CODE_GUIDE.md) · [Практика и самопроверка](PRACTICE.md) · [Общий маршрут](../../PLAN.md)

Команды в теории запускай из корня репозитория. Чтобы запускать только этот урок из его папки, используй `make run`.

Token → embedding → attention/MLP blocks → logits. Q,K,V = X Wq/Wk/Wv. Attention scores QKᵀ/sqrt(d); causal mask запрещает смотреть будущее; row softmax; out = P V. RoPE вращает пары координат Q/K по позиции (конкретное расположение зависит от модели). RMSNorm стабилизирует масштаб. SwiGLU и MLP — важные потребители GEMM.

Prefill обрабатывает всю входную последовательность; decode добавляет токен за шаг и использует cached K,V. KV memory ≈ 2×layers×kv_heads×head_dim×tokens×batch×bytes_per_element; при GQA kv_heads меньше числа query heads. В онлайн softmax поддерживаются running max m, normalizer l, weighted sum acc. Новый score s: m'=max(m,s), alpha=exp(m-m'), p=exp(s-m'), l'=alpha*l+p, acc'=alpha*acc+p*v. Такой алгоритм избегает полной матрицы scores, но GPU FlashAttention дополнительно использует tiled/memory movement и parallelism.

```bash
python3 lessons/03-math/reference.py
python3 lessons/10-transformers/paged_cache.py
./build/cuda/12_softmax
./build/cuda/13_rmsnorm
./build/cuda/14_online_attention
```
[12_softmax](12_softmax.cu) большие logits, [13_rmsnorm](13_rmsnorm.cu), [14_online_attention](14_online_attention.cu) causal serial baseline; CPU reference и KVCache parity.
**Упражнения:** сравни naive/online при экстремальном score, добавь batch и heads; реализуй RoPE для выбранного interleaved layout и проверь сохранение нормы. Просчитай KV для L32,H8,D128,T8192,B1,FP16. 
**Ответ:** ≈1 GiB без allocator/metadata/weights. Gate: объясни O(T²D) attention, почему decode часто bandwidth bound, различие GQA/MQA/MHA и зачем cache.
