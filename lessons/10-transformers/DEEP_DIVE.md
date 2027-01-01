# Урок 10. Подробный учебник

[Краткое содержание](README.md) · [Практикум](PRACTICE.md) · [Вопросы](QUESTIONS.md)

## 1. LLM  нуля
Текст токенизируется в ID (не равно количество слов). Embedding lookup превращает ID в вектор D. Transformer блок содержит attention, MLP (feed-forward), residual, normalization. Token representations X[T,D]. Q=XWq, K=XWk, V=XWv; для каждой головы размер d. Scores S=QKᵀ/√d, softmax по key positions, output A=softmax(S)V. Causal mask разрешает j≤i: будущее не видно. Для T=3 mask: [1,0,0];[1,1,0];[1,1,1]. Attention матрица T×T — потенциально O(T²) memory, compute O(T²d), causal примерно половина работы.

## 2. Числа руками
q=[1,0], k₁=[1,0],k₂=[0,1], d=2. scores=[1/√2,0]≈[.7071,0]. Softmax weights≈[0.6698,0.3302]. v₁=[2,0],v₂=[0,4], output≈[1.3395,1.3210]. Если causal и query первый, доступен только v₁. Устойчивый softmax вычитает max. Online softmax обрабатывает score s, running max m, normalizer l, weighted numerator a: m'=max(m,s), l'=l exp(m−m')+exp(s−m'), a'=a exp(m−m')+exp(s−m')v; итог a/l. Предыдущий нормализатор перенормирован при изменении max. Это ключевой математический принцип IO-aware attention; учебный 14_online_attention.cu — serial baseline, не FlashAttention production.

RMSNorm: yᵢ=wᵢxᵢ/√(mean(x²)+eps). x=[3,4], w=[1,1], eps≈0: rms=√12.5≈3.5355, y≈[.8485,1.1314]. LayerNorm вычитает μ и делит на std. RoPE поворачивает 2D пары (x,y)→(x cosθ−y sinθ,x sinθ+y cosθ), θ position×frequency; сохраняет L2 норму, влияет на relative attention. Для (1,0), θ=π/2→(0,1). MLP activation GELU/SiLU/SwiGLU; feed-forward часто расширяет D, затем сжимает. Residual помогает gradient flow. Training cross entropy и backward; inference forward без gradients.

## 3. Prefill, decode и KV память
Prefill обрабатывает prompt батчем, decode выдаёт по одному шагу токена. KV cache хранит K,V прошлых позиций, чтобы не пересчитывать каждый раз. Для L layers, Hkv kv heads, d head dim, T context, B batch, b bytes/element: 2×L×Hkv×d×T×B×b bytes. 32L,8heads,128d,8192T,1B,FP16: 2×32×8×128×8192×2=1GiB. При batch4 — 4GiB без weights, activations, overhead. GQA/MQA уменьшают Hkv relative query heads. Block allocator хранит логическую sequence positions→physical pages. При page16 токенов, seq length17 требует 2 pages, 32 capacity, unused15; page16 tradeoff fragmentation and metadata. paged_cache.py demonstrator, не production memory manager.

## 4. Разбор кода
12_softmax.cu проверяет max subtraction и хвосты, 13_rmsnorm.cu reduction квадратов, 14_online_attention.cu один thread per query, D=16, scale0.25=1/√16. Обходит j≤row, обновляет m/l/acc, затем делит. CPU reference материализует scores и double accumulation, сравнивает output. paged_cache.py: allocate blocks, locate logical position, release, OOM без частичной mutation; проверь два запроса и capacity. Для обучения смотри PyTorch SDPA, FlashAttention paper, Triton examples. При inference batch small decode часто memory-bandwidth bound, prefill compute-heavy, но проверяй counters.

## 5. Что знать для работы
Transformer variants: multi-head/GQA/MQA, RoPE scaling, sliding-window/long-context, MoE routing/expert imbalance, quantization weight/activation/KV, speculative decoding acceptance vs draft overhead, prefix cache isolation, continuous batching. Training: backprop, Adam/AdamW, loss scaling mixed precision, gradient clipping, initialization, LR scheduling, checkpoint/recompute, eval leakage. Не называй perplexity accuracy: perplexity=exp(mean negative log likelihood). Сравни качество и latency при изменении kernel/dtype/allocator; прежде оптимизации докажи равенство causal and cache outputs. Никакой привязки к закрытому inference engine.

## Лабораторная по математике

Выполни `python3 math_lab.py` из этой папки. Программа проверяет вычисления на CPU; она не измеряет CUDA. Предскажи ответ на бумаге до запуска, затем измени числа и добавь проверку.

[Исходник](math_lab.py)
