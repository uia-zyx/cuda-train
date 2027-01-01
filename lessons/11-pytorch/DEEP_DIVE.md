# Урок 11. Подробный учебник

[Краткое содержание](README.md) · [Практикум](PRACTICE.md) · [Вопросы](QUESTIONS.md)

## 1. От Python к CUDA operation
PyTorch tensor — shape, strides, dtype, device, storage, autograd metadata. x.view reshapes без копии только если layout совместим; transpose обычно меняет strides; reshape может копировать. Когда вызываешь torch.relu(x), dispatcher выбирает реализацию для CPU/CUDA, autograd, autocast и другие dispatch keys. CUDA op выполняется на текущем stream устройства tensor, не обязательно default и GPU0. Модель может быть на GPU1; use device guard, current stream. Tensor conversion .to(device) может копировать. .item() на CUDA часто synchronizes. Не выполняй Python loops по каждому GPU scalar.

## 2. Backward с нуля
Для y=max(0, a x+b), derivative dy/dx = a, если ax+b>0; иначе 0 (в kink принято 0 по контракту ReLU). Если incoming gradient g=dL/dy, chain rule dL/dx=g×a×mask. x=[−1,1,3],a=2,b=−1 → z=[−3,1,5], y=[0,1,5]. Incoming g=[3,4,5] → dx=[0,8,10]. Если a,b требуют grad как tensors, надо также da=Σg mask x, db=Σg mask; в существующем op они scalar параметры, returning None корректно относительно schema. Не путай градиент f(x) с loss, autograd chain passes grad_output. Для normalization RMSNorm gradient выведи через chain: r=√(mean x²+eps); y_i=x_i/r. dy_i/dx_j=δij/r−x_i x_j/(N r³). dL/dx_j=g_j/r−x_j Σg_i x_i/(N r³) (без weight; с weight заменить g на g*w).

## 3. Как custom operator работает
operator.cpp регистрирует schema и CPU implementation через TORCH_LIBRARY/IMPL. operator_cuda.cu содержит device kernel и CUDA dispatch, проверяет dtype/device/layout/empty. custom_op.py builds extension via torch utils, register_fake возвращает правильную metadata (без реального CUDA compute), setup_context хранит x и scalar params, backward применяет mask, opcheck проверяет contract/compilation integration. CPU/GPU tails and gradient compare torch.relu, non-default stream tests. Это реальная интеграция, но требует installed PyTorch+ninja+совместимого CUDA Toolkit и GPU. Не запускай custom_op на машине без CUDA, если не собрана отдельная CPU-only версия.

## 4. Training loop
tiny_train.py создаёт synthetic tokens, forward, cross entropy, zero_grad, backward, optimizer.step. Для batchB,T tokens и vocabV logits shape [B,T,V], loss может flatten B×T. Cross entropy требует правильных integer targets. Train/validation разделяй, eval() меняет dropout/etc, no_grad/inference_mode отключает autograd. Grad accumulation на нескольких microbatches масштабируется по loss, global batch=local×accumulation×DP world size. Mixed precision autocast выбирает dtype, dynamic loss scaling помогает FP16 underflow, BF16 часто не нужен scaler; FP32 optimizer state. AdamW decouples weight decay; not all params should decay. Если loss взорвался, проверь labels, learning rate, gradient norms, nan/inf, data normalization.

## 5. Production и собеседование
Минимизируй API surface, error checks, documented layout/strides, shape, dtype, negative dimensions, empty. Use opcheck для registration/fake/autograd, gradcheck numerical correctness, separate reference. Benchmark eager/torch.compile/custom same dtype and shape, isolate compile latency, warmup; graph breaks и dynamic shape guards. Не assume contiguity, либо support stride либо validate contract. PyTorch profiler traces CPU/CUDA; memory allocator reserved vs allocated; no accidental synchronization. Подготовь custom op как небольшую библиотеку, test wheels on supported platforms, no arbitrary version pin, real GPU CI optional.

## Лабораторная по математике

Выполни `python3 math_lab.py` из этой папки. Программа проверяет вычисления на CPU; она не измеряет CUDA. Предскажи ответ на бумаге до запуска, затем измени числа и добавь проверку.

[Исходник](math_lab.py)
