# 10 · PyTorch, custom operators и обучение
[← LLM](09-transformers.md) · [Triton →](11-triton.md)

Torch Tensor хранит dtype, device, shape, strides, storage. Dispatcher выбирает backend по device; PyTorch ops выполняются на current stream. Не предполагай default CUDA stream или GPU0. Для custom operator опиши schema, CPU/CUDA реализацию, корректную fake/meta форму и autograd, если нужен gradient. opcheck проверяет интеграцию, но не математическую корректность градиента: сравни с независимым эталоном. Если PyTorch built-ins достаточно, не делай extension ради галочки.

## Среда
- Отдельный venv. Найди совместимый CUDA wheel на [PyTorch Get Started](https://pytorch.org/get-started/locally/). Для custom CUDA extension Toolkit должен быть совместим с CUDA версией PyTorch; проверь `torch.version.cuda` и `nvcc --version`. Установи `ninja`. Не смешивай несовместимые версии Toolkit и wheel; для расширений сверяй требования установленного PyTorch и компилятора.
```bash
python examples/torch/tiny_train.py --device cpu --steps 100
python examples/torch/attention.py --device cuda --tokens 128
python examples/torch/custom_op.py
```
[custom_op.py](../examples/torch/custom_op.py) компилирует [CPU dispatcher](../examples/torch/operator.cpp) и [CUDA kernel](../examples/torch/operator_cuda.cu), тестирует tails, empty, CPU/GPU, gradient, fake, current stream. [tiny_train.py](../examples/torch/tiny_train.py) маленький Transformer с реальным backward, synthetic data; не production LLM.

**Задачи:** реализуй custom RMSNorm с backward или документированным inference-only контрактом; проверить noncontiguous input (явно запретить или обработать). Сравни torch.compile, eager и custom при одинаковом shape. Добавь unit test на разные devices, пустые tensors и stream. 
**Gate:** можешь рассказать forward/backward, чем autograd отличен от обучения, и почему точные результаты важнее случайного speedup.
