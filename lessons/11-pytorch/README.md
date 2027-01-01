# Урок 11 · PyTorch, custom operators и обучение

**Начни здесь:** [объяснение простыми словами](START_HERE.md). Не пропускай вводный этап.

[← LLM](../10-transformers/README.md) · [Triton →](../12-triton/README.md)


**Полный урок:** [подробное объяснение и математика](DEEP_DIVE.md) · [математический пример](math_lab.py) · [вопросы собеседования](QUESTIONS.md) · [ответы](ANSWERS.md).

[Наглядные схемы](VISUAL.md) · [Термины по-русски](TERMS.md) · [Подробный разбор исходников](CODE_GUIDE.md) · [Практика и самопроверка](PRACTICE.md) · [Общий маршрут](../../PLAN.md)

Команды в теории запускай из корня репозитория. Чтобы запускать только этот урок из его папки, используй `make run`.

Torch Tensor хранит dtype, device, shape, strides, storage. Dispatcher выбирает backend по device; PyTorch ops выполняются на current stream. Не предполагай default CUDA stream или GPU0. Для custom operator опиши schema, CPU/CUDA реализацию, корректную fake/meta форму и autograd, если нужен gradient. opcheck проверяет интеграцию, но не математическую корректность градиента: сравни с независимым эталоном. Если PyTorch built-ins достаточно, не делай extension ради галочки.

## Среда
- Отдельный venv. Найди совместимый CUDA wheel на [PyTorch Get Started](https://pytorch.org/get-started/locally/). Для custom CUDA extension Toolkit должен быть совместим с CUDA версией PyTorch; проверь `torch.version.cuda` и `nvcc --version`. Установи `ninja`. Не смешивай несовместимые версии Toolkit и wheel; для расширений сверяй требования установленного PyTorch и компилятора.
```bash
python lessons/11-pytorch/tiny_train.py --device cpu --steps 100
python lessons/11-pytorch/attention.py --device cuda --tokens 128
python lessons/11-pytorch/custom_op.py
```
[custom_op.py](custom_op.py) компилирует [CPU dispatcher](operator.cpp) и [CUDA kernel](operator_cuda.cu), тестирует tails, empty, CPU/GPU, gradient, fake, current stream. [tiny_train.py](tiny_train.py) маленький Transformer с реальным backward, synthetic data; не production LLM.

**Задачи:** реализуй custom RMSNorm с backward или документированным inference-only контрактом; проверить noncontiguous input (явно запретить или обработать). Сравни torch.compile, eager и custom при одинаковом shape. Добавь unit test на разные devices, пустые tensors и stream. 
**Gate:** можешь рассказать forward/backward, чем autograd отличен от обучения, и почему точные результаты важнее случайного speedup.

## Углубление

[Обучение и оптимизаторы](../../TRAINING.md)
