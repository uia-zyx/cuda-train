# Практикум урока 11

[← Теория](README.md)

## Материалы в папке
- [attention.py](attention.py)
- [custom_op.py](custom_op.py)
- [operator.cpp](operator.cpp)
- [operator_cuda.cu](operator_cuda.cu)
- [tiny_train.py](tiny_train.py)

## Шаги
1. Установи совместимый PyTorch; make run выполняет маленькое CPU-обучение. GPU команды — в теории.
2. Запусти attention и custom op, добавь тест backward, noncontiguous и другой stream.
3. Сверь forward/gradient с PyTorch и opcheck; тесты GPU только на реальном CUDA.

## Запуск
Из этой папки: `make run`. Для CUDA выбирай свой GPU/Toolkit; при необходимости `make run ARCH=80` (пример целевой архитектуры). Необязательные внешние зависимости и дополнительные команды перечислены в теории.

## Критерий перехода
- [ ] Могу объяснить пример без подсказки.
- [ ] Самостоятельно изменил код и проверил граничный случай.
- [ ] Сохранил вывод, ограничения и выводы.

[Шаблон измерений](../../projects/BENCHMARK.md)
