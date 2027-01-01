# Практикум урока 10

[← Теория](README.md)

## Материалы в папке
- [12_softmax.cu](12_softmax.cu)
- [13_rmsnorm.cu](13_rmsnorm.cu)
- [14_online_attention.cu](14_online_attention.cu)
- [paged_cache.py](paged_cache.py)

## Шаги
1. Запусти softmax, RMSNorm, online attention и paged_cache.
2. Добавь edge cases causal mask и KV-cache; вычисляй бюджет KV для разных контекстов.
3. Сравни online/materialized attention и проверь освобождение страниц; не скрывай memory error.

## Запуск
Из этой папки: `make run`. Для CUDA выбирай свой GPU/Toolkit; при необходимости `make run ARCH=80` (пример целевой архитектуры). Необязательные внешние зависимости и дополнительные команды перечислены в теории.

## Критерий перехода
- [ ] Могу объяснить пример без подсказки.
- [ ] Самостоятельно изменил код и проверил граничный случай.
- [ ] Сохранил вывод, ограничения и выводы.

[Шаблон измерений](../../projects/BENCHMARK.md)
