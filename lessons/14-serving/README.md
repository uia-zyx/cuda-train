# Урок 14 · LLM serving, очереди, безопасность

**Начни здесь:** [объяснение простыми словами](START_HERE.md). Не пропускай вводный этап.

[← Multi-GPU](../13-distributed/README.md) · [Capstone →](../15-capstone/README.md)


**Полный урок:** [подробное объяснение и математика](DEEP_DIVE.md) · [математический пример](math_lab.py) · [вопросы собеседования](QUESTIONS.md) · [ответы](ANSWERS.md).

[Наглядные схемы](VISUAL.md) · [Термины по-русски](TERMS.md) · [Подробный разбор исходников](CODE_GUIDE.md) · [Практика и самопроверка](PRACTICE.md) · [Общий маршрут](../../PLAN.md)

Команды в теории запускай из корня репозитория. Чтобы запускать только этот урок из его папки, используй `make run`.

Runtime LLM — не HTTP wrapper. Prefill/Decode имеют разные bottlenecks. Continuous batching каждый шаг допускает новые запросы вместо ожидания конца всего batch; paged KV allocator уменьшает внутреннюю/внешнюю фрагментацию и легко освобождает страницы. Планировщик должен защищать latency и memory: bounded admission, max tokens, cancel, queue deadline, max concurrency; не путай admitted/queued/active.
TTFT — время до первого текстового чанка (истинный token требует серверной телеметрии), TPOT межтокеновая задержка, throughput — выходные tokens/s за wall time, p95 — хвост. KV/weights/activations/allocator overhead учитывай отдельно. Quantization INT8/4-bit требует конкретного kernel и проверки качества. Не утверждай, что файл весов в 4 раза меньше означает 4× ускорение.

## Практика с открытой моделью
[Официальный vLLM OpenAI server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html), [SGLang](https://docs.sglang.ai/). Используй небольшой совместимый открытый checkpoint, проверь карточку/лицензию, например [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Модель скачивай только с разрешения владельца оборудования; нужны GPU, VRAM, диск. Пример команды для установленного совместимого vLLM:
```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000 --max-model-len 2048
python lessons/14-serving/benchmark.py --model Qwen/Qwen2.5-0.5B-Instruct --requests 8 --concurrency 1
python lessons/14-serving/benchmark.py --model Qwen/Qwen2.5-0.5B-Instruct --requests 32 --concurrency 8
```
[benchmark.py](benchmark.py) реальные SSE запросы, counts только из usage; если сервер не возвращает usage, throughput tokens/s=null. [scheduler.py](scheduler.py) модель очереди в тиках, не wall-clock. [paged_cache.py](../10-transformers/paged_cache.py) проверяемый CPU allocator.
**Задачи:** warm up, одинаковая модель/revision/prompt/token budget; 1,2,4,8,16 клиентов; фиксировать GPU peak VRAM, errors, TTFT,p95. Проверить отмену, overload, invalid inputs, аутентификацию и отсутствие логов приватных prompt. Gate: реальный benchmark + SLO, нет заявления о 32 активных, если сервер держит их в очереди.
