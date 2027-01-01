# Инженерная практика: читаем и диагностируем настоящий vLLM V1

14 уроков для тех, кто уже прошёл CUDA, устройство LLM и принципы PagedAttention, FlashAttention и continuous batching. Здесь не повторяем архитектуру llama.cpp: мы исследуем Python/CUDA-сервинг vLLM с позиции разработчика. Опорная версия — открытый upstream **vLLM v0.11.2, commit `275de34170654274616082721348b7edd9741d32`**, проверенный по официальному Git tag и исходным файлам. Именно этот релиз используется как отдельный серверный контейнер курса. Путь исходника означает путь внутри этого репозитория. Текущие версии 2026–2027 могут иметь другой scheduler, flags и backend; не смешивайте документацию `latest` с кодом прошлого релиза. Для всех чисел здесь, если отдельно не сказано иначе, используется учебная модель, а не измерения физической GPU. [engine_profiling_lab.py](lessons/14-serving/engine_profiling_lab.py) содержит безопасные локальные CPU-тесты логики, а не замену vLLM; реальные команды требуют совместимой GPU, официального окружения, локальной разрешённой модели и достаточной памяти.

## 01. Engine Core: физические границы процессов и один шаг исполнения

**Идея.** В V1 серверная работа не находится целиком в одном Python цикле. API frontend получает запрос и подготавливает вход; engine client передаёт структуру запроса; Engine Core выбирает работу для одного шага; model executor распределяет её по worker, которые запускают вычисление. Output processor преобразует новые token ids в пользовательский ответ на стороне frontend. Вариант процесса и число workers зависят от конфигурации, например MP (несколько процессов), TP (несколько GPU), DP; это не автоматическое правило «один HTTP = один GPU процесс».

Изучите исходники:

| Путь в v0.11.2 | Символ / роль |
|---|---|
| [`vllm/v1/engine/async_llm.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/async_llm.py) | `AsyncLLM.add_request`, `generate`, `_run_output_handler` связывают входы, Core и выдачу результатов. |
| [`vllm/v1/engine/core_client.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/core_client.py) | `EngineCoreClient` и варианты клиента, `add_request_async`, `abort_requests_async`, обмен между частями. |
| [`vllm/v1/engine/core.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/core.py) | `EngineCore.step`, `step_with_batch_queue` — планирование и исполнение. |
| [`vllm/v1/core/sched/scheduler.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/sched/scheduler.py) | `Scheduler.schedule`, `update_from_output`, `finish_requests`. |
| [`vllm/v1/worker/gpu_model_runner.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py) | `GPUModelRunner.execute_model`, `_prepare_inputs`, `_sample`. |

Упрощённая схема `EngineCore.step` в закреплённом исходнике: `schedule()` → `model_executor.execute_model(..., non_block=True)` → получить grammar bitmask → дождаться future → при необходимости `sample_tokens` → `scheduler.update_from_output()`. Это не означает, что весь GPU execution асинхронно перекрывается: время зависит от ожидания future. Вариант `step_with_batch_queue` следует читать отдельно, а не считать тем же синхронным циклом. Важный инженерный приём: вместо добавления print в каждую операцию отмечаем этапы, количество задач и token counts; не пишем приватный prompt, токены пользователя и ключи в лог.

Учебный пример: за один шаг scheduler потратил 0.4 ms, модель 8 ms, sampler 0.6 ms, упаковка результатов 1 ms при последовательной схеме — всего 10 ms. Если модель выдаёт несколько токенов по разным последовательностям, 10 ms не означает скорость всей GPU 100 tok/s: при 16 выпущенных токенах за шаг условный aggregate 1600 tok/s, а один клиент на one-token-decode получает примерно 100 tok/s без остальных задержек. Эти величины надо различать.

**Практика:** в отдельном каталоге `git clone --depth 1 --branch v0.11.2 https://github.com/vllm-project/vllm.git` и `git rev-parse HEAD`; затем `git grep -n 'def step\|def schedule\|def execute_model' -- vllm/v1/engine vllm/v1/core/sched vllm/v1/worker`. Сначала нарисуйте сами путь данных: где tokenization, где управление KV, где вычисление, где detokenization. Не переносите свои догадки между V0 и V1.

Источник: [официальная Architecture Overview v0.11.2](https://docs.vllm.ai/en/v0.11.2/design/arch_overview/) и указанные выше файлы.

**Вопрос:** Почему время одного `EngineCore.step` нельзя прямо выдать за время ответа единственного пользователя?
**Ответ:** Один шаг может обслуживать много последовательностей и токенов; пользователь также ждёт API, очередь, другие шаги, sampling и streaming. Нужно отдельно считать client latency и aggregate throughput.

## 02. Tokenizer и request preprocessing: почему одинаковый текст не всегда один вход

**Идея.** OpenAI-compatible endpoint принимает сообщения, не просто массив чисел. Chat template (шаблон диалога) превращает роли и содержание в представление модели, добавляет специальные токены и при необходимости маркер начала генерации. Tokenizer кодирует его в token ids. Текст «GPU» может иметь разное число токенов у разных моделей. Длина в символах, байтах UTF-8 и токенах — три разных понятия. Если вход организации уже представлен token ids, другой tokenizer/template не должен незаметно повторно кодировать его.

Проверьте [`OpenAIServingChat.create_chat_completion`, `chat_completion_stream_generator`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/entrypoints/openai/serving_chat.py), [`OpenAIServing._preprocess_chat`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/entrypoints/openai/serving_engine.py) и [`Processor.process_inputs`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/processor.py). Первый разбирает запрос и передаёт подготовленные входы, preprocessing применяет соответствующие шаблоны, processor строит EngineCoreRequest с input data/параметрами. На frontend также проверяются ограничения модели, допустимость sampling/pooling/multimodal конфигурации. Не меняйте произвольные token ids, чтобы заставить неподдерживаемый запрос «поместиться».

Пример: модель имеет `max_model_len=4096`. Текст после template уже 4000 токенов; если клиент хочет 256 новых токенов, всего 4256 >4096, места 96. Если это текст с 3500 символов, мы не знаем длину в токенах заранее. Если API по своей политике отказывает или корректирует допустимый output budget, это должно быть явно отражено в ответе/параметрах, не обрезать пользовательский текст скрытно.

```python
import hashlib, json
# Это искусственные token ids, не настоящий tokenizer!
def cache_fingerprint(token_ids, revision, template_id):
    obj = [revision, template_id, token_ids]
    return hashlib.sha256(json.dumps(obj, separators=(',',':')).encode()).hexdigest()
assert cache_fingerprint([10,11], 'r1', 'chat-a') != cache_fingerprint([10,11], 'r1', 'chat-b')
assert 4096 - 4000 == 96
```

В production фиксируйте tokenizer revision и hash template; сравнивайте фактические token ids, а не только внешний вид ответа. Если разные templates дают разные token sequences, prefix cache/quality comparison не обязаны совпадать. Не отладочный hash выше выдаётся за настоящий vLLM key — это teaching model. Для реальной модели с локальным каталогом tokenizer повторите `AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)`, `apply_chat_template(messages, tokenize=True, add_generation_prompt=True)` при наличии template; не загружайте произвольный удалённый исполняемый код. Проверьте TTFT на одном и том же списке token ids и отдельно overhead текстового frontend, тогда можно различить tokenizer bottleneck и GPU prefill.

**Вопрос:** Почему при смене chat template надо перепроверять length limit и prefix cache, даже если пользователь отправил те же слова?
**Ответ:** Шаблон меняет специальные маркеры и token ids; длина и состояние, из которого модель считает KV, могут отличаться.

## 03. Жизненный цикл запроса: отмена, preemption, дублирующий id, EOS

**Идея.** В реальном engine нужен статус заявки. В [`vllm/v1/request.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/request.py) класс `RequestStatus` включает `WAITING`, `WAITING_FOR_FSM`, `WAITING_FOR_REMOTE_KVS`, `RUNNING`, `PREEMPTED`, `FINISHED_STOPPED`, `FINISHED_LENGTH_CAPPED`, `FINISHED_ABORTED`, `FINISHED_IGNORED`. FSM (finite-state machine, конечный автомат) относится, например, к ограничениям структурированного вывода, remote KV — к передаче KV. В этой версии `RequestStatus.is_finished` сравнивает порядок enum с `PREEMPTED`; preemption не финальный статус. Не забудьте, что frontend и Core живут по разным стадиям, transport может доставить событие позднее.

```text
waiting -> running -> finished (stop / length / aborted ...)
              |             ^
              +- preempted -| (возобновление потом; не готовый ответ)
```

Для `stop`/EOS (end-of-sequence) выдача следующего токена останавливается по модели и параметрам. При заданном stop-string detokenization также влияет на то, какие символы попадут наружу: часть специального маркера не следует показать, если он завершает stream. Отмена HTTP клиента не должна означать вечное сохранение выделенных KV slots; `AsyncLLM.abort`, `OutputProcessor.abort_requests`, `EngineCore.abort_requests` и `Scheduler.finish_requests` — ключевые исходники, которые надо проследить. Внешний уникальный request id нужен для корреляции событий; не переиспользуйте его в ещё активной заявке. При ошибке одного запроса нельзя перепутать output другой заявки.

Учебный сценарий: два запроса A и B. A имеет четыре страницы, B три. Пользователь A оборвал streaming после второго токена. Система отправляет abort A, помечает заявку завершённой, а при корректно согласованном освобождении ссылки A снимаются. Если две страницы A были общими с B, B продолжает их использовать. Освобождение физической страницы до окончания работающей CUDA операции недопустимо; ответственность за корректный порядок лежит на реализации scheduler/executor/allocator. В учебной CPU модели с refcount следите за тем, чтобы `cancel(A)` повторно ничего не уменьшал и старое событие A не могло стать состоянием нового запроса с таким же внешним id.

**Практика.** Отправьте локальному серверу небольшой streaming запрос с уникальным id, отмените его на клиенте, затем запросите новый. Соберите логи по id и сравните `num_requests_running/waiting`, memory cache usage и reason завершения. Не делайте вывод, что клиентский socket close гарантирует немедленный GPU stop: возможна уже выданная итерация. При отказах проверьте отсутствие зависших задач и течи KV, а не только HTTP response. См. [`AsyncLLM`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/async_llm.py), [`OutputProcessor`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/output_processor.py), [`Scheduler`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/sched/scheduler.py).

**Вопрос:** Является ли `PREEMPTED` конечным состоянием, которое надо вернуть клиенту как готовый ответ?
**Ответ:** Нет. Это приостановленная заявка, которая может возобновиться; установленный terminal статус отличается, а GPU память и счётчики должны иметь согласованный lifecycle.

## 04. Реальный KV cache manager: резервирование, refcount, free queue

**Идея.** PagedAttention уже изучали; теперь читаем управление памятью в vLLM. [`KVCacheManager.allocate_slots`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/kv_cache_manager.py) получает `num_new_tokens`, `num_new_computed_tokens`, возможные блоки найденного префикса, `num_lookahead_tokens` и другие параметры. Сначала уведомляет coordinator об устаревших/пропускаемых блоках, например вне sliding window, рассчитывает `num_tokens_need_slot = min(num_computed_tokens + num_new_tokens + num_lookahead_tokens, max_model_len)` (включая новые computed tokens), спрашивает нужное число страниц и возвращает `None`, если их больше доступных free blocks. Это важная граница между «в очереди есть токены» и «есть физическая KV память для исполнения».

[`BlockPool.get_new_blocks`, `touch`, `free_blocks`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/block_pool.py): при повторном обращении общий immutable block увеличивает refcount и, если раньше был свободным evictable кандидатом, удаляется из free queue. При освобождении ссылок блок с refcount=0 снова может быть доступен. Свободный cache block часто ещё содержит вычисленный prefix KV, поэтому free не равно zero-filled. Реализация содержит sentinel/null block и KV groups; для простой модели исключим специальные блоки. `allocate_slots` учитывает lookahead (будущие speculative slots), а не только видимые токены. В модели с attention groups или hybrid state фактическая память рассчитывается по спецификации каждой группы, а не универсальной формулой для одинаковых слоёв.

```python
from math import ceil
block_size=16
computed_tokens=48
new_tokens=5
lookahead=4
existing=3
need=ceil((computed_tokens+new_tokens+lookahead)/block_size)-existing
assert need==1
```

Память существует в предвыделенном GPU pool, иначе в момент каждого прироста контекста пришлось бы выделять новый тензор через CUDA allocator. Отсюда `nvidia-smi` после уменьшения числа клиентов может почти не меняться; внутри pool просто стало больше свободных blocks. Когда заканчиваются блоки, причиной не всегда является обычная `cudaMalloc` OOM. Изучите [`KVCacheManager.get_computed_blocks`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/kv_cache_manager.py) и ключи hashed prefixes, а также реальное значение `num_free_blocks`. В лаборатории выполняем раздельные сценарии pure allocations, общий prefix, освобождение и невозможность резервирования (должно отклоняться без частичного изменения). На реальной машине измерьте cache utilization, `num_preemptions`, а не только VRAM process.

**Вопрос:** Почему KV-кэш может быть исчерпан, хотя `nvidia-smi` не показывает внезапного роста выделенной памяти?
**Ответ:** KV pool предвыделен. Заполнение внутренних блоков и свободные ссылки меняются без обязательного роста общей CUDA allocation; scheduler может исчерпать доступные pages внутри pool.

## 05. Scheduler V1 по исходнику: token budget и учёт computed tokens

**Идея.** В v0.11.2 комментарий в `Scheduler.schedule` прямо объясняет: scheduler не обязательно имеет отдельные фазы с двумя независимыми очередями «prefill/decode». Для каждого `Request` есть число `num_computed_tokens` и объём требуемых `num_tokens_with_spec` (prompt + output + speculative ids). Алгоритм выдаёт работу, чтобы вычисленные токены догоняли нужные. Это позволяет одним механизмом учитывать chunked prefill, speculative validation, cached prefix и другие режимы. Начальный `token_budget = self.max_num_scheduled_tokens`; затем учитывать encoder budget, длину модели, KV slots и policy ожидания. Точный код — [`vllm/v1/core/sched/scheduler.py`, `schedule`, около строки 189](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/sched/scheduler.py). Если KV allocation не проходит, scheduler может вытеснить одного running request, освободить его cache, пометить `PREEMPTED`, сбросить computed tokens и вернуть его в waiting; реальные особенности policy требуют чтения конкретной ветви. Это не означает потерю пользовательского prompt/output ids.

Учебный шаг без speculative, cache hits и encoder: budget 12. У A готовы 1000 токенов и нужно ещё 1; у B готово 100 и нужно 20; у C готово 0 и нужно 200. Если A, B выбраны последовательно, scheduler выдаёт A 1 и B 11; C оставит на следующий шаг. Бюджет 12 не равен 12 запросам. Результат model executor может содержать новые токены, остановки, rejected specs; `update_from_output` обновляет request states, а не просто уменьшает изначальный input length. При structured grammar ограничения применяются при sampling, недопустимый token не должен попасть в результат. При повторном запросе актуальный state вычисляется из принятых tokens, а не из числа когда-то предложенных speculative candidates.

```python
budget=12
assigned=[]
for want in [1,20,200]:
    n=min(budget,want)
    assigned.append(n)
    budget-=n
assert assigned==[1,11,0]
```

**Практика:** разберите код `schedule` и `update_from_output`: пометьте строки, где определяется new tokens, сокращается budget, резервируются blocks, вытесняется состояние, возобновляется waiting и обновляется результат. Постройте таблицу на три шага из lab с `computed/want/allocated/free`. На настоящем engine зафиксируйте `--max-num-batched-tokens` и меняйте `--max-num-seqs` отдельно; считайте очередь и median/p95 TTFT/ITL, а не только число активных заявок. Сравнение policy с реальным vLLM требует включить ограничения длины, encoder budget и KV groups — учебный loop ниже их не реализует. Источник: [Optimization 0.11.2](https://docs.vllm.ai/en/v0.11.2/configuration/optimization/) и pinned scheduler.

**Вопрос:** Почему `max_num_batched_tokens=512` не означает максимум 512 одновременно выполняемых HTTP запросов?
**Ответ:** Это бюджет токенов итерации планировщика, где запрос может требовать несколько токенов или ждать KV/слот; ограничения последовательностей, очереди и длины отдельны.

## 06. Из scheduler output в GPU: block table, slot mapping, query offsets

**Идея.** Даже хорошо спланированные задачи должны попасть в память правильными адресами. [`GPUModelRunner._prepare_inputs`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py) строит flattened inputs (линейный пакет токенов разной длины), получает число `num_scheduled_tokens` по запросам, позиции, таблицы блоков и `query_start_loc`. Затем `BlockTable.compute_slot_mapping`, `commit_slot_mapping` из [`vllm/v1/worker/block_table.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/block_table.py) передают metadata на GPU. Для простой конфигурации без decode context parallel (DCP) slot=`block_numbers*block_size+position % block_size`, а логический индекс блока зависит от `request_index` и `position//block_size`. Это не адрес байта в CUDA памяти: kernel интерпретирует слот согласно layout K/V, layer, dtype и модели.

Например B=4, у A block table `[9,2]`, позиции `[3,4,5]`: slot `9*4+3=39`, `2*4+0=8`, `2*4+1=9`. B занимает другой запрос со своей block table `[5]`, позиция 2 ⇒ slot22. При новых токенах A=3, B=1 flatten даёт offsets `[0,3,4]`, query A занимает indices 0..2, B index3. Если случайно взять последний slot предыдущего batch или посчитать позицию на основании общего flattened index, можно испортить чужой KV. В DCP ветви этой версии есть отдельная виртуальная страница, rank mask и sentinel `-1` для токенов вне локальной GPU, нельзя использовать приведённую простую формулу во всех случаях.

```python
from itertools import accumulate
page=4
blocks=[9,2]
assert [blocks[p//page]*page+p%page for p in (3,4,5)] == [39,8,9]
assert list(accumulate([0,3,1])) == [0,3,4]
```

**Практика:** перед отправкой на CUDA логируйте только учебные synthetic block ids и counts, не настоящий KV/token values пользователя. Сравните reference mapping по каждой позиции, включая границу блока, пустой tail, padding slot, удаление запроса из середины batch и повторное добавление. Нельзя просто удалить строку block table, не обновив request indices и query offsets. На реальном engine ищите вызовы `block_table.append_row/commit_block_table/compute_slot_mapping` и attention metadata builder. Изменение slot mapping требует строгого CPU vs GPU oracle и проверки DCP/multi-KV groups отдельно.

**Вопрос:** Почему позиция token в flattened batch не может напрямую использоваться как позиция в последовательности для вычисления KV slot?
**Ответ:** У запросов разные прошлые длины, собственные таблицы блоков и offsets. Flattened index определяет упаковку пакета, а slot зависит от позиции в конкретном запросе и его physical block mapping.

## 07. Sampler и logprobs: исходные logits, обработанное распределение и reproducibility

**Идея.** Logit — ненормализованное число, отражающее предпочтение токена моделью. В [`vllm/v1/sample/sampler.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/sample/sampler.py) `Sampler.forward` превращает logits в FP32, применяет logits processors, выбирает токен, форматирует sampled token ids и logprobs. Точная последовательность зависит от `logprobs_mode`. Комментарий этого релиза подчёркивает: `raw_logprobs` берутся из исходных logits **до** penalty и temperature, в отличие от обработанного distribution. `raw_logits` — отдельный mode, processed modes тоже существуют. Не сравнивайте между экспериментами разные режимы, когда оцениваете NLL (negative log likelihood) или perplexity.

Для исходных logits `[2,1,0]`, softmax равен примерно `[0.6652,0.2447,0.0900]`. При T=0.5 делим logits на T: `[4,2,0]`, распределение `[0.8668,0.1173,0.0159]`. Greedy (temperature 0, выбираем argmax) в данном примере всегда token0, но вероятность до и после temperature отличается. Top-k ограничивает допустимые токены k наибольшими; top-p (nucleus) оставляет минимальный отсортированный набор, набравший заданную массу, потом распределение перенормируется. Top-p boundary зависит от implementation, равенства и округления; не выдавайте учебный Python фильтр за битово идентичный GPU kernel. Penalties, logit biases, grammar могут изменить argmax. Top-k logprobs возвращаемых вариантов и реально выбранный token — не обязательно один и тот же набор; vLLM отдельно собирает sampled token id/rank.

```python
from math import exp

def softmax(xs):
    e=[exp(x-max(xs)) for x in xs]
    return [v/sum(e) for v in e]
a,b=softmax([2,1,0]),softmax([4,2,0])
assert abs(a[0]-0.6652409558)<1e-8 and b[0]>a[0]
```

**Reproducibility (воспроизводимость).** Фиксированный seed не гарантирует одинаковый output под другим GPU/backend/параллельностью. Возможен другой порядок суммирования или вызовов RNG, небольшие различия около границы argmax/top-p. Сравнивайте greedy на контрольных входах и распределение sampling на достаточном числе повторов; тестируйте logprobs, NaN/Inf, invalid masks, EOS и token count. При `num_logprobs=-1` может возвращаться полный словарь, а это существенно больше выходных данных; не включайте без необходимости в нагрузке. Реальные logits и пользовательский prompt могут быть чувствительны — используйте разрешённый синтетический корпус. [vLLM 0.11.2 Reproducibility](https://docs.vllm.ai/en/v0.11.2/usage/reproducibility/) задаёт ограничения версии; никаких обещаний абсолютной детерминированности online serving на разных GPU.

**Вопрос:** Почему `raw_logprobs` при T=0.5 нельзя интерпретировать как вероятности после temperature scaling?
**Ответ:** В v0.11.2 raw mode берёт исходные logits до penalties и scaling; распределения отличаются. Для сравнения нужно фиксировать режим получения logprobs.

## 08. CUDAGraph dispatcher: shape buckets и цена padding в реальном runner

**Идея.** vLLM не может захватить один граф, подходящий любой динамической комбинации input. У него есть набор ключей для разных форм. [`CudagraphDispatcher.initialize_cudagraph_keys`, `dispatch`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/cudagraph_dispatcher.py) строит поддерживаемые ключи после инициализации attention backend; `dispatch` рассматривает FULL для точного или более общего ключа, PIECEWISE для поддерживаемого non-uniform batch, иначе NONE. При cascade attention в этом коде пропускается проверка FULL. LoRA (адаптеры) также может влиять на специализацию ключей. Это не просто `if cuda_available: use_graph`.

В [`GPUModelRunner`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py) поиск `pad_for_cudagraph`, `cudagraph_capture_sizes`, `BatchDescriptor` показывает выбор padded size и атрибутов формы. Учебная capture сетка `[8,16,32,64]`: запрос scheduler на 17 токенов получает размер 32, 15 slots padding; доля полезных `17/32=53.125%`. При 31 токене padding лишь один. Если 200 токенов и максимальный bucket=64, учебный dispatcher выбирает fallback, а не обрезает вход. Это упрощённое отображение размер→bucket: реальные ключи vLLM учитывают состав batch, attention support и конфигурацию. Реализация должна гарантировать, что padded tokens не становятся валидными outputs, не пишут в чужие KV slots и не нарушают sampler; проверьте sentinel/metadata конкретного backend.

```python
from bisect import bisect_left
sizes=[8,16,32,64]
i=bisect_left(sizes,17)
assert sizes[i]==32 and (sizes[i]-17)==15
assert bisect_left(sizes,200)==len(sizes)
```

**Практика:** для одинакового candidate и baseline протестируйте формы до/на/после границ capture sizes. Зафиксируйте startup time и peak VRAM при захвате; в отдельном эксперименте `--compilation-config '{"cudagraph_mode":"NONE"}'` против установленного графового режима. По логам effective config и Nsight timeline выясните, где граф действительно replay, а где fallback. `--enforce-eager` отключает иные механизмы тоже, поэтому его сравнение не всегда изолирует только graph dispatch. Проверка: shape с другим LoRA adapter/mixed attention не выбирает несовместимый граф, отменённый запрос не оставляет объект metadata, у нового batch все positions и masks согласованы. См. [официальный CUDA Graphs design v0.11.2](https://docs.vllm.ai/en/v0.11.2/design/cuda_graphs/).

**Вопрос:** Почему более крупный набор CUDA graph buckets может снизить padding, но повысить расход VRAM и startup latency?
**Ответ:** Нужно захватить и хранить больше вариантов графов и буферов; меньше padding не означает бесплатная специализация.

## 09. Attention backend dispatch: от configuration к FLASH_ATTN или TRITON_ATTN

**Идея.** В реальном vLLM выбор attention backend зависит от условий: dtype, размер головы, KV dtype/layout, тип внимание (decoder/encoder), MLA, sink, sparse, CC устройства и доступность импорта. [`vllm/attention/selector.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/attention/selector.py) разрешает explicit implementation (включая конфигурационный путь/переменную окружения `VLLM_ATTENTION_BACKEND`), затем обращается к платформе. [`CudaPlatform.get_attn_backend_cls` и `get_valid_backends`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/platforms/cuda.py) проверяют кандидатов. В **v0.11.2** рукописный forced backend, который не валидируется или не импортируется, может завершиться `ValueError` с объяснением — нельзя считать, что принудительная несовместимая настройка автоматически отступит на любую CPU реализацию. Без принудительного выбора backend ищется из валидных кандидатов. На текущей платформе список предпочтений отличается по device capability и MLA/sparse; не обещайте, что один `VLLM_ATTENTION_BACKEND` всегда выбирается автоматически на всех NVIDIA.

Реализации [`FlashAttentionBackend`, `FlashAttentionMetadataBuilder`, `FlashAttentionImpl.forward`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flash_attn.py), [`TritonAttentionBackend`, `TritonAttentionMetadataBuilder`, `TritonAttentionImpl.forward`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/triton_attn.py) отвечают за контракты поддерживаемых конфигураций и runtime вычисление. Для маленького тестового backend математика одинаковая, но различные поддерживаемые masks/shapes и порядок операций влияют на погрешность и производительность. Один и тот же бренд flash может иметь разный kernel под SM86 и SM90; а слово Triton означает язык/компилятор kernels, не гарантию преимуществ по GPU времени и не наличие support любых features.

Пример: учебный selector имеет три кандидата, один не поддерживает head_dim, второй не импортируется, третий подходит. При auto выбирается третий; при forced первом надо получить явную ошибку, а не выдавать лог «используется первый» и реально исполнять третий без отметки. В lab имитируем такой контракт и тестируем оба случая. GPU реализация в pinned source содержит реальные причины невозможности выбора, используйте их в диагностике, не вырезая проверки ради поддержки «любой GPU».

**Практика:** baseline без forced variables; посмотрите startup log фактически выбранного backend и реальные kernels через Nsight. Затем, только если поддерживаемо конфигурацией:

```bash
# LOCAL_MODEL — известный совместимый локальный checkpoint, не произвольный код.
VLLM_ATTENTION_BACKEND=TRITON_ATTN vllm serve "$LOCAL_MODEL" --host 127.0.0.1 --port 8000
```

После теста `unset VLLM_ATTENTION_BACKEND` в используемой оболочке, не оставляйте force глобальным. При старте ошибка validation — информативный результат, не регрессию скорости. Сравнить TTFT/ITL на одинаковых входах, output correctness, peak VRAM, long-context. Источники: pinned source выше и [CUDA Graphs support constraints v0.11.2](https://docs.vllm.ai/en/v0.11.2/design/cuda_graphs/).

**Вопрос:** В чём разница между автоматическим выбором и несовместимым явно заданным attention backend в этой версии?
**Ответ:** Auto рассматривает доступные валидные реализации, а явно заданный вариант проходит проверку и может дать `ValueError` с invalid reasons, не обещая незаметный fallback.

## 10. Linear quantization dispatch: от checkpoint dtype к реальному GEMM

**Идея.** Dtype checkpoint, dtype KV и dtype арифметики GEMM — независимые признаки. Проследите [`Fp8Config`, `Fp8LinearMethod.create_weights`, `process_weights_after_loading`, `apply`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/quantization/fp8.py). В этой версии есть отдельные варианты для block quantization, Marlin и других FP8 paths; в `apply` особая ветвь batch-invariant может деквантовать некоторые per-tensor/channel веса до BF16 и исполнять GEMM, а block quant проходит собственный путь. В коде `self.use_marlin`, `self.block_quant` и capability/options направляют вес в конкретную реализацию. Это гораздо точнее заявления «загружена FP8 модель — значит вся GPU работает FP8». Важно проверять **фактический** kernel и профиль именно обслуживаемой формы.

Например, W8A8 — 8-bit storage для весов/активаций с соответствующим kernel; weight-only FP8 W8A16 может использовать иной путь, а BF16 fallback требует дополнительных conversion/temporary bytes. Пусть в учебном слое 1 млн 8-bit весов — около 1 MB без масштаба. При деквантации в отдельный BF16 buffer появится около 2 MB; если оба буфера живы во время вызова, пиковый объём около 3 MB плюс workspace. Это модель, не объём vLLM конкретного layer; оптимизированное fused kernel может не материализовать тот же буфер. Чтобы определить, почему упала скорость, посмотрите по trace: какие kernels преобразуют dtype, запускается ли GEMM/Marlin/CUTLASS, где создаются дополнительные тензоры, и как меняется память при shape M=1 vs M=128.

**Практика:** официальный [support table v0.11.2](https://docs.vllm.ai/en/v0.11.2/features/quantization/) различает FP8 W8A8 (не Ampere) и Marlin для FP8 в поддерживаемых режимах. Для A40 SM8.6 не обещайте нативную FP8 Tensor Core арифметику, для RTX4060/Ada и H100/Hopper проверяйте аппаратные возможности, checkpoint metadata, dtype/CC, kernel path. Flash Attention ядро может быть одной технологией, linear layer — другой, например FlashInfer или CUTLASS. При улучшении GEMM проверьте не только shape/scale, но также преобразования transposition, group sizes, padding и память после `process_weights_after_loading`. Сравним с BF16/reference checkpoint на одинаковых задачах, не меняя tokenizer и sampling. Если на иной аппаратуре ускорение не доказано — оставьте поддерживаемый fallback с логом/статусом. Источники: pinned fp8 layer выше, [NVIDIA cuBLAS 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html), [vLLM Quantization docs](https://docs.vllm.ai/en/v0.11.2/features/quantization/).

**Вопрос:** Почему `fp8` checkpoint может привести к BF16 операциям и увеличенной peak VRAM?
**Ответ:** Выбор kernel зависит от формата scales, CC, режима и формы, возможна деквантация в дополнительный BF16 буфер или иной fallback. Битность хранения не доказывает арифметику каждой операции.

## 11. Tracing запроса: коррелируем frontend, scheduler и GPU timeline

**Идея.** Чтобы найти задержку, нужна общая точка времени и correlation ID, а не только красивый progress bar. На frontend отмечаем receipt, конец preprocessing, очередь; в Core — первый schedule, модельную итерацию, output; в client — начало отправки, первый выходной фрагмент, последний фрагмент. Разные процессы на одной машине и разных узлах могут иметь разные источники времени; не вычитайте несопоставимые monotonic timestamps с разных hosts. Для межузлового trace используйте согласованный distributed tracing/отметки и локальные durations, для повторяемого измерения клиентской latency — monotonic local clock (`time.perf_counter`).

Учебный согласованный локальный timeline (ms): запрос пришёл 0, tokenization закончена в 4, первый schedule в 12, model prefill завершён в 34, sampler в 36, клиент получил непустой токен в 40. TTFT клиентский 40, queue после токенизации 8, prefill 22, sampling 2, передача/выдача 4, preprocessing 4. Сумма 4+8+22+2+4=40 ms. Если kernel timings только 22 ms, оставшиеся 18 ms — реальные этапы, не «ошибка CUDA». В pinned engine `IterationStats`, `RequestStateStats` и экспортер логов/метрик [`vllm/v1/metrics/stats.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/metrics/stats.py), [`loggers.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/metrics/loggers.py) агрегируют события requests/iteration. Там же `vllm:time_to_first_token_seconds`, `vllm:request_queue_time_seconds`, `vllm:inter_token_latency_seconds`, `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`. Смотрите реальные имена в `/metrics`, версии могут изменить состав, тип и labels метрик.

**Практика:** узкая локальная среда, переключатель профилирования в [`gpu_worker.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_worker.py), `AsyncLLM.start_profile/stop_profile` и служебные endpoints [`api_server.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/entrypoints/openai/api_server.py). В 0.11.2 профилировщик torch можно активировать переменной `VLLM_TORCH_PROFILER_DIR`, затем локальными запросами к `/start_profile` и `/stop_profile`, если endpoint зарегистрирован совместимым server config и доступен. `--profile` у bench также обращается к профилирующим endpoints для поддерживаемого backend. Не выставляйте такие endpoints на публичный интерфейс; profiles/trace могут содержать пути, память, debug metadata. Подготовьте пустой каталог с разумным ограничением диска:

```bash
mkdir -p engine-traces
VLLM_TORCH_PROFILER_DIR="$PWD/engine-traces" vllm serve "$LOCAL_MODEL" --host 127.0.0.1 --port 8000
# отдельный терминал после readiness
curl -f -X POST http://127.0.0.1:8000/start_profile
# выполните 1–3 коротких тестовых запроса без персональных данных
curl -f -X POST http://127.0.0.1:8000/stop_profile
```

Смотрите worker process trace: CPU gaps, H2D, attention/GEMM/sampler. Под профилировщиком latency выше и может измениться расписание, для окончательного benchmark отключите profiling. Если этот сервер не поддерживает profile API, не ломайте endpoint: используйте Nsight Systems на отдельном тестовом процессе и подтвердите tracing capabilities. Не логируйте полные токены реальных клиентов ради correlation; используйте request metadata, количество токенов и durations. Источник: [vLLM 0.11.2 metrics design](https://docs.vllm.ai/en/v0.11.2/design/metrics/).

**Вопрос:** Если prefill kernel в профиле 22 ms, а TTFT клиента 40 ms, обязательно ли 18 ms связаны с медленной GPU?
**Ответ:** Нет. Это может быть frontend, очередь, другие CPU/GPU стадии и транспорт; их нужно разделить согласованными метками времени и профилем.

## 12. Настоящий нагрузочный тест: vllm bench serve, TTFT, ITL/TBT и coordinated omission

**Идея.** Closed-loop нагрузка (закрытая) посылает следующий запрос после завершения предыдущего, постоянно ограничивая concurrency. При перегрузке она автоматически снижает arrival rate, может скрывать очередь. Open-loop (открытая) моделирует внешний arrival rate; запросы приходят независимо от завершения предыдущих. Если сервер или клиент имеют предельную вместимость, очередь и delayed launch должны быть отражены в измерениях. Coordinated omission (пропуск во время перегрузки) возникает, когда тест не создаёт запросы в интервалы, где реальный поток продолжал бы их создавать. В [`vllm/benchmarks/serve.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/benchmarks/serve.py), `get_request`, `calculate_metrics`, `--request-rate`, `--max-concurrency`, есть реальная разница: rate контролирует приход, max concurrency ограничивает одновременные отправляемые запросы, поэтому достигнутый rate может стать меньше заданного. Для latency клиентов фиксируйте плановое и фактическое время отправки, ошибки и число запросов, не просто elapsed tool.

TTFT — время до первого непустого результата. ITL (inter-token latency), иногда называемая time-between-tokens/TBT, строго измерять легче внутри движка. SSE (streaming chunk) может содержать несколько output tokens, и интервал событий не гарантирует интервал каждого токена. В `endpoint_request_func.py` клиенты streaming измеряют времена фрагментов, а `calculate_metrics` специально рассчитывает TPOT по конечной latency и фактическому output token count, не просто по длине ITL массива. TPOT `(latency−ttft)/(output_tokens−1)`, если tokens>1; в benchmark v0.11.2 однотокенные запросы имеют специальное обращение. Внутренние server ITL counters и клиентский ITL proxy не всегда одно и то же. Токенизацию output для метрической оценки следует сверить с tokenizer сервера или server usage.

**Числовой пример:** отправили запрос в 0 ms, непустые фрагменты пришли в 50, 90, 150 ms, последний response latency=150 ms. SSE transport отдал 5 токенов всего. TTFT=50 ms, event intervals=40 и 60 ms, TPOT=(150−50)/(5−1)=25 ms, но нельзя восстановить точные интервалы каждого токена из двух событий. При 10 успешных и 2 timeout из 12 доля ошибок 16.7%; отчёт только по 10 успешным скрывает важную часть нагрузки. Percentile следует считать на наборах raw samples, а не на усреднённых p95 нескольких прогонов.

**Практика:** локально запущенный vLLM 0.11.2, совместимая модель зарегистрирована под `--served-model-name lab`, tokenizer доступен локально. Параметры закреплённой версии проверены по официальному `--help`/source; при другом релизе уточняйте. Random dataset — синтетические токены, полезен для фиксированных длин, но не оценивает качество диалога. Команда:

```bash
mkdir -p engine-runs
vllm bench serve --backend vllm --base-url http://127.0.0.1:8000 \
  --model lab --tokenizer "$LOCAL_MODEL" --dataset-name random \
  --random-input-len 128 --random-output-len 32 --num-prompts 100 \
  --request-rate 2 --max-concurrency 8 --seed 42 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 --goodput ttft:2000 tpot:100 \
  --save-result --result-dir engine-runs --result-filename baseline.json
```

`goodput` пороги в миллисекундах, 2 s TTFT и 100ms TPOT — условные учебные цели, не обещания. 100 prompts дают ограниченную оценку p99; длительный тест должен породить достаточно samples. В random input/output lengths действительны для соответствующего dataset; фактическое число токенов проверяется JSON. Прогрев отдельно (маленький тест до измерения), затем rate 1/2/4/8 и concurrency отдельно. Сохраните actual completed/errors, executed tokens, configuration, percentiles и traces; повторите несколько прогонов. Не перегружайте внешнее/общедоступное API без разрешения. Источники: [CLI bench serve 0.11.2](https://docs.vllm.ai/en/v0.11.2/cli/bench/serve/), [Pinned benchmark source](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/benchmarks/serve.py), [streaming request functions](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/benchmarks/lib/endpoint_request_func.py).

**Вопрос:** Почему SSE с тремя фрагментами и пятью токенами не позволяет точно вычислить ITL каждого токена?
**Ответ:** Один fragment может содержать несколько токенов; измеренные интервалы относятся к событиям доставки, а не обязательно к каждому токену. TPOT можно вычислить по latency и фактическому token count отдельно.

## 13. GPU memory diagnosis: почему engine OOM на старте и preemption во время работы — разные проблемы

**Идея.** vLLM выполняет предварительный memory profiling до создания KV cache. В pinned [`Worker.init_device`, `determine_available_memory`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_worker.py) после инициализации распределённой среды снимается memory snapshot. `requested_memory = total_memory * gpu_memory_utilization` — целевой бюджет этого экземпляра, а не процент от только свободного остатка. Проверяются свободные байты, модель загружается, `profile_run` вычисляет dummy batch. Дальше `available_kv_cache_memory_bytes = requested_memory - profile_result.non_kv_cache_memory`. Non-KV учитывает веса, активационные peaks и ресурсы, не принадлежащие исключительно PyTorch. Обратите внимание: это profiling-based estimate; реальный граф, workspace, сторонний процесс или динамический input могут менять память. Если пользователь указывает `kv_cache_memory_bytes`, код v0.11.2 идёт особой ветвью (явное значение вместо gpu utilization для расчёта KV), но профиль для компиляции всё равно нужен. Обходить checks свободной памяти ради красивого старта нельзя.

Учебная GPU 48 GiB, `gpu_memory_utilization=.8` ⇒ budget38.4 GiB. Вес 22 GiB, остальные non-KV 4 GiB ⇒ оценка KV 12.4 GiB. Если увеличение `max_num_batched_tokens` повышает peak activation ещё на 4 GiB, при том же budget оценка KV 8.4 GiB. Наоборот, слишком высокий utilization может не оставить резерв workspace/другим процессам или упереться в реальные constraints. Для RTX4060 8 GiB и A40 48 GiB один `0.9` не означает одинаковые доступные контексты или память. Оценивать GPU0 отдельно важно: TP группа может иметь разные free memory, а общая вместимость ограничена слабейшей GPU/слоем, не суммой паспортных гигабайтов.

| Где проблема | Как распознать и что проверить |
|---|---|
| Старт до загрузки | Ошибка free memory/utilization, другой процесс использует VRAM; уменьшить бюджет согласованно или убрать собственную нагрузку. |
| Загрузка checkpoint | Реальная модель/quant format, GPU shard, device mapping, вес + conversion buffers; выберите совместимый checkpoint/шардинг. |
| Dummy profile/capture | Активные tokens, activation peak, cudagraph buffers, compiler/workspace; диагностировать eager отдельно, уменьшить workload. |
| Во время traffic | preemption и `kv_cache_usage_perc` при стабильной VRAM: внутренний пул заполнен; контролировать активные sequences, длины и prefix hits. Настоящая CUDA OOM отличается; не выдавать её за обычную queue. |
| После завершения запросов | `allocated` vs `reserved` в PyTorch и предвыделенный cache pool; stable reserved memory не доказывает текущее потребление каждого request. |

**Практика:** проверяем `nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv -l 1` отдельно от процесса. В worker используйте `torch.cuda.mem_get_info()` и `torch.cuda.memory_allocated()/memory_reserved()/max_memory_allocated()` на конкретном процессе; не измеряйте их внутри unrelated container и не сравнивайте разные устройства. В логах ищите `Available KV cache memory`. Для воспроизводимого теста не запускайте параллельно чужие приложения: код profiling предполагает, что внешние процессы не меняют память во время замера. Сначала небольшая модель, затем `--gpu-memory-utilization`, `--max-model-len`, `--max-num-seqs`, `--max-num-batched-tokens` по одному. Настоящий OOM должен привести к контролируемому отказу/восстановлению, а не бесконечному повтору той же заявки. Если нарушен контекст CUDA, worker не должен продолжать выдавать ответы. Sources: [cache config 0.11.2](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/config/cache.py), [Worker code](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_worker.py), [Optimization docs](https://docs.vllm.ai/en/v0.11.2/configuration/optimization/).

**Вопрос:** Почему повышение `max_num_batched_tokens` иногда уменьшает оценку доступной KV памяти при неизменном `gpu_memory_utilization`?
**Ответ:** Может увеличиться peak activation/workspace во время профиля, а бюджет KV получается вычитанием non-KV памяти из общего requested budget.

## 14. Реальная приёмка изменений: prompt logprobs, качество, latency и разные GPU

**Идея.** Сравнивать квантованный engine с reference нужно на одинаковых token ids, model architecture, tokenizer/chat template, context, sampling/logprobs mode, одинаковом распределении нагрузок. Выбираем baseline BF16/FP16 (или другой явно фиксированный reference), candidate c одной осознанной модификацией KV/quant/dispatch, и фиксируем критерии до просмотра скорости. NLL (negative log likelihood) для известного token xᵢ по его префиксу — `−ln p(xᵢ|prefix)`. Teacher forcing — подача фактической следующей последовательности в качестве контекста без подмены на случайные ответы модели; даёт сравнить вероятности тех же токенов. Среднее NLL по всем валидным target tokens и `perplexity=exp(mean NLL)` — один показатель качества, не полный тест соответствия ответов и не оракул безопасности. Не включайте неопределённую вероятность первого токена (если префикс отсутствует); padding/reset между документами должны совпадать у обеих конфигураций.

Для условных четырёх валидных токенов получены raw logprobs baseline `[-0.2,-0.5,-1.0,-0.3]`, candidate `[-0.3,-0.7,-1.0,-0.4]`: mean NLL 0.5 и 0.6, perplexity≈1.6487 и 1.8221, рост примерно 10.52%. Смена perplexity не равна пропорциональной потере accuracy ответов! Для production нужны end-task проверки: точный ответ на заранее выбранный набор вопросов, long-context retrieval, JSON schema, math/code, NaN/Inf, structured output, проверка EOS и запроса длинного контекста. Если результат не укладывается в допустимый quality threshold, скорость не оправдывает замену.

```python
import math
base=[-.2,-.5,-1.,-.3]
new=[-.3,-.7,-1.,-.4]
perplexity=lambda lp:math.exp(-sum(lp)/len(lp))
assert abs(perplexity(new)/perplexity(base)-math.exp(.1))<1e-12
```

**Связь с исходником.** В vLLM есть prompt_logprobs: [`vllm/entrypoints/openai/serving_completion.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/entrypoints/openai/serving_completion.py) передаёт соответствующий output, [`vllm/v1/sample/sampler.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/sample/sampler.py) определяет raw/processed лог-вероятности, а [`vllm/v1/engine/output_processor.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/output_processor.py) обрабатывает outputs. Для локального offline vLLM используйте `SamplingParams(prompt_logprobs=1, max_tokens=1, temperature=0)` на разрешённых token ids и проверяйте из документации/формата, что у каждой позиции действительно возвращается logprob фактического prompt-token, а не только top candidate. На длинных контекстах это может увеличить нагрузку; выполняйте качество отдельным тестом. Если `None`, не заменять нулем: исключить только законно неоценённые позиции, иначе считать тест неполным. Сохраните число валидных токенов и SHA eval corpus; для реальных приватных данных не публикуйте тексты или logprobs в публичный Git. У некоторых оптимизаций prefix/sampling режимы различаются при prompt logprobs — проверьте effective settings и отдельный performance-only сценарий.

**Cross-hardware gate** (допуск на разных GPU): на A40 SM86, RTX4060 SM89, H100 SM90 или Blackwell — каждый device/stack отдельно. Зафиксируйте container digest, checkpoint SHA, tokenizer, GPU CC, driver/CUDA, actual backend & dtype, memory policy, shapes/requests, clocks/thermal, сырые метрики и условия correctness. Учебный gate: качество не падает больше заранее согласованной границы, p95 TTFT/ITL не хуже baseline более 5%, error/OOM не выше, реальная память укладывается в ресурс. Если A40 улучшилась, RTX4060 недоступна, нельзя маркировать обе как GPU PASS. Если performance ухудшился на одной форме, оставьте fallback/device-specific dispatch с логом, не выкатывайте глобальный default. Gate проверяет не только velocity, но и корректную деградацию: unsupported backend должен иметь понятное поведение, queue admission должен сохранять устойчивость и права доступа к кэшу. CPU checks в этой папке доказывают именно алгоритмы учёта, а не качество реальной модели или GPU throughput. Реальный эксперимент оформите отчётом с raw JSON, logs и воспроизводимой командой; canary rollout/rollback только после принятого результата. Источники: [vLLM Reproducibility 0.11.2](https://docs.vllm.ai/en/v0.11.2/usage/reproducibility/), [quantization support](https://docs.vllm.ai/en/v0.11.2/features/quantization/), [metrics design](https://docs.vllm.ai/en/v0.11.2/design/metrics/).

**Вопрос:** Если кандидат увеличил токены/сек, но нарушил установленный threshold качества или не проверен на одной из целевых GPU, можно ли заявить универсальное улучшение?
**Ответ:** Нет. Нужно пройти quality/latency/fault тесты на каждой заявленной платформе или ограничить feature проверенными конфигурациями с явным fallback и честно пометить непроверенные GPU.
