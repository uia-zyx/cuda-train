# Практикум дообучения и согласования поведения LLM: SFT, LoRA, QLoRA, DPO, PPO, GRPO

В этом модуле мы берём уже существующую языковую модель и меняем её поведение: сначала показываем хорошие ответы, потом учим различать предпочтения, затем разбираем обновление политики. Не смешивайте «дообучил» с «создал модель с нуля». Здесь есть настоящие локальные CPU-эксперименты с PyTorch 2.10.0+cpu, но нет обучения большой LLM, загрузки чужих весов, NF4/FP4 CUDA, GPU throughput, бенчмарков кластеров или утверждений о готовом alignment (согласовании поведения модели с человеком).

**Как пользоваться:** читать по одному уроку, числовые примеры повторять вручную, Python запускать в той же папке, где лежит `lessons/11-pytorch/finetuning_alignment_depth_lab.py` (например, перед короткими отдельными Python-вставками перейдите в `lessons/11-pytorch`; команды ниже запускаются из корня репозитория). В Docker LLM Dev курса PyTorch уже должен быть доступен. Для математических проверок внешний пакет не обязателен.

```bash
python lessons/11-pytorch/finetuning_alignment_depth_lab.py
python lessons/11-pytorch/finetuning_alignment_depth_lab.py --require-torch
```

Первый вызов запускает 11 stdlib проверок и автоматически выполняет CPU PyTorch часть при его доступности. Второй требует PyTorch; при его отсутствии завершается ошибкой. Проверено локально: PyTorch 2.10.0+cpu, 11/11 математических тестов, 8 реальных CPU proof: masked SFT, gradient weighting, LoRA learning/freeze/merge, toy quantized frozen base gradient, DPO, PPO, group-relative toy и восстановление checkpoint. Первый пример является моделью Embedding+Linear с контекстом в один токен, PPO/GRPO — фиксированные двухдействийные эксперименты, QLoRA иллюстрируется int8 контейнером с квантованными кодами без NF4. Цель не получить «умный ChatGPT», а увидеть, что меняется математически и как проверить соответствие. Приведённые вручную бюджеты памяти — оценки; не результаты GPU измерений.

## 01. От задачи к маленькому SFT-набору: данные, паспорт и контракт ответа

**Цель:** подготовить конкретный небольшой набор SFT (supervised fine-tuning, дообучение с учителем) и художественно не придумывать улучшение.

SFT не добавляет модель внешней базы знаний как базу данных. Алгоритм показывает вход x (промпт — запрос или диалог) и ожидаемый y (ответ), увеличивая вероятность y. Сначала определите задачу, иначе «хорошие ответы» будут смешиваться: обычная справка, возврат JSON, классификация обращений, извлечение из документа и свободная переписка требуют разных критериев.

Пример: бот должен выдавать структурированный результат преобразования температуры. У пользователя запрос «Сколько 0°C по Фаренгейту?». Ответ можно оформить как `{"fahrenheit":32}`. Ограничения: JSON парсится, ключ один из разрешённых, значение числовое, вычисление верное. При неизвестной единице используем согласованный ответ «недостаточно данных», а не выдумываем число. Хороший набор включает простые случаи, крайние значения, опечатки, неоднозначность и отрицательные примеры. Для создания данных вычислим F=9/5*C+32; при C=-40 получаем -40, при C=100 — 212. Это проверяемая формула, которая помогает составить ground truth (проверенный эталон).

Структура каждой записи: id, prompt, answer, source (происхождение/группа похожих материалов), split (часть данных), task_type, verified_by, source_version, license/rights (если применимо). Не нужно публиковать реальные приватные запросы клиентов; заменяйте на авторизованные синтетические записи и удаляйте персональные сведения. Манифест (паспорт) фиксирует количество примеров, хеш, версию схемы, инструкции разметки, исключения и распределение типов.

```python
from finetuning_alignment_depth_lab import audit
rows=[
 {"id":"a","prompt":"0 C -> F","answer":"32","source":"family-A","split":"train"},
 {"id":"b","prompt":"100 C -> F","answer":"212","source":"family-B","split":"valid"},
]
print(audit(rows))
```

Эта функция проверяет обязательные поля, уникальность id, нормализованное совпадение prompt между частями и отсутствие пересечения source; возвращает SHA256 (криптографический хеш, идентификатор содержимого). Это небольшой exact overlap guard, а не семантический дедупликатор. Если всё генерируется одной формулой, source family должен включать общий шаблон/группу, чтобы разные числа в одном шаблоне не выдавались за неизвестные задачи. Разделить данные лучше по типам задач/шаблону/документу до обучения. На реальных данных добавьте near-duplicate поиск (почти одинаковые тексты), ручную проверку и балансировку тем без смешивания источников.

Допустим 600 записей: 360 обычные (60%), 120 boundary (20%), 60 ambiguity (10%), 60 JSON errors (10%). Split по семействам, например 420 train, 90 validation, 90 test, но не гарантируйте точные проценты, если целые группы распределяются по-разному. Слишком редкий тип может вообще не попасть в test; проверьте распределение и честно покажите отсутствие evidence. Validation используется для выбора гиперпараметров и checkpoint, test только для независимой проверки после выбора. Повторный выбор по test превращает его в validation.

Перед SFT прогоним base model на одном и том же held-out наборе с зафиксированным prompt template и generation settings. Без baseline нельзя понять, улучшились ли ответы. Сохраняйте expected result отдельно от необязательного текста объяснения. На этапе оценки проверяйте содержательную правильность, формат и устойчивость; нельзя оценивать только совпадение с одним текстом, когда верных формулировок несколько.

Практика: расширьте строки до 12 синтетических примеров, включите одинаковый prompt с разными пробелами и source overlap, убедитесь в отказе audit. Напишите короткую инструкцию разметчику на русском: какие поля обязательны, что считается неправильным, что делать при неизвестном input. Затем проверьте формулу F отдельно. Источники: [InstructGPT, Ouyang et al. (2022)](https://arxiv.org/abs/2203.02155) — этап human demonstrations; [TRL 0.24.0 SFT Trainer](https://huggingface.co/docs/trl/v0.24.0/sft_trainer) — поддерживаемые форматы и обработка.

**Проверка:** почему нельзя случайно делить строки по id, если записи созданы из одного шаблона?

**Ответ:** почти одинаковые задания могут оказаться в train и test, создавая утечку; делить нужно связанные источники/семейства и проверять пересечения.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)

## 02. Masked SFT: какие токены на самом деле должны влиять на loss

**Цель:** не обучать модель предсказывать пользовательский текст вместо правильного ответа и не ошибиться с сдвигом.

Tokenizer (токенизатор) превращает текст в числа. Chat template (шаблон чата) вставляет специальные маркеры ролей, начала и конца реплики. Например system «Отвечай кратко», user «2+2?», assistant «4». IDs ниже условны и не принадлежат конкретному токенизатору. Пусть последовательность ids=[0,1,2,3,4], роли=[system,user,assistant,assistant,pad], где 2=«4», 3=конец ответа, 4=padding. Для обучения только на ответе targets labels=[-100,-100,2,3,-100]. -100 — общепринятый ignore_index (игнорируемое значение целевой метки) в PyTorch CrossEntropyLoss. Это не токен словаря, его нельзя передавать в embedding или считать вероятностью.

Autoregressive model (авторегрессионная модель) предсказывает следующий токен, поэтому logits[t] сравниваются с labels[t+1]. В примере loss получает log p(token2 | input до token2) из позиции 1 и log p(token3 | input до token3) из позиции 2. Если сдвинуть дважды (вручную и в реализации модели, которая уже делает shift), обучаем неправильно. Если вовсе не сдвинуть, модель получает целевой токен в своей входной позиции, что создаёт тривиальный leakage. Если целевая метка в первой позиции без предшествующего контекста — она не участвует; можно добавлять BOS (beginning-of-sequence) согласно tokenizer contract.

```python
from finetuning_alignment_depth_lab import labels_for_roles,completion_logp
ids=[0,1,2,3,4]
roles=["system","user","assistant","assistant","pad"]
labels=labels_for_roles(ids,roles)
lp,n=completion_logp([[0]*5]*5,labels)
print(labels, lp, n)
```

Zero logits на 5 вариантов дают p=1/5; сумма log probabilities для двух target = -2 ln5≈-3,218876. Средний negative log likelihood (NLL, отрицательный логарифм вероятности) ln5≈1,609438. Это простой контроль: модель не обучается предсказывать system/user/pad, но их **input не удаляется**, ведь ответ зависит от контекста. Attention mask (маска доступных входных позиций) и loss mask (маска вычисления ошибки) разные вещи. Prompt tokens должны быть видимыми в attention, хотя не являются мишенью loss. Padding позиции обычно не должны участвовать ни в attention, ни в loss. Causal attention (доступ только к прошлым/текущим входам) предотвращает подглядывание в будущее.

В реальном диалоге может быть несколько assistant turns (реплик ассистента). Нужно явно решить, обучаться ли всем правильным ответам или только последнему. Маркеры ролей и EOS (end-of-sequence — признак конца) учитываются согласно модели и chat template. Если EOS ошибочно masked, модель может не научиться останавливаться. Если chat template не возвращает assistant mask, поиск в токенах строкового слова «assistant» ненадёжен: строка может встретиться в самом user prompt. Используйте официальный маск-режим tokenizer/template с поддержкой generation markers (в TRL 0.24 проверяйте документацию и конкретный шаблон), либо построение ролей с проверкой реальных границ токенизации.

При truncation (усечении по max length) важно не потерять весь target. Если prompt 1000 tokens, answer 20, budget 512, обрезать конец значит оставить ноль обучаемых targets. Решение зависит от задачи: отбрасывать такой пример, сокращать контекст осмысленно, увеличить max length в пределах ресурсов. Если labels только -100, F.cross_entropy reduction='mean' может вернуть NaN, поэтому проверяйте число active targets и качество dataset после preprocessing, не только до него.

Packing (укладка нескольких примеров в одну последовательность) требует отдельного контракта: при простой конкатенации предыдущий независимый диалог может стать контекстом для следующего. EOS разделяет, но сам по себе не блокирует attention. Если ожидается независимость документов, нужны поддерживаемые сегменты/attention mask/position mapping; не придумывайте поддержку конкретного kernel без проверки. Тестируйте несколько разных длин, multi-turn, tool outputs (которые не всегда являются модельным target), pad, EOS, пустой ответ.

В PyTorch lab реально вычисляет `F.cross_entropy(logits[:,:-1], labels[:,1:], ignore_index=-100)` после reshape. Toy model — Embedding + Linear, неTransformer; совпадающее токену в двух контекстах продолжение может сделать задачу неразрешимой для модели с одним предыдущим токеном. Это полезный урок: loss floor может объясняться неоднозначным контекстом и ограничением архитектуры, а не ошибкой оптимизатора.

Источники: [TRL v0.24.0 SFT Trainer](https://huggingface.co/docs/trl/v0.24.0/sft_trainer), [PyTorch 2.10 CrossEntropyLoss](https://docs.pytorch.org/docs/2.10/generated/torch.nn.CrossEntropyLoss.html).

**Проверка:** почему нельзя ставить attention mask=0 на все user tokens только потому, что их labels=-100?

**Ответ:** ответ должен видеть prompt; -100 исключает пользовательский текст из loss, а attention mask управляет доступом к контексту.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)

## 03. Накопление градиента по токенам: loss weighting и правильная метрика SFT

**Цель:** корректно собирать ответные токены из minibatch разной длины, а не усреднять средние случайно.

Batch — набор примеров одного вычислительного шага. Microbatch — маленькая часть batch, обрабатываемая за один forward/backward. Gradient accumulation (накопление градиентов) позволяет несколько microbatch обработать по очереди перед optimizer.step. Для SFT часто denominator — число **действительных target tokens**, а не количество sequence. Два ответа длины 1 и 3 должны иметь равный вес каждому токену, если так задан objective.

Пусть первый microbatch даёт сумму NLL=2 и 1 active token. Второй даёт сумму 3 и 3 active tokens. Правильная token-average loss (2+3)/(1+3)=1,25. Наивная средняя двух batch means: (2/1+3/3)/2=1,5. Она завышает вклад короткого ответа, потому что каждому batch присвоен одинаковый вес. Иногда намеренно нужен equal example weight (равный вес каждого примера); это другой objective. Записывайте выбор в конфигурацию и сравнивайте метрики между запусками только при одинаковом weighting.

```python
from finetuning_alignment_depth_lab import token_weighted_loss
print(token_weighted_loss([(2,1),(3,3)]))
assert token_weighted_loss([(2,1),(3,3)])==1.25
```

Математика градиента: L=(S1+S2)/N, grad L=(grad S1+grad S2)/N. Если N известно до backward, можно каждую сумму NLL делить на один общий N и вызвать backward по частям. Упаковка разного числа active targets не должна менять итоговый коэффициент. Если N=0, batch пропускается/бракуется; нельзя считать grad=NAN. При DDP (distributed data parallel, распараллеливание одинаковых копий модели) учитывается усреднение gradients по ranks, а N должен быть глобальным. Уже изученный distributed module выводил формулу глобального веса; здесь принцип применяется к reply mask. Не делите дважды на gradient_accumulation_steps, если trainer уже делает нужное масштабирование.

В моём CPU эксперименте pytorch logits формы [3,2], labels [0,1,0]; сравнивается grad whole-batch cross_entropy mean и (sum CE первого + sum CE последних двух)/3. Они совпадают при atol=1e-7. Это не полный multi-GPU DDP тест; именно local математическое доказательство накопления.

Perplexity (перплексия — эффективная неопределённость) = exp(mean NLL). Для выше mean=1,25, perplexity≈3,49. У модели словарь не «3,49 слова»: это показатель геометрической средней вероятности. Нельзя усреднить perplexity по minibatch, так как exp нелинеен. Сначала суммируем NLL и active token count по всем validation batches, затем вычисляем exp. Если NLL огромна, exp может быть overflow, лучше отчитать NLL и явную ошибку нечислового/бесконечного результата. Сравнение PPL между токенизаторами ненадёжно: denominator и токены различаются.

Связь с performance: tokens/sec нужно разделить на input tokens/sec и supervised target tokens/sec. Если вы исключили 90% prompt и записали те же target tokens, всё равно forward обработал prompt. Нельзя ускорение «на 90%» вывести из loss mask. Больше padding означает лишние вычисления; packing уменьшает padding при правильной семантике (урок 02). Записывайте объём total input tokens, active labels, optimizer steps, wall time, samples/sec, маскирование и max length; только тогда сравнения понятны.

Практика: увеличьте количество примеров второго batch, сохраняя тот же средний NLL, и убедитесь, что weighted loss смещается к его среднему. Перераспределите три токена между microbatch [1,2] и [2,1] — итоговый loss тот же. Источники: [PyTorch 2.10 CrossEntropyLoss reduction](https://docs.pytorch.org/docs/2.10/generated/torch.nn.CrossEntropyLoss.html), [TRL SFT loss behavior](https://huggingface.co/docs/trl/v0.24.0/sft_trainer).

**Проверка:** две группы дали суммы 2 и 3 с 1 и 3 target tokens; какой средний loss соответствует равному весу токенов?

**Ответ:** 1,25, потому что сумма ошибок 5 делится на общее число 4; средняя batch means 1,5 соответствует другой схеме веса.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)

## 04. LoRA с нуля: умножение матриц, ранг и бюджет обучаемых параметров

![Малые матрицы LoRA](docs/diagrams/lora-rank.svg)


**Цель:** вычислить размер adapter и объяснить, что именно изменяется при low-rank adaptation.

LoRA (Low-Rank Adaptation — низкоранговая адаптация) оставляет базовую матрицу W фиксированной, добавляя trainable (обучаемые) матрицы A,B. В `nn.Linear(in,out)` вес W имеет [out,in], а для вектора x выход равен Wx+bias. LoRA записывает W'=W+sBA, где A имеет [r,in], B имеет [out,r], s=alpha/r для стандартной LoRA. Rank r — число промежуточных направлений; матрица BA имеет rank не больше r. Это ограничение формы изменения, не ранг всей исходной W. Alpha — коэффициент масштаба, а не learning rate. Варианты адаптации могут использовать другие scaling (например alpha/sqrt(r)), поэтому нельзя смешивать их без указания.

Числовой пример: W=2×2 identity, A=[[1,2]], B=[[0.5],[-1]], r=1, alpha=1. BA=[[0.5,1],[-1,-2]]. Для x=[2,3], Wx=[2,3]; Ax=8, B(Ax)=[4,-8], итог y=[6,-5]. Вместо четырёх обучаемых параметров W пример имеет r(in+out)=4 — на маленькой матрице LoRA совсем не экономит. Суть на крупных размерностях.

Модельная матрица 4096×4096: полный fine-tuning требует 16 777 216 trainable parameters у этой матрицы; при r=8 LoRA 8*(4096+4096)=65 536, то есть 0,390625% от W. Четыре одинаковых projection в блоке attention дают 262 144 adapter параметров; при 32 блоках — 8 388 608. Это арифметика гипотетического устройства, а не конкретной модели с MHA/GQA: K,V у GQA могут иметь меньшие out dimensions, а fused QKV может хранить одну большую матрицу.

```python
from finetuning_alignment_depth_lab import lora_count
p=lora_count(4096,4096,8)
print(p,p/(4096**2)*100)
assert p==65536
```

Память: пусть все 8 388 608 adapter params FP32; храним параметры 4 B, gradient 4 B, Adam first/second moments (два скользящих момента) по 4 B; всего условно 16 B/param≈134 217 728 B=128 MiB. Это не VRAM usage: базовые замороженные веса всё равно занимают память, forward activations нужны для gradient, temporary workspace, input batch, runtime, mixed precision master copy и allocator могут изменить сумму. Нельзя утверждать, что LoRA «умещает всё в 128 MB». Если базовая модель 7B в BF16, одни веса около 14 GB decimal, без активаций. Поэтому QLoRA следующего урока экономит frozen base, отдельно.

Выбор target_modules (целей адаптации): attention q_proj/k_proj/v_proj/o_proj; feed-forward up/down/gate; fused names зависят от реализации. Проверьте `model.named_modules()`, размеры и реальные trainable parameter counts; regex matching может случайно не найти слой или применить adapter к лишнему. Не переносите имена одной архитектуры в другую. Для ограниченной задачи начните с малого r и пары групп projections, затем экспериментируйте по validation. Увеличение r не обязано улучшать generalization; больше параметров требует ресурсов/данных, может переобучить.

В PEFT (parameter-efficient fine-tuning — библиотека параметроэффективного дообучения) `LoraConfig(r=8,lora_alpha=16,target_modules=[...])` — конфигурация, но target modules нужно выбрать по фактической модели. Подтвердите `print_trainable_parameters()`, а также какие bias/modules_to_save действительно включены. Конфигурация rank и alpha сохраняется вместе с adapter, без неё обученные A/B нельзя правильно восстановить. Для нескольких adapter у одного base сохраняйте отдельные имена и revision base weights.

Источники: [Hu et al., LoRA (2021)](https://arxiv.org/abs/2106.09685), [PEFT 0.18.0 LoRA guide](https://huggingface.co/docs/peft/v0.18.0/en/developer_guides/lora). Библиотечная документация зафиксирована по версии; новые варианты могут иметь другие требования.

**Проверка:** сколько обучаемых параметров у LoRA rank=8 на матрице 4096×4096 и что остаётся замороженным?

**Ответ:** 65 536 параметров A и B; исходные 16 777 216 параметров W сохраняются замороженными, но всё равно нужны для forward.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)

## 05. Freeze, autograd и начальная нулевая поправка: реальное обучение adapter на CPU

**Цель:** видеть, какие градиенты существуют, почему один начальный нулевой gradient нормален и почему no_grad для всего base опасен.

Freeze (заморозка) означает отключить вычисление градиента параметра W (`requires_grad_(False)`) и исключить его из optimizer groups. Но frozen layer всё ещё участвует в цепочке вычислений и часто должен пропускать gradient по входу x. `torch.no_grad()` отключает запись операций в autograd graph, что может оборвать градиент к предыдущему trainable adapter. Поэтому freeze параметра и no_grad вокруг всего backbone (базовой архитектуры) — не одно и то же. Если обучение adapter уже начинается после завершённого frozen feature extractor (как отдельный линейный классификатор), no_grad старых частей может быть допустим; проверяйте по графу.

Для output y=Wx+sBAx, derivative по B пропорциональна dL/dy (Ax)^T, а по A — B^T dL/dy x^T. Если A случайная ненулевая, B=0, adapter добавляет 0 и исходное поведение сохраняется перед первой тренировкой, что удобно. Gradient B обычно ненулевой при ненулевом residual error и Ax, а gradient A сначала нулевой, потому что B=0. После обновления B, A может начать обучаться. Если **обе** A и B инициализировать нулями, обе части gradient равны нулю для самой LoRA-ветки, и она не стартует.

Простейший скалярный пример: x=2, base W=1, target t=5, A=1, B=0, scale=1, loss=(y-t)^2/2. y=2, dL/dy=-3. dL/dB=-3*A*x=-6, dL/dA=-3*B*x=0. При SGD learning rate 0,1 B_new=0-0,1*(-6)=0,6. y_new=2+0,6*2=3,2; следующая dL/dA=(3,2-5)*0,6*2=-2,16, уже не ноль. Это прозрачное объяснение градиентного старта.

```python
x,a,b,target=2.,1.,0.,5.
dy=x+a*b*x-target
ga=dy*b*x
gb=dy*a*x
b-=.1*gb
print(ga,gb,b)
assert ga==0 and gb==-6
```

Реальный CPU lab строит `base=nn.Linear(4,3,bias=False)`; frozen W clone; A[2,4] random, B[3,2]=0, scale=2. Синтетическая target матрица равна W + rank-two поправка, то есть low-rank задача осуществима. До обучения adapter output побитово совпадает с base. После backward проверяется `base.weight.grad is None`, A.grad ноль, B.grad ненулевой. Adam optimizer обновляет только [A,B], MSE (mean squared error — средняя квадратичная ошибка) снижается; base weights точно не меняются. В проверенном прогоне 200 шагов, финальная MSE меньше 2% начальной, а merge parity подтверждена отдельно. Это не transformer, не доказательство способности любого rank адаптировать реальную модель.

Проверьте train/eval modes: frozen parameters не означают, что Dropout выключен (случайная деактивация элементов в режиме train). BatchNorm running statistics тоже могут меняться в train, даже если веса заморожены — реальная LLM обычно использует другие нормализации, но принцип важен для мультимодальных сетей. При LoRA с dropout в adapter перед merge сравнивайте `eval()`, иначе случайная маска ломает проверку. Gradient clipping (ограничение нормы) применяйте только к trainable параметрам, после unscale при mixed precision. Если gradient на A или B ноль во всех итерациях, проверяйте detach, target mask, выбранные modules и lr, а не просто увеличивайте шаг.

Практика: запустите `python lessons/11-pytorch/finetuning_alignment_depth_lab.py --require-torch`. Скопируйте маленький фрагмент и поставьте A=B=0, подтвердите, что обе нормы нулевые. Затем intentionally оберните adapter forward в no_grad и посмотрите, почему loss не имеет grad_fn; не переносите такой код в реальную систему. Источники: [LoRA paper](https://arxiv.org/abs/2106.09685), [PyTorch autograd 2.10](https://docs.pytorch.org/docs/2.10/notes/autograd.html).

**Проверка:** почему при обычной инициализации LoRA A случайно, B=0 допустим нулевой gradient A на первом backward?

**Ответ:** производная по A содержит B, равную нулю; gradient B может быть ненулевым благодаря A, после его обновления A начинает получать сигнал.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)

## 06. QLoRA: экономим frozen weights, но не выдумываем GPU 4-bit обучение

**Цель:** отличать квантование хранения от dtype вычисления, NF4 от FP4 и проверить градиент adapter на модели округления.

QLoRA (Quantized LoRA — квантованный базовый вес + LoRA) сохранила идею frozen W, но хранит его в 4-битном формате, обучая дополнительные A,B. В оригинальной работе (Dettmers et al., 2023) NF4 (NormalFloat4 — нормализованный 4-битный формат для распределения весов) кодирует 16 уровней с помощью codebook (таблицы значений) по распределению, а double quantization квантирует метаданные масштабирования; paged optimizers борются с пиками памяти. NF4 не просто INT4, не является аппаратным FP4/NVFP4 и не означает, что каждая матричная операция вычисляется четырьмя битами. Обычно weights декодируются в поддерживаемый compute dtype по блокам/kernels, а adapter и gradient имеют отдельный dtype. Проверять нужно конкретный bitsandbytes/PyTorch/CUDA backend и его документацию.

Условный пример равномерного symmetric quantization (симметричное округление) для [-0,9;0,4;0,2;0,8], scale=max_abs/7≈0,128571. q=round(w/scale), range [-7,7]. Получаются коды [-7,3,2,6]; dequant w_hat=q*scale≈[-0,9;0,385714;0,257143;0,771429]. Ошибка max≈0,057143 ≤ scale/2≈0,064286. Это uniform quantization, учебная модель, не NF4. Здесь signed 4-bit значения теоретически помещаются по два в байт, но PyTorch `int8` CPU код хранит одно значение в байте, не упаковывает; измеренная экономия модели с реальным 4-bit storage не следует из примера.

```python
w=[-.9,.4,.2,.8]
s=max(abs(v) for v in w)/7
q=[round(v/s) for v in w]
dq=[v*s for v in q]
print(q,dq)
assert max(abs(a-b) for a,b in zip(w,dq)) <= s/2+1e-9
```

Оценка памяти для условной модели 7e9 параметров: BF16 weights = 14 GB; идеальные 4-bit codes = 3,5 GB. Если гипотетически есть один FP32 scale на 64 веса, scales = 7e9/64*4≈437,5 MB. Итого около 3,94 GB до packing overhead, иных форматов слоёв, metadata, runtime, activations, gradients, adapter states. Реальная QLoRA double quantization уменьшает метаданные, но не зануляет их. Layernorm, embedding, lm_head могут обрабатываться отличным от базового формата способом. Activation memory при длинном контексте способна доминировать; VRAM peak измеряется полным обучающим шагом (forward+backward+optimizer) с реальным batch.

PyTorch CPU proof использует `packed_codes=int8` (название означает коды, а не 4-bit packing), затем `dequant=float()*step` detach; вычисляет F.linear на восстановленном весе и LoRA-ветку. Проверяем gradient B и frozen dequant, error bound. Эталон демонстрирует только то, что градиент adapter существует при fixed approximated base. Реальный NF4 kernel, memory saving, double quantization и speed здесь не тестировались.

При настоящей реализации PEFT guide показывает `BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)` и `prepare_model_for_kbit_training`. Это конфигурация **для подходящего supported backend**, не гарантированный рецепт на любом CPU/A40/RTX4060. Проверьте версии bitsandbytes, Transformers, PEFT, драйвер/CUDA и compute capability; сначала маленький forward/backward с `get_memory_footprint` и peak allocations. Если dtype/BF16 не поддерживается выбранной картой/backend, используйте документированный альтернативный compute type и проверяйте устойчивость, а не замалчивайте fallback. Не заменяйте 4-bit сохранённый вес новым FP16 копированием в каждой итерации без измерения temporary workspace.

На практическом GPU эксперименте сравните base BF16+LoRA vs quantized base+LoRA с одинаковыми rank,target_modules, tokenizer,batch,seed,steps и validation. Отдельно метрики training tokens/sec, peak reserved/allocated, loss curves, output quality. Если железо не может запустить полный вариант, отчитайте отсутствие сравнения скорости и сравните хотя бы качество/память на меньшей модели. Не утверждайте, что 4-bit быстрее: dequantization и kernel selection могут сделать другой результат.

Источники: [QLoRA (2023)](https://arxiv.org/abs/2305.14314), [PEFT 0.18.0 Quantization](https://huggingface.co/docs/peft/v0.18.0/en/developer_guides/quantization).

**Проверка:** означает ли код int8 в CPU-примере, что мы обучили настоящую NF4 4-битную LLM?

**Ответ:** нет, это условное равномерное округление, даже не 4-bit packing; проверен только градиент adapter на frozen деквантованном весе.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)

## 07. Merge adapter и проверка паритета: что можно объединить, а что меняет модель

**Цель:** правильно собрать W'=W+scale*BA, проверить logits до/после и сохранить исходные артефакты.

Inference (инференс, выполнение обученной модели) может использовать base и adapter отдельно, либо merge (слияние) adapter в веса. Для линейного преобразования W x+s B(A x) = (W+sBA)x. При exact arithmetic математически эквивалентно; FP32/FP16 rounding, quantization и kernel selection не гарантируют побитовое совпадение. Если adapter dropout включён, развёрнутая формула работает только в режиме eval, когда dropout выключен. Для стандартного LoRA bias тоже важен: если bias обучался отдельно, его нужно правильно перенести, а не лишь A/B.

Числовой пример W=[[1,0],[0,1]], A=[[1,2]], B=[[0.5],[-1]], scale=1, x=[2,3]. Отдельно: Wx=[2,3], BAx=[4,-8], итог [6,-5]. Merged W'=[[1.5,1],[-1,-1]], умножаем: [1.5*2+1*3,-1*2-1*3]=[6,-5]. Если ошибочно добавить adapter дважды, результат [10,-13]; это типичный deployment bug при загрузке merged base вместе с тем же adapter.

```python
x=[2,3]
w=[[1,0],[0,1]]
a=[1,2]; b=[.5,-1]
merged=[[w[i][j]+b[i]*a[j] for j in range(2)] for i in range(2)]
result=[sum(v*u for v,u in zip(row,x)) for row in merged]
assert result==[6,-5]
```

Математический parity (паритет результатов) проверяется не только по одному текстовому ответу. Greedy generation (выбор максимального logit) может измениться при маленьком отличии, если два топ-значения почти равны; иногда текст совпадает даже при существенном изменении распределения. Поэтому сравните реальные logits для набора фиксированных input_ids, dtype, device, model.eval и no sampling. Метрики: max absolute difference, relative tolerance с floor, KL (Kullback-Leibler divergence — мера отличия распределений), top-k overlap, first mismatch token. Выберите допуск до проверки, по dtype и quality requirements; один результат allclose не доказывает полную идентичность generation. Проверяйте формат ответа и held-out quality отдельно, если merge делается для выпуска.

В CPU lab после обучения LoRA модель вычисляет тот же forward и `F.linear(x,base.weight+scale*(B@A))`, проверяет allclose atol=1e-6, rtol=1e-5. Base weights остаются прежними; этот small rank-two example действительно проверен PyTorch на CPU. В настоящей PEFT стандартный метод `merge_and_unload()` возвращает merged модель без отдельных adapter слоёв; документация PEFT предупреждает, что после этого теряются PEFT-specific возможности выбора/выключения adapter, а merge не поддерживается каждой комбинацией метода и quantization. `safe_merge=True` (в поддерживаемых версиях) помогает выявить NaN, но не гарантирует semantic parity.

Quantized base усложняет merge: Q(W)+BA в compute dtype не равно Q(W+BA), где Q — quantization/dequantization. Простой пример: округляем к сетке с шагом 1, W=0,4→0, LoRA Δ=0,4; отдельный выход для x=1 равен 0,4, а повторно квантованный merged вес round(0+0,4)=0. Это не нормативный NF4 пример, а доказательство неравенства. Если избран merge с повторным quantization, это новый артефакт с новой accuracy/memory validation. Не копируйте LoRA target scaling на merged модель дважды.

Deployment checklist: base repo + exact revision, tokenizer/template revision, adapter config/weights sha256, target names, scaling, dtype, merge command/version, merged output checksums and test evidence. Сохраняйте separate adapter для rollback и будущего изменения. Не перезаписывайте исходную base model; merge идёт в новую директорию, тестируется и только затем используется. При сервисе с несколькими адаптерами (tenant-specific) отдельный adapter может экономить base weight memory и облегчать переключение, но надо проверить политику isolation между запросами. В merged раздельных моделях каждый экземпляр хранит полные weights, а не один base.

Практика: измените scale в отдельной формуле с 1 до 2 и compare parity. Затем намеренно прибавьте BA два раза, убедитесь в mismatch. В реальном PEFT сначала получите outputs под adapter, затем создайте копию merged, загрузите с той же конфигурацией tokenizer. Источники: [LoRA paper](https://arxiv.org/abs/2106.09685), [PEFT 0.18 LoRA guide](https://huggingface.co/docs/peft/v0.18.0/en/developer_guides/lora), [PEFT model merge](https://huggingface.co/docs/peft/v0.18.0/en/developer_guides/model_merging).

**Проверка:** почему merge + повторное 4-bit квантование не обязано давать тот же результат, что frozen quantized base + отдельный adapter?

**Ответ:** повторное квантование округляет сумму и способно потерять малую LoRA поправку; parity нужно проверять отдельно для нового артефакта.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)

## 08. Eval после SFT: learning curve, утечка и отбор checkpoint на validation

**Цель:** выбрать checkpoint по независимому сигналу, а не по красивой train loss.

Learning curve (кривая обучения) показывает изменение train/validation метрик по времени или шагам. Training loss обычно падает — модель оптимизируется под train. Validation loss может сначала падать, затем расти: overfitting (переобучение) означает подгонку к тренировочным примерам и ухудшение на неизвестных. Условные train NLL по эпохам [2,1,0.5,0.1], validation [2,1.2,1.4,1.7]. Best epoch=2 (validation NLL 1.2), не 4. Epoch — проход по данным, но при streaming dataset, gradient accumulation и sampling policy сравнивайте optimizer steps и число увиденных target tokens, а не просто название epoch. Early stopping (ранняя остановка) разрешает остановить после заранее заданного количества validation checks без улучшения, например patience 2 и min_delta 0,02.

```python
from finetuning_alignment_depth_lab import best_epoch
print(best_epoch([2,1,.5,.1],[2,1.2,1.4,1.7]))
```

Но NLL — proxy (приближённая метрика). Улучшение вероятности demonstration может расходиться с желаемым end-to-end качеством: правильный JSON, факт, длина, способность отказаться при неизвестных данных. Постройте evaluation matrix: 1) target task accuracy, 2) schema compliance, 3) factual verification, 4) general task regressions, 5) failure examples stratified by length/group, 6) latency/memory для deployment. Base model и адаптированная должны использовать один prompt template и generation controls; иначе вы меняете сразу два фактора. Если eval model с LoRA отвечает другим стилем и словом «не знаю», проверять только exact match к «недостаточно данных» бессмысленно: договор должен нормализовать допустимое или использовать проверку смысла с честными правилами. Для JSON применяйте парсер и значения, а не текстовое совпадение байт.

Случайный split строк недостаточен для SFT. Допустим есть 100 исходных документов, каждый породил 10 вариаций запроса. При row-random 80/20 в train и test почти для всех документов будут пересечения. Если вероятность одной вариации уйти в train=.8, вероятность, что все 10 ушли в train = .8^10≈.107; все в test=.2^10≈.0000001024; смешанные ≈89,26%. Это упрощённая модель независимой выборки, но она наглядно говорит о риске. Разделяем документы до генерации запросов, сохраняем source id и hash, проверяем near-duplicates и test leakage. Leakage может возникнуть и через RAG индексы/инструкции/заготовки eval ответов, доступные модели в prompt. Если задача open book (с доступом к разрешённым документам), это заявляется отдельно; передача эталонного ответа не является legitimate retrieval.

В маленьком эксперименте 90 test вопросов: base 60 correct, candidate 66 correct. +6,7 п.п. (percentage points — процентные пункты) — не то же, что +10% relative. Парное сравнение: если 10 вопросов исправлены, 4 испорчены, net +6. Если все улучшения пришлись на один источник, общий выигрыш может не переноситься. Отчитайте paired confusion (переходы base correct→candidate wrong, наоборот) и примеры ошибок; для выборки малого размера используйте bootstrap по независимым группам, а не по похожим строкам, и покажите неопределённость. Не объявляйте статистическую достоверность из одного seed.

Learning curve diagnosis: train и valid почти не улучшаются — возможно underfitting (недообучение), маленький rank, неправильные targets или lr; train падает, valid ухудшается — overfit, leakage или shift; скачки лосса/NaN — проверить data mask, grad norms, mixed precision. Сравните loss по одинаковому target weighting, не теряйте валидные токены из-за max_len. Validation sequence length распределение должно соответствовать предполагаемой нагрузке. При выборе ранней остановки сохраните checkpoint лучшего validated run, а не последний.

Практика: подготовьте CSV с optimizer_step, supervised_tokens_seen, train_nll, val_nll, val_accuracy, format_pass, grad_norm. Примените best_epoch только к метрике, выбранной заранее. После выбора один раз откройте test, затем не меняйте текущий candidate на основе test. Источник: [InstructGPT (2022), evaluation and distributions](https://arxiv.org/abs/2203.02155), [Hugging Face TRL SFT v0.24 metrics](https://huggingface.co/docs/trl/v0.24.0/sft_trainer).

**Проверка:** если train loss продолжает падать, а validation после второй эпохи растёт, какой checkpoint выбрать и почему?

**Ответ:** по заранее заданной validation метрике вторую эпоху (если она лучшая); последняя подогнана под train, независимое качество ухудшается.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)

## 09. Preferences и reward model: как обучать на парах человеческих предпочтений

**Цель:** сформировать корректные пары и вывести pairwise ranking loss, а не смешивать хорошие/плохие ответы в SFT.

Preference pair (пара предпочтений) состоит из одного x и двух возможных ответов: y_w (chosen, предпочитаемый) и y_l (rejected, менее предпочитаемый). Это сравнительная метка, а не абсолютное утверждение, что chosen идеален. Например x «2+2?», chosen «4», rejected «5». В более сложном случае оба ответа правильны, но первый лучше по ясности/формату. Не включайте противоречивые предпочтения без отдельного правила: если один разметчик хочет краткий ответ, другой подробный, инструкция и контекст запроса должны определять, какое предпочтение применимо. Допустимые ties (ничьи) или неопределённые пары лучше маркировать отдельно, не принуждать случайно к y_w.

Reward model (модель награды) получает x,y и выдаёт scalar r(x,y), показатель предпочтения. Часто pairwise logistic loss по Bradley-Terry: P(y_w preferred)=σ(r_w-r_l), σ(z)=1/(1+e^-z), loss=-ln σ(diff) = softplus(-diff). При r_w=2, r_l=1, diff=1, P≈0,731, loss≈0,3133. Если наоборот, diff=-1, P≈0,2689, loss≈1,3133. При равных score P=.5, loss ln2≈0,693. Модель учится увеличивать разницу предпочтений.

```python
from finetuning_alignment_depth_lab import reward_pair_loss
print(reward_pair_loss(2,1),reward_pair_loss(1,2))
```

Derivative loss относительно r_w: -σ(-diff); по r_l: +σ(-diff), то есть градиентный спуск поднимает chosen, опускает rejected. Но rewards определяются только разностями: если обоим прибавить 100, P не меняется. Absolute reward score не имеет единого масштаба между разными reward models и checkpoint. Для интерпретации логов сохраняйте normalization и calibration; нельзя сравнивать raw reward=50 из первой модели с reward=3 второй и считать первую лучше. Pair accuracy (доля пар, где r_w>r_l) измеряет ranking, не гарантирует generalization вне распределения. Разделять train/test по prompt-source нужно до генерации пар, иначе почти одинаковые запросы попадут с другими кандидатами в обе части.

Реальные данные: две или больше моделей генерируют кандидатов при известных generation settings; разметчик получает обезличенные варианты в случайном порядке (чтобы уменьшить position bias — зависимость выбора от первого/второго места). Фиксируйте prompt id, candidate ids, labels, criteria, annotator agreement, disagreements, исходную generation revision и отсутствие личных данных. В отличие от SFT, rejected должен быть альтернативным ответом на тот же контекст; иной x создаёт бессмысленную пару. Не используйте все отрицательные как «плохие вообще»: один и тот же текст может быть верным в другом запросе.

Контроль shortcut (короткий необоснованный путь): если 90% chosen длиннее rejected, reward model может научиться любить длину, а не точность. Составьте counterbalanced pairs, где краткий ответ лучше, длинный лучше и оба равны по длине. Тестируйте ответы с форматированием, неуместной уверенностью, отказом, фактом, hallucination (выдуманным содержанием). Сравните human judgment с автоматическим evaluator, но не превращайте оценку самого reward model в единственную конечную метрику. Reward hacking в уроке 13 покажет, почему это важно.

Практика: создайте 12 пар на одинаковом распределении задач, для каждого x запишите причину предпочтения и строгий criterion. Для модели оценки с r_chosen-r_rejected=[-1,0,1,3] посчитайте loss. Добавьте обоим scores +10, проверьте неизменность. Далее DPO использует пары, но не требует отдельной обученной reward model для своей базовой формулы. Источники: [InstructGPT: training reward model from rankings](https://arxiv.org/abs/2203.02155), [DPO derivation (2023)](https://arxiv.org/abs/2305.18290), [TRL 0.24.0 RewardTrainer](https://huggingface.co/docs/trl/v0.24.0/reward_trainer).

**Проверка:** если к r_chosen=2 и r_rejected=1 прибавить одинаковые 100, изменится ли pairwise reward loss?

**Ответ:** нет, она зависит только от diff=1, а не абсолютного значения score.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)

## 10. DPO: от log-softmax токенов до loss и реального обновления двухдействийной политики

**Цель:** вычислить Direct Preference Optimization руками и понять значение reference model.

DPO (Direct Preference Optimization — прямая оптимизация предпочтений) работает с pairs chosen/rejected и reference policy, без отдельного обучения reward model в базовом алгоритме и без online rollout (генерации новых последовательностей во время каждой итерации). Policy (политика) πθ определяет распределение вероятностей ответов для x; π_ref — зафиксированная опорная модель (обычно SFT). DPO повышает **относительное предпочтение** выбранного ответа по сравнению с reference. Не следует трактовать это как обязательное абсолютное повышение каждого chosen token probability во всех примерах.

Для autoregressive ответа y=[t1,t2,...] log πθ(y|x)=Σ_i log pθ(t_i | x,t_<i). Получаем logits z, log_softmax(z)_i=z_i-ln Σ exp(z_j), затем собираем индексы target labels со сдвигом на 1 (как SFT), исключаем prompt/pad. Используем sum completion logprobs, а не mean по токенам в стандартной DPO формуле; варианты с length normalization отличаются objective. В toy math функция `completion_logp` делает такой расчёт. Не умножайте сами вероятности нескольких тысяч токенов: underflow (обнуление от слишком малых чисел) приводит к log(0). Работаем в log-domain (логарифмическая область).

Формула DPO: z=β[(logπθ(chosen)-logπθ(rejected))-(logπ_ref(chosen)-logπ_ref(rejected))], L=-ln σ(z)=softplus(-z). Beta — коэффициент DPO, связанный с масштабом KL-штрафа в выводе метода; не просто обычный learning rate. Пусть logp chosen=-2, rejected=-3, reference chosen=-2,5, rejected=-3. Policy margin=1; reference margin=.5; улучшенная разница=.5. β=.5 → z=.25, loss=ln(1+exp(-.25))≈.575939. При πθ=π_ref, z=0, loss≈.693147 (=ln2). Если поменять chosen/rejected местами, знак z изменится; loss вырастет. Если удалить reference term, получится уже другая функция цели, а не стандартный DPO.

```python
from finetuning_alignment_depth_lab import dpo_loss
print(dpo_loss(-2,-3,-2.5,-3,.5))
print(dpo_loss(-2,-3,-2,-3,.5))
```

Из производной dL/dz=-σ(-z), при z около 0 gradient заметен; если z очень большой, loss близка к нулю, сигнал насыщается. Умножение β масштабирует z и gradient, но выбор β зависит от качества/распределения, слишком высокий не просто «сильнее улучшает». Нужно сравнить held-out preference accuracy, KL/quality drift, длину и формат ответов. Reference model фиксированная, её weights и logits не обновляются. При PEFT можно использовать reference adapter или отключённый adapter/base согласно поддержке конкретной конфигурации и заявленной reference; нельзя предполагать, что выключение текущего adapter автоматически даёт нужную SFT reference (если SFT был другим adapter). Precomputing reference log-prob сохраняет время/память, но только если reference weights/tokenizer/template/data preprocessing неизменны; храните точный fingerprint, иначе кэш недействителен.

CPU lab: 2 действия, policy logits=[0,0], fixed ref=log_softmax([0,0]); chosen=action0, rejected=action1; torch вычисляет loss `-F.logsigmoid(.5*((lp[0]-lp[1])-(ref[0]-ref[1])))` и SGD 50 шагов. Вероятность action0 после обучения превысила .9, reference unchanged. Это реальное обучение маленького распределения, а не языковой модели, и preference pair только один. Если target tokens в chosen длиннее rejected, sum logprobs обычно по модулю больше; reference term частично компенсирует исходные различия, но length bias возможен. Не убирайте суммирование/β по одному примеру, а изучайте validation curves и при необходимости используйте осмысленно выбранный вариант objective.

Практика: повторите числовой расчёт, заменив β=.1 и 1, сравните loss. Измените margins на отрицательные и проверьте, что loss>ln2. Напишите проверку с двумя ответами разных длин и правильным label shift, зафиксируйте actual token strings/ids. Для учебного проекта с библиотекой используйте документированный `DPOTrainer` в конкретной версии, проверяйте какие модели/reference или precompute потребуются, и запускайте небольшой smoke с реальным валидным набором. Источники: [Rafailov et al., DPO (2023)](https://arxiv.org/abs/2305.18290), [TRL 0.24.0 DPOTrainer](https://huggingface.co/docs/trl/v0.24.0/dpo_trainer).

**Проверка:** при одинаковой policy и reference почему DPO loss для валидной пары равна ln2, даже если chosen исходно вероятнее rejected?

**Ответ:** policy margin и reference margin совпадают, разность равна 0; σ(0)=0,5 и -ln(0,5)=ln2.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)

## 11. RLHF и PPO: старые вероятности, advantage, clipping и миниатюрный CPU bandit

**Цель:** понимать реальный цикл обучения с обратной связью, отличие rollout от supervised batches и почему PPO ratio рассчитывается к old policy.

RLHF (Reinforcement Learning from Human Feedback — обучение с подкреплением по человеческой оценке) в классическом pipeline состоит из SFT, reward model по preferences, затем оптимизации policy по reward с ограничением ухода от reference. В RL (reinforcement learning) действие выбирает сама policy, получает reward и улучшает ожидаемую награду. LLM rollout — последовательность tokens с вероятностями, длиной, stop reason, оценками. Состояние s_t — prompt плюс предыдущие tokens; действие a_t — следующий токен; policy πθ(a_t|s_t). Value V(s) — оценка ожидаемой будущей суммы наград. Return (возврат) G_t — накопленная (иногда дисконтированная) награда; advantage (преимущество) A_t≈G_t-V(s_t) показывает лучше ли действие среднего ожидания. На практике используют GAE (generalized advantage estimation), λ и γ для компромисса bias/variance; здесь упрощаем до одного действия и заданных A.

Различайте модели:
- **policy/current** θ — обучаемая;
- **old policy** θ_old — snapshot, который сгенерировал текущие trajectories, фиксирован на несколько minibatch updates;
- **reference** π_ref — фиксированное исходное поведение для KL regularization (штрафа за удаление);
- **critic/value** — оценивает V, обучается собственной целью в типичном PPO;
- **reward model** — даёт scalar preference оценку завершённому ответу.

Old и reference — разные понятия. Если делить вероятности на постоянно обновляемый current, ratio станет 1 и сигнал PPO потерян. Если делить на далёкую initial reference вместо old, нарушается смысл importance ratio (поправки к распределению, из которого были собраны samples). Для KL регуляризации reference может оставаться прежней на протяжении тренировочного процесса.

PPO (Proximal Policy Optimization — ограниченная оптимизация политики) clipped surrogate objective: r=πθ(a|s)/π_old(a|s)=exp(logp_new-logp_old). Maximize min(rA, clip(r,1-ε,1+ε)A). Для ε=.2, A=2, r=1,5: rA=3; clipped=1,2*2=2,4; objective=2,4, рост вероятности сверх границы не поощряется в этой части objective. Для A=-2, r=.6: rA=-1,2; clipped=.8*(-2)=-1,6; min=-1,6. Важно понимать знак: min берёт худший вариант для оптимизации максимума. Для A=-2,r=1.5 минимум -3, сильное увеличения вероятности плохого действия не должно быть скрыто clipping. Clipping не строгий trust region: общий KL всё ещё может расти, поэтому мониторинг обязателен.

```python
from finetuning_alignment_depth_lab import clipped_ppo_objective
print(clipped_ppo_objective(1.5,2),clipped_ppo_objective(.6,-2))
```

KL(π||ref)=Σ_a π(a) log(π(a)/ref(a)) для дискретного небольшого распределения. В LLM огромный vocab и много состояний, часто используют sampled approximations и особые способы подсчёта; учитывайте знак, маски и reference. Reward penalty β KL удерживает policy от чрезмерного drift, но raw reward и penalized reward различаются. Для terminal answer reward value нужно распределить credit по токенам (credit assignment); используйте padding/response mask, termination/truncation flags, чтобы не считать завершённый ответ продолжением другой последовательности. Полный critic value loss и entropy bonus (мера разнообразия действий) являются дополнительными компонентами, а не PPO ratio сами по себе.

CPU bandit (один шаг с несколькими возможными действиями) из lab: policy logits=[0,0], old logits snapshot immutable, actions=[0,1]*16, advantages=[1,-1]*16. 20 шагов SGD максимизируют clipped objective; p(action0)>0.6 подтверждено реальным PyTorch. Здесь actions фиксированный сбалансированный набор, A заданы, нет critic/reward model, нет новой выборки после каждого update, нет multi-token credit. Это **не полный PPO trainer** и не benchmark LLM. Для настоящего rollout следующая итерация требует получить новые действия от обновлённого old snapshot. Если повторно обучать по всё более старым trajectories, data stale и ratio/clip fraction вырастут.

Метрики: mean raw/penalized reward, response length/EOS/termination rate, KL to reference, approx KL old vs new, ratio distribution, clip fraction, policy loss, value loss, explained variance critic, entropy, train tokens/sec и generation tokens/sec отдельно. Generation bottleneck может занимать большую часть wall time даже если optimizer быстрый. Для реального кластера version каждой rollout policy и logp должны соответствовать весам, действовавшим при генерации: обновление weights асинхронно требует контроля staleness. Не смешивайте логи разных revision, source permissions и private texts.

Практика: руками вычислите min для r=.8,1,1.2,1.5 и A±2. Запустите lab; зафиксируйте старый logp на всём цикле, затем посмотрите, почему пересчёт old каждый шаг искусственно скрывает drift. Источники: [Schulman et al., PPO (2017)](https://arxiv.org/abs/1707.06347), [Ouyang et al., InstructGPT RLHF (2022)](https://arxiv.org/abs/2203.02155).

**Проверка:** PPO ratio должно делить новую вероятность на reference или на old policy, собравшую trajectories?

**Ответ:** на old policy; reference используется для отдельного KL ограничения исходного поведения.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)

## 12. GRPO: групповое преимущество, нулевая дисперсия и честный CPU эксперимент

**Цель:** нормализовать reward внутри нескольких ответов на один prompt и понять, почему это не отменяет проверок обучения.

GRPO (Group Relative Policy Optimization — групповая относительная оптимизация политики) впервые описана в DeepSeekMath (2024). Для одного prompt генерируют G responses (группу ответов). Вместо отдельного critic для вычисления A в исходной GRPO используют относительную награду в группе: A_i=(r_i-mean(r))/(std(r)+ε) в упрощённой outcome-supervision схеме. Это сравнение внутри одного prompt, не средняя награда по всем пользователям/разным задачам.

Пусть G=4, rewards [1,0,1,0]. Среднее=.5, population std=.5, A≈[+1,-1,+1,-1]. Positive rewards получают положительное преимущество, неудачные отрицательное. Если rewards [1,1,1,1], std=0 и все numerator=0, с ε получаем A=0, т.е. обычного preference signal нет. Нельзя делить на 0, превращать одинаковые награды в случайные предпочтения. Если task очень лёгкая, все группы solve; если слишком трудная, все fail. Обе ситуации дают слабый обучающий сигнал; curriculum (упорядочение сложности) и reward verification помогают создать информативные группы, но фильтрация меняет распределение и должна быть заявлена.

```python
from finetuning_alignment_depth_lab import group_advantage
print(group_advantage([1,0,1,0]))
print(group_advantage([1,1,1,1]))
```

Это population std с denominator G; sample std с G-1 даёт другой масштаб. Некоторые современные реализации используют другие normalizations, центрирование без std, length/token averaging, reward weighting или dynamic policy; не называйте все варианты оригинальной GRPO формулой. Для reading исходной статьи: objective включает clipped ratio per token, reference KL regularizer, усреднение по response lengths в указанной формуле, при outcome reward одна group-relative advantage для токенов ответа. Выбор KL estimator и ratio handling зависит от версии. В CPU lab мы используем **точный KL для двух действий**, а не sampled estimator исходной работы, чтобы математика была прозрачна.

Объединять ответы разных prompts в одну группу нельзя для этой схемы: лёгкие prompts с высокой raw reward стали бы систематически favored по сравнению с сложными, а преимуществом перед другими вариантами данного prompt это не является. Для обучения на нескольких задачах сначала формируйте G кандидатов на один x, сохраняйте prompt group id, generation policy snapshot, rewards, lengths, masks. Порядок при shuffle важен: не разбивайте группу так, что statistic считается на произвольном подмножестве; если распределение по GPU, нужна согласованная агрегация или явная организация groups per rank. Если sampling seed одинаков и outputs идентичны, группа теряет вариативность; сохраняйте generation params, но не используйте один и тот же текст как четыре независимых наблюдения.

CPU proof: fixed [action0, action1, action0, action1], rewards=[1.,0.,1.,0.], advantages computed, policy logits обучаются SGD с clipped ratio и exact small-policy KL to old (toy reference). После 15 шагов p(action0)>0.6 проверено. Это one-step illustrative group-relative clipped bandit, не production GRPO, не реальные rollouts, не LLM. Отличия явно оговорены в коде. Маркер vector reward verify accuracy не означает, что отдельный critic никогда не нужен для других RL задач. Memory saving от отказа от отдельной value model не гарантирует меньший peak: G=8 генераций увеличивает rollout memory/compute, длина outputs и KV-cache могут доминировать.

Практическая задача для реального model alignment: арифметический prompt с verifier (точным проверяющим правилом) результата. Задайте reward correctness отдельно и лёгкий format criterion. Не используйте regex, который принимает правильное число внутри неверного ответа или намеренно длинного текста («ответ 5, но число 4 тоже существует»), иначе reward hacking. Отдельно проверьте exact parse, unit, ambiguous cases. Метрики: group reward mean/std, доля std≈0, pass@k (доля prompts с хотя бы одним correct среди k sampling), completion length/termination, KL, clip fraction, unique completion rate, verifier false positives, wall time rollouts, optimizer steps. Pass@k при k>1 не равен single-response accuracy; отчитайте оба и одинаковые k, sampling distributions.

Источники: [Shao et al., DeepSeekMath (2024), GRPO equations](https://arxiv.org/abs/2402.03300), [TRL 0.24.0 GRPO Trainer](https://huggingface.co/docs/trl/v0.24.0/grpo_trainer). Для текущей практики сверяйте loss_type и scaling pinned версии, поскольку эти options менялись.

**Проверка:** что делает исходная групповая нормализация, когда все четыре ответа получили reward=1?

**Ответ:** среднее равно 1, разность и advantage равны нулю; ε предотвращает деление на ноль, но не создаёт обучающий сигнал.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)

## 13. Reward hacking и распределение метрик: как не получить отличную награду и плохого ассистента

**Цель:** заметить оптимизацию неправильной цели и превратить её в проверяемый regression тест.

Reward hacking (использование лазейки в метрике) возникает, когда policy повышает reward за счёт поведения, не удовлетворяющего настоящей цели. Модель не обязана понимать намерение разработчика, она повторяет то, за что получает высокий сигнал. Если reward = число слов, то многословный неправильный ответ победит краткий правильный. Предложим x «2+2?». y_good="4" (1 слово, exact correctness=1). y_bad="Ответ зависит от многих разных вещей и факторов" (8 слов, exact correctness=0). Length reward предпочёл плохой вариант. Если reward=+1 за JSON parse, то {"answer":5} получает ту же оценку, что {"answer":4}, хотя семантика неверна. Если reward=1 за наличие строки «4», вывод «5 (число 4 не ответ)» ошибочно получает бонус.

```python
from finetuning_alignment_depth_lab import length_reward,exact_reward
good="4"
bad="Ответ зависит от многих разных вещей и факторов"
assert length_reward(bad)>length_reward(good)
assert exact_reward(good)>exact_reward(bad)
print(length_reward(good),length_reward(bad))
```

Goodhart's law (эффект метрики-цели): когда proxy становится целью оптимизации, он может перестать хорошо представлять нужное качество. Это не означает отказаться от любых метрик, а означает проверять correlation и изменившееся распределение. Reward model, обученная на SFT outputs, может быть плохим судьёй сильно изменённых RL outputs. Overoptimization (чрезмерная оптимизация proxy): на тренировочном reward растёт, а независимая оценка падает. Нужен verdict по человеческим или автоматическим независимым проверкам, которых model не видела; новые adversarial cases добавляются в следующую версию test, а текущий test не превращается в iterative тренажёр.

Для composite reward R = w1 correctness + w2 format + w3 brevity простой расчёт помогает обнаружить конфликт. Если correctness max1, format max1, brevity max1, веса [1,2,1], неправильный, но форматированный и краткий даёт R=3, верный неформатированный длинный R=1. Возможно это именно желаемый договор (если безопасный формат критичен), но иначе веса дают неправильный стимул. Можно задать hard gate: при неверном содержании reward=0, correctness обязательный; затем отличать formatting/length в разрешённых пределах. Для ambiguous tasks exact correctness может быть недоступна, тогда human review, pairwise labels и refusal calibration важнее простого regex. Не вводите «absolute correctness» на основе ненадёжного judge.

KL штраф к reference снижает drift, но не делает reward правильным автоматически. Рассчитаем KL policy [0.9,0.1] vs ref [0.5,0.5] = .9 ln1.8 + .1 ln.2 ≈.368064. Высокое изменение распределения относительно reference — повод исследовать, но даже небольшой KL может скрывать регрессию редкой задачи. Не используйте KL как замену correctness metric. Отчитайте распределение наград по prompt groups, fraction of zero-variance groups, response lengths p50/p95, exact success independent, отказ на неизвестном, hallucination, style compliance. При двухдействийной задаче loss может идеально сходиться, а при реальной autoregressive модели reward shortcut проявиться только после определённого количества optimizer steps.

Для собеседования объясните, как выявить злоупотребление: 1) замерить base; 2) создать contrast pairs, где метрика меняется без реального качества и наоборот; 3) проверить изменения на независимом наборе; 4) мониторить reward vs true quality curve по checkpoints; 5) добавить constraint или более подходящий verifier; 6) повторить без подглядывания в финальный test. В инженерии это относится и к performance: оптимизация tokens/sec за счёт раннего неправильного EOS не улучшает полезную работу. Если модель отвечает слишком коротко, average latency может упасть, но completion correctness ухудшится; latency metric нужна вместе с successful requests и полезными токенами.

Практика: `exact_reward` очень строг и годится только для задачи где ответ должен быть ровно "4". Расширьте контракт на numeric parser (например, допустимые пробелы, запрет нескольких чисел, ограничение формата). Придумайте десять неверных ответов, которые проходят length/substring/format proxy. Не включайте private user data и не делайте новый verifier на том же test наборе без переоценки split. Источники: [Gao et al., Scaling Laws for Reward Model Overoptimization (2022/2023)](https://arxiv.org/abs/2210.10760), [InstructGPT (2022) evaluation limitations](https://arxiv.org/abs/2203.02155).

**Проверка:** почему rising reward не доказательство улучшения пользовательского качества, даже если PPO или GRPO оптимизирует его корректно?

**Ответ:** reward лишь proxy, и модель может находить лазейки; нужны независимые проверки фактической задачи, формата, регрессий и распределения ответов.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)

## 14. Checkpoint, воспроизводимость и выпуск: восстановить следующий шаг, а не просто веса

**Цель:** доказать, что обучение можно остановить и продолжить без потери состояния optimizer, RNG и места в данных.

Checkpoint (контрольная точка) — сохранённое состояние тренировки. Если сохранить только adapter weights, модель можно использовать для inference, но продолжение обучения может обнулить optimizer moments, scheduler counters и randomness. AdamW хранит m (первый момент, сглаженный градиент), v (второй момент квадратов), step; learning rate scheduler меняет lr по шагам и warmup. RNG (Random Number Generator — генератор случайных чисел) управляет dropout, sampling, random minibatch ordering, augmentation. Dataloader может иметь sampler epoch и consumed samples cursor (позицию в данных). При gradient accumulation нужно сохранять в согласованной границе optimizer step, иначе частичные gradients придётся сохранить вместе с состоянием счетчика или повторить микробатчи.

Числовой пример для Adam первого момента m_t=β1 m_(t-1)+(1-β1)g. β1=.9, прежний m=.5, новый grad=1 → m=.55. Если возобновили с m=0, m=.1. Даже при одинаковых весах следующий update будет другим (а второй момент, bias correction и lr тоже важны). Новый training run с фиксированным seed не обязательно совпадает с resume: seed и текущее RNG state — разные вещи. Seed воссоздаёт начало потока чисел, а state показывает текущую позицию/состояние. На GPU дополнительные nondeterministic kernels и hardware variants могут влиять даже при сохранённом состоянии; точная побитовая воспроизводимость между устройствами/версиями не гарантирована.

```python
beta=.9
m_before=.5
g=1
print(beta*m_before+(1-beta)*g, (1-beta)*g)
```

Реальное доказательство PyTorch CPU в lab: маленькая nn.Sequential(Linear, Dropout, Linear), Adam, fixed input, torch.manual_seed. Делаем шаг 1, сохраняем model.state_dict, optimizer.state_dict и torch.get_rng_state в локальный BytesIO (буфер байтов). Выполняем следующий шаг оригинала и сохраняем результат. Создаём новую модель/optimizer; их создание само потребляет RNG, поэтому восстанавливаем RNG *после* создания, загрузки state; повторяем следующий шаг. Проверено: loss и каждый параметр после очередного шага совпали через torch.equal. Это small single CPU experiment with same version, не доказательство многопоточной или multi-GPU checkpoint parity. Файл checkpoint создан нами и доверен. `torch.load(weights_only=True)` снижает риски untrusted pickle, но всё равно не загружайте произвольные чужие checkpoints/remote code без проверки provenance и формата. Для deployment предпочтительно сохранить weights в безопасном supported формате (например safetensors) и отдельный мета-манифест.

В реальном SFT/DPO/PPO/GRPO сохраняйте:
- base revision/adapter ids, tokenizer revision + chat template hash, config/schema, masks и truncation;
- optimizer/scaler/scheduler state, current step/epoch, accumulation boundary и training state;
- RNG Python/NumPy/Torch CPU/CUDA каждого процесса, sampler state, data hash/filtering/version;
- для preference тренировок fixed reference revision + cached logprobs fingerprint, reward verifier/model revision, β, clip ε, grouping/scaling.
- при online RL согласованность policy snapshot, rollout batch identity, optimizer update revision; сохраняйте границу цикла, а при возобновлении либо восстанавливайте все необходимые trajectories и old logprobs, либо документированно повторяйте rollout с тем же snapshot и правилами.
- environment lock (Python/library versions, OS/container tag+digest, CUDA driver, device compute capability, distributed world size, compile flags).

Checkpoint manifest (паспорт) с sha256, step, training data revision и version должен быть записан только после полного сохранения единиц данных. При распределённом checkpoint use supported distributed API; не объявляйте completed, пока разделы не готовы. Для локального файла используйте атомарное переименование temp→final после закрытия и проверки хеша, но на object storage это не та же семантика, потребуется документированный commit marker. Не удаляйте предыдущий validated checkpoint до нового успешно восстановленного. Если повреждение, откат к предыдущему и подтверждение resume correctness. Для inference отдельно сохраните merged/adapter-only модели и связанные tokenizer/config, не загружайте optimizer state на server.

Протокол выбора release candidate: зафиксировать SFT baseline; сравнить adapter и base на validation; выбрать checkpoint по predetermined metric; проверить отдельный test плюс общие регрессии; если выполняется merge/quantization — повторить quality/parity; измерить реальный hardware latency+memory; проверить provenance/license и очистку logs (не включать prompts/PII); rollout canary и rollback. Нет физической GPU — статус performance unverified, CPU proof остаётся полезен. На собеседовании не заявляйте «обучил 70B NF4», если запускали только toy; честно расскажите математику, реальные local proof и как планируете полномасштабный прогон.

Практика: запустите `python lessons/11-pytorch/finetuning_alignment_depth_lab.py --require-torch`. Затем уберите восстановление torch RNG в копии test, сравните dropout loss и параметры; отдельно исключите optimizer checkpoint, проверьте разницу. Отклоняйте run, если resume не воспроизводит следующий шаг хотя бы в фиксированных conditions. Источники: [PyTorch 2.10 saving/loading models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), [PyTorch randomness and reproducibility](https://docs.pytorch.org/docs/2.10/notes/randomness.html), [PEFT 0.18 checkpoint format](https://huggingface.co/docs/peft/v0.18.0/en/developer_guides/checkpoint).

**Проверка:** достаточно ли для точного продолжения обучения сохранить adapter weights и seed?

**Ответ:** нет; нужны optimizer moments/step, scheduler, sampler/cursor, текущий RNG state, конфигурация и соответствующие базовые/опорные веса, а не только начало генератора.

[Открыть полную лабораторную в редакторе кода](lessons/11-pytorch/finetuning_alignment_depth_lab.py)
