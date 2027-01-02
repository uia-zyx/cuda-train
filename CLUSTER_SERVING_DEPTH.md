# LLM в кластере: практическое развёртывание от контейнера до GPU-пула

Это отдельный маршрут о Kubernetes и эксплуатации inference-сервера. Предварительно пройдите CUDA Runtime, базовый инференс и SLO. Здесь не обучаем модель распределённо: строим инфраструктуру, в которой уже подготовленные веса обслуживают запросы. [Конфиги с требованиями](lessons/14-serving/CLUSTER_CONFIG_README.md): [worker](lessons/14-serving/gpu-worker.yaml), [HPA](lessons/14-serving/gpu-hpa.yaml), [правило Adapter](lessons/14-serving/prometheus-adapter-rules.yaml) — шаблоны, а не утверждение, что кластер запущен. Для Kubernetes-примеров ориентир API Kubernetes 1.34 и NVIDIA GPU Operator 25.9.2; сверяйте поддерживаемые комбинации перед установкой. Примеры CPU-симуляции запускаются без GPU: `python3 lessons/14-serving/cluster_serving_lab.py`, HTTP-имитация отдельно по инструкции урока 5.

## 01. Один контейнер: кто на самом деле управляет GPU

Контейнер — процесс в изолированном окружении, а не виртуальная видеокарта. Драйвер NVIDIA работает на хосте. NVIDIA Container Toolkit обеспечивает доступ контейнера к нужному устройству и совместимым библиотекам. CUDA Toolkit внутри образа содержит библиотеки/инструменты нужной версии. Один лишь установленный CUDA Toolkit не даёт доступ к железу.

Начните с машины с NVIDIA GPU и совместимым драйвером. Docker должен быть установлен вместе с настроенным NVIDIA Container Toolkit. Выполните локально:

```bash
nvidia-smi
docker run --rm --gpus all \
  nvidia/cuda:13.5.0-devel-ubuntu24.04 nvidia-smi
```

`--rm` удаляет завершившийся временный контейнер; `--gpus all` разрешает ему доступ ко всем выделяемым GPU хоста. Тег образа — пример CUDA 13.5 для новых GPU с совместимым драйвером (см. [уроки CUDA 13.5](CUDA_13_5.md)); для более старого драйвера используйте совместимую [CUDA Dev среду](docker/README.md); проверьте доступность и требования минимального драйвера в таблице совместимости NVIDIA, для воспроизводимости сохраните digest. На реальном сервере выдавайте ограниченный набор конкретных GPU, а не all по умолчанию. Внутренний `nvidia-smi` доказывает видимость GPU через NVML, но не полноценную работоспособность конкретного ядра CUDA, dtype или LLM.

Далее для выбранного inference-движка отдельно проверяем загрузку весов, выполнение минимального запроса, корректность device/dtype, свободную память и завершение без ошибок. Docker-образ должен содержать приложение и библиотеки; токены доступа и веса огромных моделей не следует встраивать в каждый слой.

Источники: [NVIDIA Container Toolkit, sample workload](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html), [CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/).

## 02. Pod, Deployment, Service: переход с Docker на Kubernetes

### 2.1. Почему одного Docker недостаточно?

Представь два компьютера с видеокартами. На одном мы запускаем контейнер с сервером модели. Если компьютер выключился, Docker на другом компьютере сам не узнает, что нужно запустить такую же программу. Если приходит много клиентов, кто решает, сколько копий сервера должно работать и куда направлять запрос?

**Кластер** — несколько компьютеров, которыми управляют как одной системой. **Kubernetes** (куберне́тес, часто K8s: между K и s восемь букв) появился в 2014 году как открытая система управления контейнерными приложениями, чтобы автоматизировать такое размещение и восстановление. Это не библиотека CUDA и не ускоритель вычислений. Он помогает организовать работу программ на доступных ресурсах.

### 2.2. Три понятия на маленькой схеме

![Deployment поддерживает копии, Service направляет запросы готовым Pod](docs/diagrams/clarity-cluster-service.svg)

- **Node** (ноуд, узел) — компьютер или виртуальная машина, где запускают работу. У него есть CPU, RAM, возможно GPU.
- **Pod** (под) — единица работы на одном узле. Обычно это контейнер сервера модели, иногда вместе со вспомогательными контейнерами. Все контейнеры одного Pod размещены на одном узле; Pod никогда не делится между компьютерами.
- **Deployment** (диплоймент, развёртывание) — описание того, сколько одинаковых копий нужно поддерживать и как обновлять их. При `replicas: 2` контроллер через ReplicaSet старается поддерживать две копии Pod по шаблону. Если одна пропала, создаёт замену. Это не моментальная гарантия двух готовых копий.
- **Service** (сервис) — стабильное сетевое имя и адрес для набора подходящих Pod. Их адреса могут изменяться, клиенту не нужно вручную искать новую копию.
- **Метка** (`label`, лэйбл) — маленькая запись «ключ: значение» на объекте, например `app: llm-worker`. **Selector** (селектор, выбор по меткам) — правило, какие объекты подходят. Не маршрутизатор по содержанию запроса.

#### Кто следит за состоянием?

Control plane (управляющая часть кластера) хранит и согласовывает желаемое состояние. kube-scheduler (планировщик) выбирает узел для ещё не назначенного Pod с учётом ресурсов и правил. kubelet (служба на узле) обеспечивает запуск и проверки контейнеров. Контроллеры повторяют сравнение «как должно быть» и «как сейчас», чтобы различие уменьшалось. Этот процесс называют reconciliation (согласование состояния).

### 2.3. Сначала мини-пример отбора

Есть два готовых сервера с правильной меткой, один загружается, а ещё один принадлежит другому приложению. Из четырёх выбираем только два. Это упрощённая логика обычного Service с селектором и без публикации неготовых адресов. Настоящие EndpointSlice хранят также состояние завершения и готовности; распространение обновлений занимает время.

```python
pods = [
    {"name": "A", "app": "llm", "ready": True},
    {"name": "B", "app": "llm", "ready": False},
    {"name": "C", "app": "llm", "ready": True},
    {"name": "D", "app": "other", "ready": True},
]
backends = []
for pod in pods:
    if pod["app"] == "llm" and pod["ready"]:
        backends.append(pod["name"])
print(backends)
```

`pods` — список записей-словарей; `name` — имя копии, `app` — метка приложения, `ready` — готовность (`True` значит да, `False` нет). `backends` — список подходящих исполнителей, сначала пустой. `for pod in pods` перебирает записи по очереди. `pod["app"]` достаёт значение по имени ключа. `==` проверяет равенство, `and` требует истинности обоих условий. `append` добавляет имя в конец списка; `print` выводит результат `['A', 'C']`. Попробуй сделать B готовым, а C неготовым: должен получиться `['A', 'B']`.

### 2.4. Тот же принцип в настоящем YAML

YAML (ямл) — текстовый формат записи настроек. Отступы пробелами показывают вложенность. Kubernetes читает эти поля как описание желаемого состояния:

```yaml
apiVersion: v1
kind: Service
metadata:
  name: llm-worker
  namespace: llm-lab
spec:
  selector:
    app: llm-worker
  ports:
    - name: http
      port: 8080
      targetPort: http
  type: ClusterIP
```

- `apiVersion` — версия интерфейса описания этого вида объекта; `kind` — вид объекта; `metadata` — сведения об имени и области (`namespace`, логическое пространство имён).
- `spec` — нужная конфигурация; `selector` — метки Pod, по которым выбирают серверы; `ports` — список сетевых портов, дефис открывает элемент списка.
- `port` — номер, по которому к Service обращается клиент. `targetPort: http` — ссылка на порт с именем `http` в контейнере; это не магическое число, имя должно совпасть с определением порта. `ClusterIP` — внутренний адрес кластера. Внешнему клиенту нужен настроенный gateway с проверкой доступа и TLS, не случайный публичный порт.

[Полный пример Deployment](lessons/14-serving/gpu-worker.yaml) поддерживает два взаимозаменяемых worker, каждый просит один GPU. Это **две самостоятельные копии модели**, а не разделение её весов на два GPU. Для модели, требующей нескольких GPU одновременно, один worker просит нужное число устройств и движок реально настроен на multi-GPU.

На настроенном учебном Kubernetes с правом чтения: `kubectl get nodes` — посмотреть узлы. `kubectl` — программа управления через интерфейс Kubernetes. `get` означает получить, `nodes` — узлы. `kubectl -n llm-lab get pods -l app=llm-worker` — вывести Pod указанного пространства (`-n`) с выбранной меткой (`-l`). Если Service уже запущен, локальная диагностика: `kubectl -n llm-lab port-forward svc/llm-worker 8080:8080` — временно связать локальный порт 8080 с портом Service 8080. Не открывает автоматически интернет-доступ. Service обычно распределяет соединения, а не измеряет очередь LLM; повторные запросы внутри одного соединения могут остаться на одном backend.

**Проверь себя:** если A пропал, кто создаст замену? Deployment/ReplicaSet. Кто позволит клиенту сохранить прежнее имя? Service. Кто выбирает узел? kube-scheduler.

Источники: [история проекта Kubernetes](https://kubernetes.io/docs/concepts/overview/), [Kubernetes 1.34 Workloads](https://v1-34.docs.kubernetes.io/docs/concepts/workloads/), [Services](https://v1-34.docs.kubernetes.io/docs/concepts/services-networking/service/), [EndpointSlices](https://v1-34.docs.kubernetes.io/docs/concepts/services-networking/endpoint-slices/).

## 03. GPU Device Plugin: ресурс nvidia.com/gpu и видимость устройств

Администратор узлов ставит совместимый драйвер и GPU device plugin. Plugin регистрируется в kubelet и публикует GPU как extended resource. GPU Operator может управлять драйвером, toolkit, plugin и telemetry, если такая конфигурация поддерживается. Не устанавливайте параллельно два конкурирующих стека вручную и через Operator.

```yaml
resources:
  requests:
    cpu: "2"
    memory: 8Gi
    nvidia.com/gpu: "1"
  limits:
    memory: 16Gi
    nvidia.com/gpu: "1"
```

`requests` участвуют в выборе node; `limits` задают предел ресурса. Для GPU расширенного ресурса request должен быть равен limit, можно указать только limit и получить равный request. GPU — целое число устройств/инстансов по опубликованной модели ресурса, не процент VRAM. Memory в Kubernetes здесь означает CPU RAM (не GPU VRAM); CPU в примере без верхнего limit, чтобы не ввести ненужный throttling, но под запросом 2 ядра всё равно учитываются scheduler.

Диагностика:

```bash
kubectl get nodes -o 'custom-columns=NODE:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'
kubectl describe node <gpu-node>
kubectl -n gpu-operator get pods
```

Первый вывод allocatable — общая пригодная планировщику ёмкость, не оставшееся свободное количество. Частично выделенные устройства смотрите в Allocated resources и на существующих Pod. Namespace Operator может отличаться. Если выбрана стратегия MIG, имена GPU ресурсов могут быть другими: используйте реально опубликованные ключи, не придумывайте названия.

Источник: [Kubernetes 1.34 Schedule GPUs](https://v1-34.docs.kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/), [NVIDIA GPU Operator 25.9.2](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/25.9.2/index.html).

## 04. GPU-пулы и placement: размещаем нужную модель на подходящем железе

Node label — метка узла, например `llm.example.com/pool=ampere`, которую выставляет администратор. Node selector жёстко ограничивает допустимые узлы. Taint не даёт непредназначенному workload садиться на специализированный узел; toleration означает лишь разрешение игнорировать конкретный taint, не обязательство выбрать узел. Не выставляйте labels про GPU без проверки железа.

```yaml
nodeSelector:
  llm.example.com/pool: ampere
tolerations:
  - key: dedicated
    operator: Equal
    value: llm
    effect: NoSchedule
topologySpreadConstraints:
  - maxSkew: 1
    topologyKey: kubernetes.io/hostname
    whenUnsatisfiable: ScheduleAnyway
    labelSelector:
      matchLabels:
        app: llm-worker
```

`maxSkew=1` — желаемая разбежка количества подходящих Pod между доменами. `ScheduleAnyway` мягко предпочитает распределять Pod по узлам; не гарантирует отдельный node каждому. `DoNotSchedule` может вызывать Pending при дефиците ресурсов: применяйте, если действительно нужна строгая граница. Для HA проверьте фактическое размещение и доступность при падении одного узла.

Placement Kubernetes не гарантирует быстрый GPU-to-GPU транспорт. Два GPU одного node могут иметь разные NUMA/PCIe пути; проверяйте `nvidia-smi topo -m` на хосте и фактическую latency/throughput. Multi-node inference дополнительно требует настроенной сети, коллективов и подходящего оркестратора движка. Deployment с replicas=2 сам это не делает.

Источники: [Kubernetes 1.34 Assigning Pods to Nodes](https://v1-34.docs.kubernetes.io/docs/concepts/scheduling-eviction/assign-pod-node/), [Topology Spread Constraints](https://v1-34.docs.kubernetes.io/docs/concepts/scheduling-eviction/topology-spread-constraints/).

## 05. Startup, readiness, liveness: три разных проверки

### 5.1. Запущен ≠ готов

Допустим, ты включил компьютер. Он уже работает, но рабочий стол ещё не появился. Сервер модели похож: процесс запущен, затем читает веса, выделяет память, прогревает вычисления. Если послать запрос слишком рано, он не сможет ответить. А если процесс навсегда завис, иногда нужно его перезапустить.

![Три проверки в разные моменты жизни Pod](docs/diagrams/clarity-cluster-probes.svg)

Kubernetes специально разделяет три вопроса. Probe (проб, проверка) — периодическое обращение к контейнеру, например короткий HTTP-запрос:

- **Startup probe** (стартап, запуск): «первичная подготовка завершилась?» До первого успеха остальные две проверки не выполняются. Если много раз не удалась, контейнер перезапускается согласно политике.
- **Readiness probe** (рэдинэс, готовность): «можно ли принимать новые запросы?» Неудача убирает Pod из обычной маршрутизации Service после обновления состояния. Программа продолжает работать; её не убивают только за неготовность.
- **Liveness probe** (лайвнэс, жизнеспособность): «процесс вообще способен продолжать работу?» Устойчивый провал вызывает перезапуск контейнера. Перегрузка очереди сама по себе не доказывает необратимое зависание.

#### Как это выглядит во времени?

В учебном примере старт начинается в 0 с, веса готовы в 30 с. Между 0 и 30 секундами startup ещё не успешна. После 30 секунд готовый сервер обслуживает запросы. В 50 с оператор выводит сервер из обслуживания (`drain`, дожидаемся текущих запросов): readiness уже неуспешна, но процесс не завис. В 70 с обнаружено необратимое зависание: только после заданного числа неудачных проверок liveness возможен перезапуск. Точные моменты зависят от интервала, тайм-аутов и обработки состояния.

### 5.2. Проверим смысл на Python

```python
states = ["loading", "ready", "draining", "stuck"]
for state in states:
    startup = state != "loading"
    ready = state == "ready" if startup else None
    live = state != "stuck" if startup else None
    print(state, startup, ready, live)
```

`states` — учебный список отдельных состояний; `state` получает очередное слово. `startup` — булево значение завершения первоначального старта; `!=` значит «не равно». Запись `A if условие else B` выбирает значение: A при истинном условии, иначе B. `None` означает отсутствующее значение: проверка пока не производится. `ready` — возможность принимать запрос; `live` — жизнеспособность. `print` выводит четыре поля. Это модель отдельных состояний после условных проверок, **не** реальная реализация kubelet, она не учитывает накопленные ошибки и задержку.

Вывод:

```text
loading False None None
ready True True True
draining True False True
stuck True False False
```

Почему при `draining` последнее значение `True`? Программа продолжает работать и завершает уже полученные задачи. При `stuck` startup остаётся `True`, потому что она однажды завершилась; этот сценарий не означает, что повторяется начальная загрузка.

### 5.3. Настоящий пример конфигурации

```yaml
startupProbe:
  httpGet: {path: /startup, port: http}
  periodSeconds: 10
  timeoutSeconds: 2
  failureThreshold: 120
readinessProbe:
  httpGet: {path: /ready, port: http}
  periodSeconds: 5
  timeoutSeconds: 2
  failureThreshold: 2
livenessProbe:
  httpGet: {path: /live, port: http}
  periodSeconds: 10
  timeoutSeconds: 2
  failureThreshold: 3
```

`httpGet` — выполнить HTTP GET; `path` — путь в URL, например `/ready`; `port` — имя настроенного порта. `periodSeconds` — период между проверками в секундах. `timeoutSeconds` — сколько ждать ответа одной проверки. `failureThreshold` — сколько последовательных провалов допускается до объявления неудачи. Поля каждой из трёх проверок независимы. 120×10=1200 секунд, или примерно 20 минут для startup. Это проектный бюджет, не точная гарантия длительности; задержка первой проверки, выполнение и планирование могут повлиять на время. HTTP 200 означает успех; HTTP-проверки обычно принимают код 200–399. 503 — сервис временно недоступен. `/ready` успешна после загрузки и прогрева модели, отказывает при drain; `/live` — дешёвая проверка процесса, не тяжёлая генерация LLM.

### 5.4. Практика и самопроверка

На компьютере (без CUDA): `python3 lessons/14-serving/cluster_serving_lab.py serve --port 8080 --warmup 3`. `serve` выбирает режим HTTP-сервера, `--port 8080` задаёт порт, `--warmup 3` имитирует три секунды подготовки. В другом терминале: `curl -i http://127.0.0.1:8080/ready`, затем повтори через 3 секунды; `curl -i http://127.0.0.1:8080/live`. `curl` отправляет HTTP-запрос, `-i` показывает также строку статуса и заголовки. `127.0.0.1` — этот же компьютер. Это только тест поведения HTTP, не запуск модели/GPU. В настоящем сервере используй подтверждённые endpoints движка или реализуй адаптированные проверки.

**Проверь себя:** вес ещё грузится — startup. Сервер работает, но временно не принимает новые задания — readiness. Необратимо завис — liveness. Почему не стоит перезапускать при высокой очереди? Дополнительное время загрузки снижает число доступных серверов и может усилить перегрузку.

Источники: [Kubernetes 1.34 probes](https://v1-34.docs.kubernetes.io/docs/concepts/workloads/pods/probes/), [официальный практический гайд](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/).

## 06. Graceful shutdown: перестаём принимать и дожидаемся работающих запросов

При удалении, rolling update или scale-down Pod получает сигнал завершения (обычно SIGTERM). Grace period даёт ограниченное время приложениям на выход. EndpointSlice помечает завершающийся Pod неготовым для обычной маршрутизации, но существующее TCP/streaming соединение и задержка распространения endpoint требуют явного drain.

Последовательность: начать drain, readiness=false (или прекращение маршрутизации из ingress), перестать принимать новые запросы, завершить уже допущенные до общего дедлайна либо корректно отменить, дождаться GPU-операций, освободить ресурсы, завершить процесс. `terminationGracePeriodSeconds: 90` — общий бюджет, включая preStop, не 90 после preStop. При исчерпании периода Kubernetes может принудительно убить процесс.

```yaml
terminationGracePeriodSeconds: 90
containers:
  - name: worker
    lifecycle:
      preStop:
        exec:
          command: ["/app/workerctl", "drain", "--wait-seconds", "10"]
```

Это условный hook: `workerctl` должен существовать именно в вашем образе и работать идемпотентно; не копируйте без него. Наш `gpu-worker.yaml` не требует выдуманный workerctl: приложение обязано поддерживать SIGTERM и drain. Если вы добавите preStop, установите для него ограничение времени. Модельный сервер может использовать иной механизм остановки; адаптируйте явным образом.

Обработчик SIGTERM должен достигать реального процесса (exec-form ENTRYPOINT, supervisor с корректной пересылкой сигналов). Локальное тестирование: запустите CPU lab, откройте запрос `curl -X POST -H 'Content-Type: application/json' -d '{"ticks":3}' http://127.0.0.1:8080/infer`, затем SIGTERM/ Ctrl-C. Lab имитирует ограниченную работу, а не CUDA drain; реальные streaming и GPU проверяются на стенде.

Источники: [Kubernetes 1.34 pod lifecycle and termination](https://v1-34.docs.kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/), [Container lifecycle hooks](https://v1-34.docs.kubernetes.io/docs/concepts/containers/container-lifecycle-hooks/).

## 07. Модели и кэш: как не скачать 40 ГБ на каждый рестарт

Образ контейнера содержит версии библиотек и программы. Model weight files могут храниться в объектах S3 совместимого хранилища, PVC или подготовленном локальном NVMe. PVC (PersistentVolumeClaim) запрашивает хранилище; PV (PersistentVolume) описывает реальный том. `emptyDir` сохраняется при рестарте контейнера внутри того же Pod, но исчезает при замене Pod. Node-local кэш ускоряет загрузку, однако падение node требует повторной подготовки.

Оценка: 2 Pod, каждый копирует 40 GiB через общий канал 1 GiB/s. Даже в идеале перенесём 80 GiB за 80 с; реальная сеть, распаковка, I/O и загрузка GPU увеличивают время. Если оба читают из подходящего общего хранилища напрямую, сетевой/дисковый канал всё ещё ограничен.

```yaml
volumeMounts:
  - name: model
    mountPath: /models
    readOnly: true
volumes:
  - name: model
    persistentVolumeClaim:
      claimName: llm-model-v1
      readOnly: true
```

Для нескольких узлов подберите read-many режим и совместимый storage driver: RWO не означает «единственный Pod» (может быть несколько на одном node), RWOP ограничивает один Pod, ROX/RWX зависят от backend и режима монтирования. PVC должен заранее существовать и содержать проверенные веса по digest/revision. Не разрешайте всем работающим Pod конкурентно скачивать одни и те же файлы в конечный путь. Подготовьте версию во временном месте, проверяйте checksum через доверенный manifest, публикуйте атомарно на совместимой FS. Только затем readiness может стать успешным. Токены скачивания храните отдельно, не в образе/командах, ограничивайте доступ.

Источник: [Kubernetes 1.34 Persistent Volumes](https://v1-34.docs.kubernetes.io/docs/concepts/storage/persistent-volumes/).

## 08. Целый GPU, MIG и time-slicing: границы изоляции

По умолчанию NVIDIA GPU extended resource соответствует устройству, отданному Pod. MIG на поддерживаемых моделях GPU создаёт аппаратно разделённые инстансы с определёнными ресурсами, включая memory isolation. Не вся GPU архитектура Ampere поддерживает MIG и не любая форма модели поместится в любой профиль. Например, проверяйте поддержку конкретной карты, а не только слово Ampere.

Time-slicing может опубликовать несколько логических реплик одного физического GPU. Если карта 48 GiB рекламирует четыре реплики, это **не гарантия 12 GiB каждому**: VRAM/fault isolation не эквивалентны MIG, соседи могут конкурировать. Число реплик не создаёт физической мощности и не гарантирует пропорционального compute share. DCGM-метрики per-container при time-slicing имеют ограничения.

```text
1 физический GPU
├─ эксклюзивный: один потребитель ресурса
├─ MIG (если поддерживается): аппаратные профили
└─ time-slicing: логические реплики, разделённая карта
```

На production LLM с предсказуемыми p95 и памятью начните с эксклюзивного GPU. Для маленьких совместимых задач MIG может быть полезен, но сравните пропускную способность, VRAM, ограничения interconnect и стабильность. Time-slicing уместен для доверенных процессов и умеренной нагрузки, только после измерений. Не меняйте MIG-профиль на node с активными задачами: это административная операция с возможной остановкой GPU workloads.

Источники: [GPU Operator 25.9.2 Time-Slicing](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/25.9.2/gpu-sharing.html), [GPU Operator MIG](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/25.9.2/gpu-operator-mig.html).

## 09. Prometheus и DCGM: две разные стороны наблюдения

DCGM Exporter собирает телеметрию GPU уровня устройства: загрузку, framebuffer memory, температуру, ошибки и др. Названия/единицы полей зависят от версии exporter и выбранной конфигурации. Prometheus — система сбора временных рядов. Приложение дополнительно публикует собственные метрики: queue depth или queued tokens, active requests, token count, histogram задержки, отказы и модель revision. Эти две группы дополняют друг друга.

Пример собственного gauge (текущее значение):

```text
# HELP llm_queued_tokens Tokens waiting in this worker's queue
# TYPE llm_queued_tokens gauge
llm_queued_tokens 2400
```

Сборщик должен добавить проверенные Kubernetes labels `namespace` и `pod`. Не используйте prompt или ID каждого запроса как label (огромная кардинальность и приватность). Если два exporter скрейпят один worker, не суммируйте дубли: выберите уникальную цель, например `max by(namespace,pod)(llm_queued_tokens)` для согласованного gauge одного worker. Для счётчиков добавляйте `rate(...[5m])`; для gauge rate не нужен.

В документации к вашей версии GPU stack найдите реальные имена метрик DCGM, посмотрите /metrics и значения. Для первичной диагностики измерьте GPU busy/utilization вместе с очередью и TTFT: высокий GPU busy может быть нормой, queue depth высока при дефиците ресурса, а низкая busy может объясняться загрузкой модели, I/O или CPU.

Источник: [NVIDIA DCGM Exporter](https://docs.nvidia.com/datacenter/dcgm/latest/installation/install-dcgm-exporter.html).

## 10. HPA и Prometheus Adapter: масштабируемся по токенам в очереди

### 10.1. Что означает масштабирование по очереди?

Две копии LLM обслуживают запросы. Если они не успевают, новые запросы ждут. Можно запустить дополнительные копии (если есть железо) и уменьшить нагрузку на каждую. Когда запросов мало, можно оставить меньше копий. Это горизонтальное масштабирование (добавление исполнителей), а не увеличение мощности одного компьютера.

**HPA** (эйч-пи-эй, Horizontal Pod Autoscaler) — контроллер Kubernetes для автоматического изменения числа реплик. Сам он не измеряет GPU и не раздаёт запросы. Получает метрику (измеряемую величину) о работе, сравнивает с целевой величиной и меняет желаемое число копий Deployment. **Prometheus** собирает метрики. **Adapter** (адаптер) переводит их в интерфейс показателей Kubernetes (`custom.metrics.k8s.io`), которым может воспользоваться HPA.

### 10.2. Считаем сначала руками

![Шесть тысяч токенов: расчёт пяти копий](docs/diagrams/clarity-cluster-hpa.svg)

Две реплики имеют в очереди 2400 и 3600 токенов. Один токен — условный фрагмент текста; здесь просто считаем их как единицы работы, а не точное время вычисления. Сумма 6000, среднее (2400+3600)/2=3000. Мы выбрали учебную цель **1200 токенов на копию**.

Отношение текущей нагрузки к цели 3000/1200=2.5. Это значит, что средняя очередь в 2.5 раза больше цели. Умножаем число нынешних копий 2 на 2.5: получаем 5. Если бы получилось 4.1, нужна пятая целая копия. `ceil` (сил, округление вверх) — ближайшее целое число, которое не меньше результата. Для всех известных метрик на текущих Pod упрощённое правило:

`desired = ceil(current_replicas × current_average / target_average)`.

`desired` — желаемое число, `current_replicas` — нынешнее число копий, `current_average` — средняя очередь сейчас, `target_average` — выбранная цель. Минимум 2, максимум 6: если формула даст 9, ограничиваем до 6. Если результат 1, сохраняем 2. На самом деле HPA учитывает пропущенные измерения, состояние Pod, допустимое отклонение (tolerance), стабилизацию, правила скорости изменения. Упрощение ниже не реализует ни одного такого механизма, оно показывает только арифметику при полностью известных измерениях.

```python
import math
queues = [2400, 3600]
target = 1200
current = len(queues)
average = sum(queues) / current
raw = math.ceil(current * average / target)
desired = max(2, min(6, raw))
print(average, raw, desired)
```

`math` — встроенный модуль математики; `queues` — список количеств ожидающих токенов; `target` — цель для одного Pod. `len` считает число элементов списка. `sum` складывает все числа. `/` — деление; `*` — умножение. `math.ceil` округляет вверх. `min(6, raw)` выбирает меньшее из 6 и сырого результата; `max(2, ...)` — большее из 2 и этого значения. `print` выводит `3000.0 5 5`. `.0` означает представление числа с плавающей точкой. Поставь очереди `[600,600]`: должно быть `600.0 1 2`; `[6000,6000]`: `6000.0 10 6`.

### 10.3. Как это записано в Kubernetes

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: llm-worker
  namespace: llm-lab
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: llm-worker
  minReplicas: 2
  maxReplicas: 6
  metrics:
    - type: Pods
      pods:
        metric: {name: llm_queued_tokens}
        target: {type: AverageValue, averageValue: "1200"}
```

`scaleTargetRef` — ссылка на управляемый объект; здесь Deployment с именем `llm-worker`. `minReplicas`/`maxReplicas` — границы количества. `metrics` — список показателей; `type: Pods` — метрика каждого Pod. `metric.name` — точное имя опубликованной метрики; `AverageValue` — среднее абсолютное значение на Pod, не процент. `averageValue: "1200"` — целевое среднее в единицах gauge (показатель текущего значения очереди). Кавычки представляют число в формате Kubernetes Quantity, не «1200%». [Полный gpu-hpa.yaml](lessons/14-serving/gpu-hpa.yaml) содержит ограничение снижения масштаба. [Правило адаптера](lessons/14-serving/prometheus-adapter-rules.yaml) — часть конфигурации уже установленного адаптера, не самостоятельный объект для `kubectl apply`.

### 10.4. Где проверять и почему нельзя обещать ровно 5 Pod

`kubectl get --raw /apis/custom.metrics.k8s.io/v1beta2` (если эта версия объявлена интерфейсом API) — запросить список доступных метрик через API напрямую; `--raw` возвращает исходный ответ. `kubectl -n llm-lab describe hpa llm-worker` — подробные сведения, включая текущее/желаемое число и условия. `Unknown` означает нет надёжного измерения, **не** нулевую очередь. HPA выполняет периодические пересчёты и может отложить изменение при небольших колебаниях. Если Pod требует долго загружать модель, новые копии не снимают нагрузку моментально. Цель 1200 — только учебная, подбирай её по реальным профилям запросов, TTFT, p95, свободной VRAM, ограничениям очереди. Не путай рост желаемого числа с появлением свободных физических GPU: следующая глава объясняет это отдельно.

Источники: [Kubernetes 1.34 HPA, алгоритм и условия](https://v1-34.docs.kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/), [Prometheus Adapter configuration](https://github.com/kubernetes-sigs/prometheus-adapter/blob/v0.12.0/docs/config.md).

## 11. GPU autoscaling: Pod Pending не означает, что масштабирование работает

### 11.1. Два разных типа нехватки ресурса

HPA меняет желаемое число Pod, но не создаёт физические видеокарты. Если рабочие узлы заполнены, новые Pod ещё не назначены на узел: состояние **Pending** (пэндинг, ожидает). Оно бывает и по другим причинам, например при получении образа; сначала выясняем причину через события.

![Два свободных GPU в разных узлах не образуют место для одного Pod на двух GPU](docs/diagrams/clarity-cluster-placement.svg)

Три узла имеют по два GPU. На пяти GPU работают пять копий модели. Свободна одна, если других GPU workloads нет. HPA запрашивает 8 копий: одна новая копия помещается, две ждут. Другой пример: в A свободна 1 GPU и в B свободна 1 GPU. Суммарно 2, но ни на одном узле нет двух; Pod с `requests=2` GPU не разместится. Один Pod не делится на разные узлы. Для распределённого исполнения на нескольких узлах необходимы несколько Pod и реально поддерживающий такую конфигурацию движок.

### 11.2. Проверь эту арифметику в браузере

```python
free = [1, 1]
need = 2
print(sum(free), max(free), max(free) >= need)
free = [2, 0]
print(sum(free), max(free), max(free) >= need)
```

`free` — список количества свободных GPU на каждом узле. `need` — число устройств для одного Pod. `sum` складывает свободные GPU по кластеру, `max` выбирает наибольшее число свободных устройств **на одном узле**. `>=` означает «больше или равно»; результат `True` или `False` говорит, хватает ли устройств хотя бы на одном узле. `print` сначала показывает `2 1 False`, затем `2 2 True`. Это необходимое условие в игрушечном примере, не полный Kubernetes scheduler: память, CPU, метки, политика, доступ к томам и топология тоже важны.

### 11.3. Что делает отдельный компонент для узлов?

Node autoscaler (автоматическое масштабирование узлов) помогает добавить компьютеры поддерживаемого GPU-пула, если есть доступные устройства, квоты и подходящие конфигурации провайдера. Это отдельный компонент, не HPA. На собственном сервере с двумя физическими GPU он не создаст третий. `kubectl -n llm-lab get pods` показывает состояния, `kubectl -n llm-lab describe pod <имя>` показывает события: `FailedScheduling` и `Insufficient nvidia.com/gpu` указывают на нехватку заявленного ресурса. `kubectl get nodes` показывает наличие узлов, не оставшиеся свободные GPU; смотрим также Allocated resources через `kubectl describe node <имя>`. Подставь реальные имена вместо угловых скобок.

#### Почему возникает задержка после масштабирования?

Cold start (холодный запуск) — время от запуска нового процесса до готовности обслуживать запросы. Если загрузка весов и инициализация занимают условные 5 минут, а всплеск запросов 20 секунд, новая копия не успеет помочь первому всплеску. Поэтому держим минимальный запас готовых серверов, измеряем время запуска, ограничиваем очереди, предварительно размещаем веса, используем корректный drain при уменьшении масштаба. Stabilization window (окно стабилизации) сглаживает резкие уменьшения числа реплик. Ручная или GitOps-настройка (управление конфигурацией из Git) не должна постоянно возвращать фиксированное число Pod, которому противодействует HPA.

**Самопроверка:** 3 узла: свободно `[1, 0, 2]`, одна копия требует 3 GPU. Она не помещается. Если требует два и других ограничений нет, подходит третий узел. Что если узлы физически закончились? Нужен запас, ограничение нового трафика или дополнительные реальные ресурсы, а не просто повышение `maxReplicas`.

Источник: [Kubernetes 1.34 Node Autoscaling](https://v1-34.docs.kubernetes.io/docs/concepts/cluster-administration/node-autoscaling/), [Schedule GPUs](https://v1-34.docs.kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/).

## 12. Rolling update и canary в настоящих Deployment

При RollingUpdate controller создаёт новую ревизию ReplicaSet и уменьшает старую. `maxSurge` — сколько дополнительных Pod можно одновременно создать относительно желаемого числа, `maxUnavailable` — сколько Pod допускается неготовыми во время обновления. Для 2 реплик, maxSurge=1, maxUnavailable=0 нужен третий GPU, если каждый Pod целиком занимает GPU и старые ещё работают.

```yaml
strategy:
  type: RollingUpdate
  rollingUpdate:
    maxSurge: 1
    maxUnavailable: 0
minReadySeconds: 30
progressDeadlineSeconds: 1800
```

`minReadySeconds` означает, что newly ready Pod должен оставаться готовым это время до доступности. Deadline сообщает о stalled rollout; Deployment сам не обещает автоматический безопасный rollback. При дефиците GPU такой rollout может остановиться; сначала обеспечьте запас ёмкости или согласуйте осознанное снижение доступности (другая стратегия), проверьте cold start.

Canary — отдельный Deployment и Service со своей version label; gateway/mesh распределяет заданную долю трафика. Replica count не гарантирует процент запросов, особенно streaming/affinity. Не добавляйте canary к selector обычного Service случайно. Поддержите стабильные ревизии для rollback, согласуйте workflow с HPA и PVC. Для реально запущенного шаблона: `kubectl -n llm-lab rollout status deployment/llm-worker`, `kubectl -n llm-lab rollout history deployment/llm-worker`; undo делайте только после проверки нужной ревизии, данных и права изменять окружение. PDB защищает от некоторых добровольных disruption, не от исчезновения node и не заменяет стратегию rollout.

Источник: [Kubernetes 1.34 Deployments](https://v1-34.docs.kubernetes.io/docs/concepts/workloads/controllers/deployment/).

## 13. Troubleshooting: от Pending до неправильных ответов

Не начинайте с увеличения лимитов или перезапуска всех узлов. Сначала найдите этап сбоя. Все гипотезы нужно проверять отдельно.

```bash
kubectl -n llm-lab get pods -o wide
kubectl -n llm-lab describe pod <pod>
kubectl -n llm-lab get events --sort-by=.lastTimestamp
kubectl -n llm-lab logs <pod> -c worker
kubectl -n llm-lab logs <pod> -c worker --previous
kubectl -n llm-lab get endpointslices
kubectl -n llm-lab describe hpa llm-worker
```

Pending: сначала события FailedScheduling, недостаток `nvidia.com/gpu`, selector/taints, PVC binding, cpu/memory. ImagePullBackOff: registry auth, image ref, сеть и digest. CrashLoopBackOff: смотрите прошлый exit и логи; проверяйте startup probe, missing lib, несовместимый драйвер. OOMKilled чаще говорит о CPU memory cgroup, CUDA OOM обычно виден в логах движка; не путайте эти ошибки. Running + NotReady: загрузка весов, readiness endpoint и Service selectors. HTTP 503: проверьте endpoints и очередь/ingress timeout. Плохое качество при стабильных 200: модель revision, tokenizer, template, dtype и контекст — это не scheduler проблема.

Работа с приватным production: логи могут содержать prompt/секреты; не экспортируйте их без разрешений и минимизации, пользуйтесь агрегатами и безопасными событиями. Выбирайте исправление после доказанной причины; одно изменение за раз. Наличие `nvidia-smi` в конкретном образе не гарантировано, exec диагностика требует разрешения, проверка физического GPU может потребовать отдельного smoke workload.

Источник: [Kubernetes 1.34 Debug running Pods](https://v1-34.docs.kubernetes.io/docs/tasks/debug/debug-application/debug-running-pod/).

## 14. Tenancy, квоты и локальный эксперимент с очередью

Namespace образует административную область, но сам по себе не граница безопасности. RBAC задаёт разрешения субъектов, NetworkPolicy ограничивает поддерживаемые сетевые потоки (нужен CNI с её реализацией), ResourceQuota ограничивает суммарные requests/limits namespace. GPU quota использует имя `requests.nvidia.com/gpu`, например 4. Для MIG — фактические опубликованные имена ресурсов. Учитывайте CPU RAM, диск и число Pod тоже.

```yaml
apiVersion: v1
kind: ResourceQuota
metadata:
  name: llm-quota
  namespace: llm-lab
spec:
  hard:
    requests.nvidia.com/gpu: "4"
    requests.cpu: "16"
    requests.memory: 64Gi
```

Квота — Kubernetes control, не tenant-level limit токенов. Последний задаёт API gateway/worker: проверенная identity, лимит очереди/active requests, budget tokens и приоритет. Не доверяйте tenant в пользовательском JSON. Кэш конфиденциальных контекстов должен быть изолирован отдельно, NetworkPolicy не контролирует содержимое LLM-ответа.

Эксперимент: [исходник лабораторной](lessons/14-serving/cluster_serving_lab.py), команда `python3 lessons/14-serving/cluster_serving_lab.py experiment` моделирует одинаковые synthetic arrivals для одного и двух worker, учитывает queued capacity и startup delay, считает завершения, отказы и p95 ожидания. При изменении числа worker сравнивайте одинаковую входную последовательность; добавьте всплеск и длинные задачи. Это детерминированная CPU discrete-event simulation, не benchmark GPU. Затем на разрешённом реальном тестовом кластере используйте согласованный load-generator и измерьте TTFT/TPOT, ошибки, queue gauge, startup duration, VRAM. Проверьте k8s manifests статически до apply, затем server dry run на существующем кластере; не утверждайте production readiness по одному учебному тесту.

Источники: [Kubernetes 1.34 Resource Quotas](https://v1-34.docs.kubernetes.io/docs/concepts/policy/resource-quotas/), [Network Policies](https://v1-34.docs.kubernetes.io/docs/concepts/services-networking/network-policies/).
