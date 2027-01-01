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

Pod — минимальная единица размещения процессов Kubernetes. Deployment поддерживает заданное количество взаимозаменяемых Pod и меняет их при обновлении. Service создаёт стабильное имя и адрес для набора подходящих Pod. Control plane хранит желаемое состояние, kube-scheduler выбирает node (узел), kubelet на узле запускает контейнеры.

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

`selector` связывает Service с Pod, имеющими соответствующую метку. `port` — порт у виртуального Service, `targetPort` — именованный порт контейнера. ClusterIP остаётся внутренним; наружу понадобится контролируемый gateway с auth/TLS, а не случайный публичный NodePort.

Пример Deployment из [gpu-worker.yaml](lessons/14-serving/gpu-worker.yaml) использует два контейнерных экземпляра одного worker, каждый просит один GPU. Это **две самостоятельные копии модели**, не распределение её весов на два GPU. Для модели, требующей нескольких GPU одновременно, один worker запрашивает соответствующее число GPU и движок реально настраивается на выбранный multi-GPU режим. Сам YAML не меняет архитектуру модели.

На настроенном Kubernetes с разрешением чтения сначала проверьте `kubectl get nodes`. Наличие узлов не равно наличию свободного GPU. Из локального компьютера имя Service обычно не доступно без маршрута; для диагностического доступа после запуска можно применить `kubectl -n llm-lab port-forward svc/llm-worker 8080:8080`.

Источник: [Kubernetes 1.34 Workloads](https://v1-34.docs.kubernetes.io/docs/concepts/workloads/), [Services](https://v1-34.docs.kubernetes.io/docs/concepts/services-networking/service/).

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

![Service направляет запрос только готовой реплике](docs/diagrams/cluster-readiness.svg)

Pod Running означает, что контейнер запущен, но модель ещё может читать веса или прогревать графы. Startup probe ждёт первичную инициализацию и блокирует остальные проверки до успеха. Readiness probe отвечает, можно ли направить новые запросы. Liveness probe проверяет, не застрял ли процесс безвозвратно; многократный провал вызывает перезапуск. Просто высокая очередь не должна автоматически превращаться в liveness failure.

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

120 попыток с шагом 10 с дают ориентировочно 20 мин на старт, не точную гарантию. Измерьте холодный старт на реальных весах и подстройте этот бюджет. `/ready` отвечает успехом только после загрузки и прогрева модели, отказывает при drain. `/live` — дешевая проверка процесса, не генерация тяжёлого ответа. В настоящем сервере недоступный backend должен корректно отражаться в health contract, не только «порт открыт».

Локальная демонстрация CPU: `python3 lessons/14-serving/cluster_serving_lab.py serve --port 8080 --warmup 3`. В другом терминале: `curl -i http://127.0.0.1:8080/ready`, повторить через 3 секунды; `curl -i http://127.0.0.1:8080/live`. Это тест семантики HTTP, а не запуск LLM или CUDA. Для реального worker реализуйте те же адаптированные endpoints либо используйте документированные endpoints выбранного inference-движка.

Источник: [Kubernetes 1.34 probes](https://v1-34.docs.kubernetes.io/docs/concepts/workloads/pods/probes/).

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

HPA (HorizontalPodAutoscaler) меняет число replicas через Kubernetes. Prometheus endpoint сам по себе HPA недоступен: нужен adapter, предоставляющий custom.metrics.k8s.io API. Файл [prometheus-adapter-rules.yaml](lessons/14-serving/prometheus-adapter-rules.yaml) — правило для конфигурации уже установленного Prometheus Adapter: оно сопоставляет метрики с namespace и Pod. Не применяйте его напрямую kubectl как самостоятельный объект.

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

`AverageValue` — цель на Pod в единицах gauge, 1200 ожидающих токенов. У 2 экземпляров в среднем 3000 токенов; упрощённый расчёт desired=ceil(2*3000/1200)=5. Реальный HPA учитывает Ready, пропущенные измерения, tolerance, stabilization и scaling policies. Не обещайте рост точно до 5 в каждый период.

Проверьте custom API после установки adapter администратором: `kubectl get --raw /apis/custom.metrics.k8s.io/v1beta2` (если эта версия объявлена discovery) и endpoint метрик в namespace. Затем `kubectl -n llm-lab describe hpa llm-worker` и conditions. Если metric unknown, отсутствие данных не является нулевой очередью.

Подбор цели 1200 не универсален. Нужен нагрузочный эксперимент: средний prompt, output, TTFT, очередь и VRAM. В [gpu-hpa.yaml](lessons/14-serving/gpu-hpa.yaml) снижение масштаба ограничено стабилизацией.

Источники: [Kubernetes 1.34 HPA](https://v1-34.docs.kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/), [Prometheus Adapter configuration](https://github.com/kubernetes-sigs/prometheus-adapter/blob/v0.12.0/docs/config.md).

## 11. GPU autoscaling: Pod Pending не означает, что масштабирование работает

HPA добавляет Pod, но не создаёт GPU. Если узлы заполнены, новые экземпляры Pending. Cluster/node autoscaler способен добавить узлы поддерживаемого GPU-пула, если есть квоты, деньги, доступные устройства и совместимые конфигурации; это отдельный инфраструктурный компонент.

Пример: 3 node по 2 GPU: всего 6 allocatable. Работают 5 Pod с request=1; свободна одна единица, если других GPU workloads нет. HPA увеличился с 5 до 8 — один новый Pod может занять остаток, два останутся Pending. Если каждому worker нужно 2 GPU, две свободные единицы на разных узлах не подходят одному Pod.

```text
node-a: 1 свободный GPU
node-b: 1 свободный GPU
Pod с requests=2 GPU: не помещается ни на один node
```

Cold start 2–10 минут может быть длиннее всплеска нагрузки. Держите минимальный запас ready worker, ограничивайте очередь и новые запросы, используйте предзагрузку весов, измеряйте loading time. Для снижения масштаба — stabilization window, разумная скорость удаления, drain backend; не убивайте GPU-генерации ради немедленной экономии. Резкие изменения размера кэша из-за удаления Pod ухудшают latency. HPA не должен конкурировать с ручным изменением replicas или GitOps, постоянно возвращающим фиксированное число. При управлении HPA конфиг желаемой нагрузки отдельно задаёт min/max.

Источник: [Kubernetes 1.34 Node Autoscaling](https://v1-34.docs.kubernetes.io/docs/concepts/cluster-administration/node-autoscaling/), [HPA algorithm](https://v1-34.docs.kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/).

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
