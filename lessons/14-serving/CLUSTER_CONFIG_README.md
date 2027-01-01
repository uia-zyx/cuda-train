# Конфигурации Kubernetes: лабораторный шаблон, не готовый hosted LLM

[gpu-worker.yaml](gpu-worker.yaml), [gpu-hpa.yaml](gpu-hpa.yaml), [prometheus-adapter-rules.yaml](prometheus-adapter-rules.yaml) соответствуют Kubernetes API 1.34. В `gpu-worker.yaml` преднамеренно используется несуществующий registry.example.invalid, чтобы случайное применение не запустило неизвестный образ. **До применения**:

1. Подготовьте Linux GPU nodes, драйвер, container toolkit и device plugin или совместимую конфигурацию GPU Operator. Сверьте support matrix GPU Operator 25.9.2.
2. Убедитесь в квотах и ресурсах. Нужны минимум два GPU для 2 replicas, третий для rolling update (maxSurge=1); HPA до 6 replicas требует ёмкость, а rollout при 6 — 7. Label узлов llm.example.com/pool=ampere задаётся администратором только после проверки. Допустимый taint dedicated=llm:NoSchedule — по необходимости.
3. Подготовьте PVC llm-model-v1, доступный выбранным node, с immutable проверенными model files. Worker UID 10001 должен иметь право читать том. Root filesystem read-only, карта /tmp доступна на ephemeral volume. Выбранный сервер может требовать ещё writable volumes, shared memory и другие лимиты — адаптируйте их.
4. Соберите/выберите проверенный image под реальный движок, замените placeholder на **полное имя и digest**. Реализуйте или адаптируйте SIGTERM drain, health endpoints /startup /ready /live, metrics /metrics и порт 8080. MODEL_DIR — пользовательский контракт примера, не универсальный параметр движков. Не выдавайте публичный Service без auth/TLS.
5. Если используете HPA, после первоначального развёртывания исключите декларативное фиксирование replicas из постоянно синхронизируемого GitOps manifest. Установите Prometheus/Adapter в одобренной конфигурации, проверьте scrape relabeling namespace/pod и добавьте rules в конфигурацию adapter (не kubectl apply).

Из корня репозитория сначала выполните `cd lessons/14-serving`. Проверка команд на уже существующем разрешённом тестовом кластере:

```bash
kubectl version
kubectl get nodes
kubectl apply --dry-run=server -f gpu-worker.yaml
kubectl apply --dry-run=server -f gpu-hpa.yaml
```

Namespace должен существовать для server dry-run namespaced объектов (dry-run Namespace не сохраняет его). На новой тестовой среде создайте namespace отдельно с разрешения администратора. Dry-run проверяет API, но не раскладывает Pod на GPU и не проверяет работоспособность образа/модели/PVC. После замены placeholder, подготовки namespace/PVC, проверки ёмкости и разрешения администратора можно применить worker и HPA.

Локальная CPU-программа `cluster_serving_lab.py`: tests, deterministic simulation, демонстрационный loopback HTTP. Она специально не предоставляет настоящий LLM-инференс, не запускает GPU, не скачивает модели или private data. У YAML проверена структура офлайн; настоящий cluster не проверен.
