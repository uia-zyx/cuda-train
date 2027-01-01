# 14 · Выход на собеседование
[← Serving](13-serving.md) · [Проекты](../projects/README.md) · [Вопросы](../INTERVIEW.md)

На этом этапе кандидат должен понимать CUDA C++ и Python, память GPU, performance profiling, PyTorch/Triton, модели LLM и distributed serving. В реальной вакансии [CUDA Engineer GigaChat](https://getmatch.ru/vacancies/36049-cuda-engineer-gigachat) требуются глубокие CUDA/Python, DL/LLM, оптимизация железа, инфраструктура нагрузки и ввод новых архитектур. В [Research Engineer](https://getmatch.ru/vacancies/33685-senior-research-engineer-llm-pretraining) акцент на training, диагностику loss, воспроизводимые абляции, математику и профилирование; это отдельный трек. В [MLOps/DevOps LLM](https://getmatch.ru/vacancies/33886-senior-mlops-devops-engineer-llm) — runtime, надежность, Kubernetes, observability. Вакансии могут закрыться.

## Защита
1. Расскажи, почему kernel memory-bound, представь Nsight trace; покажи CPU oracle и произвольные tail sizes.
2. За 45 минут реализуй stable softmax или reduction; затем найди и исправь race.
3. Сравни свой kernel с библиотекой; если медленнее, объясни почему. Не скрывай регрессии.
4. Опиши архитектуру сервера 1/2 GPU, KV cache, лимиты, timeout, отмена, метрики, контроль перегрузки.
5. Спроектируй эксперимент для новой модели и перечисли способы поймать деградацию.

**Оценка (100):** корректность 30, CUDA/математика 20, измерения 20, архитектура 15, код/ревью 10, коммуникация 5. Рекомендуемое прохождение mock interview ≥80, без критической ошибки в correctness. Это учебная рубрика, не официальные критерии работодателя.

Gate: два самостоятельных законченных проекта с измерениями, README, тестами, профилями и объяснениями. Не присваивай себе production/Senior опыт, которого не было.
