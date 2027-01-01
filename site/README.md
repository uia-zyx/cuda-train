# Интерактивный учебник CUDA Train

Учебный сайт автоматически читает теорию, практику, углубление, самопроверку, ответы, примеры кода и тесты из папок `lessons/*`. Приложение не исполняет CUDA или Python: оно показывает исходники, позволяет копировать их и изучать, а тесты и карточки работают непосредственно в браузере.

## Запуск локально (без Node, Docker и GPU)

```bash
python3 site/build.py
python3 -m http.server 8080 --directory site/dist
```

Откройте http://localhost:8080. Для проверки генератора: `python3 site/test_build.py`.

Поиск по текстам и коду, тесты с пояснениями, карточки, пройденные уроки, тема и результаты тестирования доступны и на смартфоне. Прогресс хранится **только в localStorage текущего браузера**, не синхронизируется с другими устройствами. Никаких внешних скриптов, телеметрии и CDN.

## Публикация через GitHub Pages

В репозитории в Settings → Pages → Build and deployment → Source выберите **GitHub Actions** (требуется доступ владельца/администратора). Workflow `.github/workflows/pages.yml` собирает сайт на любом push в main, затрагивающем учебные материалы, или запускается вручную через Actions → CUDA Train site → Run workflow.

После успешной публикации ожидаемый публичный адрес: https://uia-zyx.github.io/cuda-train/. До активации Pages и успешного deploy этот адрес может возвращать 404.

Официальная инструкция: [GitHub Docs — configuring a publishing source](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

## Как добавить вопрос

В соответствующем `lessons/NN-topic/quiz.json`:

```json
[
  {
    "question": "Вопрос",
    "options": ["Вариант A", "Вариант B", "Вариант C", "Вариант D"],
    "correct": 0,
    "explanation": "Почему этот вариант верный",
    "level": "Начальный"
  }
]
```

Индекс `correct` начинается с нуля. Генератор проверяет формат и корректность индекса; отсутствие quiz.json не блокирует сборку — интерактивный тест покажет, что вопросы появятся позже. Остальные материалы обновятся при следующей сборке.
