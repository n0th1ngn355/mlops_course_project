# Курсовой проект: ClearML text classification lifecycle

Проект реализует минимальный MLOps-жизненный цикл модели классификации текстов:

- ClearML Server и ClearML Agent
- версионированный ClearML Dataset
- удаленное обучение через очередь агента
- логирование метрик, confusion matrix и артефактов
- публикация модели в ClearML Model Registry
- деплой через ClearML Serving
- Streamlit UI, который обращается к endpoint по HTTP

В качестве модели используется простой `scikit-learn` pipeline: `TfidfVectorizer` плюс классификатор. Это намеренно простая модель, потому что в задании оценивается инфраструктурный цикл, а не качество NLP-исследования.

## Результаты запуска

Ниже приведены скриншоты из ClearML и UI, подтверждающие прохождение основных этапов.

**Dataset в ClearML**

<img src="./images/dataset.png" alt="Dataset в ClearML" width="900">

**ClearML Agent и очередь `students`**

<img src="./images/worker_and_queue.png" alt="ClearML Agent и очередь students" width="900">

**Два разных эксперимента**

<img src="./images/2_experiments.png" alt="Два разных эксперимента" width="900">

**Итоговые метрики экспериментов**

<img src="./images/final_metrics.png" alt="Итоговые метрики экспериментов" width="900">

**Лучшая опубликованная модель**

<img src="./images/best_model.png" alt="Лучшая опубликованная модель" width="900">

**Streamlit UI через HTTP endpoint**

<img src="./images/streamlit_ui.png" alt="Streamlit UI через HTTP endpoint" width="900">

## Структура Docker-файлов

В проекте два compose-файла, потому что они отвечают за разные слои:

- `docker-compose.clearml.yml` — инфраструктура ClearML: Web UI, API Server, Fileserver, Mongo, Redis, Elasticsearch.
- `docker-compose.project.yml` — контейнеры проекта: запуск скриптов, ClearML Agent, Streamlit UI.

Так ClearML Server можно поднять один раз и не трогать, а проектные контейнеры пересобирать и запускать отдельно.

## 1. Запуск ClearML Server

Скопируйте `.env.example` в `.env`:

```bash
copy .env.example .env
```

Поднимите ClearML-инфраструктуру:

```bash
docker compose -f docker-compose.clearml.yml up -d
```

Локальные адреса:

- Web UI: <http://localhost:8080>
- API: <http://localhost:8008>
- Files: <http://localhost:8081>

В ClearML UI откройте `Settings -> Workspace -> Create new credentials`.
Запишите credentials в `.env`:

```bash
CLEARML_API_ACCESS_KEY=...
CLEARML_API_SECRET_KEY=...
```

Адреса ClearML для контейнеров проекта уже заданы в `docker-compose.project.yml` через внутренние Docker-имена сервисов: `apiserver`, `webserver`, `fileserver`. В `.env` нужно хранить credentials и runtime ID serving controller после его создания.

## 2. Сборка контейнера проекта

Контейнер проекта содержит Python 3.11, зависимости, `clearml-agent`, `clearml-serving`, код обучения и UI.

```bash
docker compose -f docker-compose.project.yml build
```

Дальше все команды можно выполнять без локальной установки Python.

## 3. Загрузка Dataset в ClearML

В проекте есть небольшой CSV:

```text
data/sentiment_sample.csv
```

Загрузите его как версионированный ClearML Dataset:

```bash
docker compose -f docker-compose.project.yml run --rm project python scripts/create_dataset.py --dataset-version 1.0.0
```

Скрипт выведет `Dataset id`. Сохраните его:

```text
Dataset id: <DATASET_ID>
```

Проверка:

- Dataset виден в ClearML UI в разделе `Datasets`
- Dataset имеет version `1.0.0`
- в Dataset есть preview и распределение классов

## 4. Запуск ClearML Agent

Создайте очередь `students`:

```bash
docker compose -f docker-compose.project.yml run --rm project python scripts/create_queue.py --queue students
```

Поднимите agent, который слушает очередь `students`:

```bash
docker compose -f docker-compose.project.yml up agent
```

Проверка:

- в ClearML UI открыт раздел `Workers & Queues`
- виден активный worker
- есть очередь `students`

## 5. Обучение через Agent

В отдельном терминале отправьте два эксперимента в очередь:

```bash
docker compose -f docker-compose.project.yml run --rm project python scripts/submit_experiments.py --dataset-id <DATASET_ID> --queue students
```

Скрипт отправит два task с разными параметрами:

- `sentiment-word-logreg-unigram`
- `sentiment-char-nb-ngrams`

Проверка в ClearML UI:

- задачи выполнены agent'ом, а не локально
- видны разные гиперпараметры
- залогированы графики `learning_curve/accuracy` и `learning_curve/f1_macro`
- залогированы итоговые `final_metrics/accuracy` и `final_metrics/f1_macro`
- есть confusion matrix как изображение
- есть artifact `model_joblib_artifact`
- есть ClearML OutputModel с именем `Sentiment TF-IDF Classifier`

## 6. Публикация модели в Model Registry

После обучения в консоли task будет строка:

```text
clearml_output_model_id=<MODEL_ID>
```

Выберите лучший эксперимент по `f1_macro` или `accuracy`, затем опубликуйте его модель:

```bash
docker compose -f docker-compose.project.yml run --rm project python scripts/publish_model.py --model-id <MODEL_ID> --tag best --tag production-candidate
```

Проверка:

- модель видна в `Models / Registry`
- модель опубликована
- у модели есть tags
- метрики эксперимента видны в связанном task

## 7. ClearML Serving

Создайте serving controller:

```bash
docker compose -f docker-compose.project.yml run --rm project clearml-serving create --name "Sentiment Text Serving"
```

Команда вернет `SERVING_ID`.

Добавьте опубликованную модель из Registry в endpoint:

```bash
docker compose -f docker-compose.project.yml run --rm project clearml-serving --id <SERVING_ID> model auto-update --engine sklearn --endpoint sentiment-classifier --published --project "Text Classification MLOps" --name "Sentiment TF-IDF Classifier" --max-versions 5 --preprocess serving/preprocess.py
```

Проверьте конфигурацию endpoint:

```bash
docker compose -f docker-compose.project.yml run --rm project clearml-serving --id <SERVING_ID> model list
```

Запишите `SERVING_ID` в `.env`:

```bash
CLEARML_SERVING_TASK_ID=<SERVING_ID>
```


Поднимите ClearML Serving inference service:

```bash
docker compose -f docker-compose.project.yml up serving
```


Пример HTTP-запроса:

```bash
docker compose -f docker-compose.project.yml run --rm project python scripts/request_prediction.py --text "The app is fast and easy to use."
```

Пример `curl` с хоста:

```bash
curl -X POST "http://localhost:8082/serve/sentiment-classifier/1" -H "Content-Type: application/json" -d "{\"text\":\"The package arrived broken and nobody helped me.\"}"
```

## 8. Streamlit UI

UI не загружает модель напрямую. Он отправляет HTTP-запрос в serving endpoint.

```bash
docker compose -f docker-compose.project.yml up ui
```

Откройте:

```text
http://localhost:8501
```

Если endpoint отличается от значения по умолчанию, укажите его в поле `Endpoint URL` в интерфейсе.

Проверка:

- есть поле ввода текста
- есть кнопка `Predict`
- отображается label
- отображается latency
- если endpoint недоступен, UI показывает ошибку
