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

## 1. Локальное окружение

Рекомендуется Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. ClearML Server

Скопируйте `.env.example` в `.env`, затем поднимите ClearML:

```bash
docker compose up -d
```

Локальные адреса:

- Web UI: <http://localhost:8080>
- API: <http://localhost:8008>
- Files: <http://localhost:8081>

В UI откройте `Settings -> Workspace -> Create new credentials`.
После этого выполните:

```bash
clearml-init
```

Или заполните переменные окружения в `.env`:

```bash
CLEARML_API_ACCESS_KEY=...
CLEARML_API_SECRET_KEY=...
```

## 3. ClearML Agent и очередь

Создайте очередь `students` через UI или просто запустите агента на эту очередь:

```bash
clearml-agent daemon --queue students --docker python:3.11-slim
```

Проверка этапа:

- в ClearML UI открыт раздел `Workers & Queues`
- виден активный agent
- очередь `students` существует

## 4. Dataset в ClearML

В проекте уже есть небольшой CSV:

```text
data/sentiment_sample.csv
```

Загрузите его как версионированный ClearML Dataset:

```bash
python scripts/create_dataset.py --dataset-version 1.0.0
```

Скрипт выведет `Dataset id`. Сохраните его, он нужен для обучения:

```text
Dataset id: <DATASET_ID>
```

Проверка этапа:

- Dataset виден в ClearML UI в разделе `Datasets`
- version равна `1.0.0`
- в Dataset есть preview и распределение классов

## 5. Обучение через ClearML Agent

Один эксперимент можно отправить в очередь так:

```bash
python -m src.train --remote --dataset-id <DATASET_ID> --queue students
```

Для обязательных двух разных экспериментов:

```bash
python scripts/submit_experiments.py --dataset-id <DATASET_ID> --queue students
```

Скрипт отправит два task с разными параметрами:

- `sentiment-tfidf-logreg-unigram`
- `sentiment-tfidf-logreg-bigram`

Проверка этапа в ClearML UI:

- задачи выполнены агентом, а не локально
- видны разные гиперпараметры
- залогированы `accuracy` и `f1_macro`
- есть confusion matrix как изображение
- есть artifact `model_joblib_artifact`
- есть ClearML OutputModel с именем `Sentiment TF-IDF Classifier`

## 6. Model Registry

После обучения в консоли task будет строка:

```text
clearml_output_model_id=<MODEL_ID>
```

Выберите лучший эксперимент по `f1_macro` или `accuracy`, затем опубликуйте его модель:

```bash
python scripts/publish_model.py --model-id <MODEL_ID> --tag best --tag production-candidate
```

Проверка этапа:

- модель видна в `Models / Registry`
- модель опубликована
- у модели есть tags
- метрики эксперимента видны в связанном task

## 7. ClearML Serving

Установите CLI serving-компонента:

```bash
pip install -r requirements-serving.txt
```

Создайте serving controller:

```bash
clearml-serving create --name "Sentiment Text Serving"
```

Команда вернет `SERVING_ID`. Добавьте опубликованную модель из Registry в endpoint:

```bash
clearml-serving --id <SERVING_ID> model auto-update --engine sklearn --endpoint sentiment-classifier --published --project "Text Classification MLOps" --name "Sentiment TF-IDF Classifier" --max-versions 5 --preprocess serving/preprocess.py
```

Проверьте конфигурацию endpoint:

```bash
clearml-serving --id <SERVING_ID> model list
```

Дальше нужно поднять ClearML Serving inference service согласно официальному механизму ClearML Serving. В зависимости от окружения это может быть Kubernetes deployment или Docker deployment. Главное требование для проверки: inference service должен загрузить опубликованную модель из ClearML Registry, а не локальный `.joblib`.

Пример HTTP-запроса:

```bash
python scripts/request_prediction.py --endpoint-url http://localhost:8082/serve/sentiment-classifier/1 --text "The app is fast and easy to use."
```

Пример `curl`:

```bash
curl -X POST "http://localhost:8082/serve/sentiment-classifier/1" -H "Content-Type: application/json" -d "{\"text\":\"The package arrived broken and nobody helped me.\"}"
```

## 8. Streamlit UI

UI не загружает модель напрямую. Он отправляет HTTP-запрос в serving endpoint.

```bash
streamlit run app/streamlit_app.py
```

Если endpoint отличается от значения по умолчанию, задайте его в UI или через переменную:

```bash
set SENTIMENT_ENDPOINT_URL=http://localhost:8082/serve/sentiment-classifier/1
streamlit run app/streamlit_app.py
```

Проверка этапа:

- есть поле ввода текста
- есть кнопка `Predict`
- отображается label
- отображается latency
- если endpoint недоступен, UI показывает ошибку

## Соответствие заданию

- Этап 0: `docker-compose.yml`, `clearml-init`, `clearml-agent daemon --queue students`
- Этап 1: `scripts/create_dataset.py`, `data/sentiment_sample.csv`
- Этап 2: `src/train.py`, `scripts/submit_experiments.py`
- Этап 3: `scripts/publish_model.py`
- Этап 4: `serving/preprocess.py`, команды `clearml-serving`
- Этап 5: `app/streamlit_app.py`

## Что адаптировано из рекомендованного репозитория

Из `levkovalenko/ya.camp.2025-clearml` взяты подходы, а не готовая задача:

- структура работы с `Dataset.create`, `Dataset.get`, `dataset.finalize`
- паттерн `Task.init`, `task.connect`, логирование метрик и артефактов
- сохранение sklearn-модели через `OutputModel`
- схема `clearml-serving model auto-update` с preprocess-классом

Код в этом проекте адаптирован под отдельную задачу классификации коротких текстов.

