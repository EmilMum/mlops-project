
# London Rental Price Prediction

## Описание проекта

Проект посвящён прогнозированию стоимости посуточной аренды жилья в Лондоне с использованием машинного обучения.

В качестве модели используется ансамбль CatBoostRegressor. Обучение выполняется на данных из Yandex Object Storage (S3).

Проект включает загрузку и подготовку данных, Feature Engineering, обучение модели, сохранение sklearn Pipeline и предоставление предсказаний через FastAPI.

## Данные

Источник данных: Yandex Object Storage.

- Bucket: `mlops26-course-bucket`
- Key: `prepared/listings.csv`
- Endpoint: `https://storage.yandexcloud.net`

Данные загружаются напрямую из S3 с помощью boto3.

## Используемые технологии

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- CatBoost
- FastAPI
- Pydantic
- Uvicorn
- Docker
- Docker Compose
- boto3

## Структура проекта

```text
mlops-project/
├── ml/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── metrics.py
│   ├── model.py
│   └── pipeline.py
├── notebooks/
│   ├── 01_training.ipynb
│   └── 02_pipeline.ipynb
├── train.py
├── api.py
├── Dockerfile.train
├── Dockerfile.api
├── compose.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

## Модель

Используется ансамбль из трёх моделей CatBoostRegressor.

Основные параметры:
- Learning rate: 0.03
- Depth: 6
- L2 regularization: 10
- Iterations: 2400
- Random seeds: 42, 43, 44

Целевая переменная предварительно логарифмируется с помощью log1p. Итоговый прогноз возвращается в исходную шкалу стоимости.

## Результаты

На тестовой выборке после обучения:

| Метрика | Значение |
|---|---:|
| MAE | 88.45 |
| RMSE | 348.85 |
| R² | 0.227 |

Стоимость прогнозируется в фунтах стерлингов (GBP).

## Настройка S3

Для доступа к данным необходимо задать две переменные окружения:

- `S3_ACCESS_KEY_ID`
- `S3_SECRET_ACCESS_KEY`

В PowerShell:

```powershell
$env:S3_ACCESS_KEY_ID = Read-Host "S3_ACCESS_KEY_ID"
```

```powershell
$secure = Read-Host "S3_SECRET_ACCESS_KEY" -AsSecureString
```

```powershell
$env:S3_SECRET_ACCESS_KEY = [System.Net.NetworkCredential]::new("", $secure).Password
```

Ключи доступа не хранятся в исходном коде и Docker-образах.

## Запуск проекта через Docker Compose

1. Установить Docker Desktop и запустить Docker Engine.

2. Перейти в корневую директорию проекта.

3. Задать переменные окружения S3 (см. раздел «Настройка S3»).

4. Проверить конфигурацию:

```powershell
docker compose config -q
```

5. Собрать образы и запустить сервисы:

```powershell
docker compose up --build
```

Docker Volume `mlops-models` создаётся автоматически.

Сначала запускается сервис `train`, который загружает данные из S3, обучает модель и сохраняет `model.pkl` в Docker Volume.

После успешного завершения обучения запускается сервис `api`, который загружает готовую модель и предоставляет HTTP API.

## API

После запуска API доступен по адресу:

`http://localhost:8000`

Доступные эндпоинты:

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/health` | Проверка работы сервера |
| GET | `/ready` | Проверка готовности модели |
| GET | `/model` | Информация о модели |
| POST | `/predict` | Получение прогноза стоимости |

Интерактивная документация:

`http://localhost:8000/docs`

### Пример запроса

```json
{
  "snapshot_date": "2026-09-17",
  "latitude": 51.512862,
  "longitude": -0.136727,
  "accommodates": 2.0,
  "bathrooms": 1.0,
  "bedrooms": 1.0,
  "beds": 1.0,
  "minimum_nights": 2.0,
  "neighbourhood_cleansed": "Westminster",
  "property_type": "Entire home",
  "room_type": "Entire home/apt"
}
```

### Пример ответа

```json
{
  "predicted_price": 271.31,
  "currency": "GBP",
  "model_version": "catboost-ensemble-v1"
}
```

## Хранение модели

Обученная модель сохраняется в Docker Volume `mlops-models`.

Контейнер API использует тот же Volume в режиме только для чтения.

Модель загружается один раз при запуске API. Повторное обучение при получении запросов не выполняется.
