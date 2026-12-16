# London Rental Price Prediction

## Описание проекта

Проект прогнозирует стоимость посуточной аренды жилья в Лондоне. Это задача регрессии: по характеристикам объявления (координаты, вместимость, число комнат, район, тип жилья, дата) модель предсказывает цену за ночь в фунтах стерлингов (GBP).

Модель — ансамбль из трёх CatBoostRegressor, упакованный вместе с предобработкой в единый `sklearn.Pipeline`. Данные читаются из Yandex Object Storage (S3). Проект включает чтение данных, Feature Engineering, обучение, сохранение Pipeline в `model.pkl` и API на FastAPI. Обучение и API запускаются в Docker через Docker Compose.

## Данные

Источник: Yandex Object Storage (S3-совместимое хранилище).

- Bucket: `mlops26-course-bucket`
- Key: `prepared/listings.csv`
- Endpoint: `https://storage.yandexcloud.net`

Данные читаются напрямую из S3 через boto3, ручное скачивание не требуется. В датасете 20 151 строка и 13 колонок (три снимка объявлений Лондона).

## Используемые технологии

Python 3.11+, Pandas, NumPy, scikit-learn, CatBoost, FastAPI, Pydantic, Uvicorn, boto3, Docker, Docker Compose, MLflow, pytest, HTTPX, Streamlit, Plotly

## Структура проекта

```text
mlops-project/
├── .github/
│   └── workflows/
│       └── tests.yml    # автоматический запуск тестов
├── examples/
│   ├── predictions_base.csv
│   └── predictions_new.csv
├── ml/
│   ├── __init__.py
│   ├── data.py          # чтение из S3, подготовка, разбиение, обработка выбросов
│   ├── features.py      # FeatureBuilder (генерация признаков)
│   ├── metrics.py       # метрики
│   ├── model.py         # LogCatBoostEnsemble
│   └── pipeline.py      # сборка sklearn Pipeline
├── notebooks/
│   ├── 01_training.ipynb
│   ├── 02_pipeline.ipynb
│   ├── 03_mlflow.ipynb
│   └── 04_statistics.ipynb
├── streamlit_app/
│   ├── app.py           # сравнение предсказаний в Streamlit
│   └── requirements.txt # зависимости приложения
├── tests/
│   ├── conftest.py      # общие фикстуры для тестов
│   ├── test_data.py     # тестирование загрузки и подготовки данных
│   ├── test_pipeline.py # тестирование Pipeline и сериализации
│   └── test_api.py      # тестирование FastAPI
├── train.py             # обучение и сохранение model.pkl
├── api.py               # FastAPI-приложение
├── Dockerfile.train
├── Dockerfile.api
├── compose.yaml
├── requirements.txt
├── requirements-notebooks.txt
├── requirements-test.txt
├── pytest.ini           # конфигурация pytest
├── .env.example
├── .gitignore
└── README.md
```

## Модель

Pipeline состоит из трёх шагов:

1. `FeatureBuilder` — расстояние до центра Лондона, ячейка координат, отношения вместимости к комнатам, флаги пропусков, тип здания (редкие типы объединяются в `Other`; частые типы определяются только по train).
2. `ColumnTransformer` — числовые признаки проходят как есть (CatBoost работает с пропусками), в категориальных пропуски заменяются на `Unknown`.
3. `LogCatBoostEnsemble` — три CatBoostRegressor с seed 42, 43, 44; обучаются на `log1p(price)`, прогноз возвращается в фунтах через `expm1`.

Параметры CatBoost: learning rate 0.03, depth 6, L2 regularization 10, 2400 деревьев.

Разбиение train/test (80/20) делается по `listing_id`: одно объявление встречается в данных до трёх раз, поэтому разные снимки не попадают одновременно в train и test. Выбросы цены (квантили 0.5% и 99.5%) отсекаются только в train.

## Результаты

Метрики на тестовой выборке (3892 строки), получены в `02_pipeline.ipynb` и `train.py`:

| Выборка | MAE | MedAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Все объявления | 88.445 | 36.303 | 348.851 | 0.227 |
| Без экстремальных цен | 65.484 | 35.917 | 119.011 | 0.623 |

Большой RMSE при небольшом MAE объясняется выбросами в цене: часть объявлений стоит в десятки тысяч фунтов. Для сравнения, baseline «медиана по району и типу жилья» на том же test даёт MAE 121.3, RMSE 384.4, R² 0.062 (см. `01_training.ipynb`).

## Настройка S3

Ключи доступа не хранятся в коде, образах и репозитории — они передаются переменными окружения.

| Переменная | Обязательная | По умолчанию |
|---|---|---|
| `S3_ACCESS_KEY_ID` | да | — |
| `S3_SECRET_ACCESS_KEY` | да | — |
| `S3_ENDPOINT_URL` | нет | `https://storage.yandexcloud.net` |
| `S3_BUCKET` | нет | `mlops26-course-bucket` |
| `S3_KEY` | нет | `prepared/listings.csv` |

**Вариант 1: файл `.env`.** Скопируйте `.env.example` в `.env` и впишите ключи. Docker Compose читает `.env` автоматически, а в Git он не попадает.

**Вариант 2: переменные окружения.**

PowerShell:

```powershell
$env:S3_ACCESS_KEY_ID = Read-Host "S3_ACCESS_KEY_ID"
$secure = Read-Host "S3_SECRET_ACCESS_KEY" -AsSecureString
$env:S3_SECRET_ACCESS_KEY = [System.Net.NetworkCredential]::new("", $secure).Password
```

Bash:

```bash
export S3_ACCESS_KEY_ID="..."
export S3_SECRET_ACCESS_KEY="..."
```

## Запуск через Docker Compose

1. Установите Docker Desktop и запустите Docker Engine.
2. Перейдите в корневую директорию проекта.
3. Задайте переменные S3 (см. раздел «Настройка S3»).
4. Соберите образы и запустите сервисы:

```bash
docker compose up --build
```

Сначала запускается сервис `train`: читает данные из S3, обучает модель и сохраняет `model.pkl` в Docker Volume `mlops-models` (создаётся автоматически), после чего завершается с кодом 0. Затем стартует сервис `api`, который загружает готовый Pipeline из того же volume (только чтение) и принимает запросы на `http://localhost:8000`. Обучение при старте API не выполняется.

Остановить сервисы: `docker compose down`. Чтобы удалить и сохранённую модель: `docker compose down -v`.

## API

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/health` | Проверка работы сервера |
| GET | `/ready` | Проверка готовности модели |
| GET | `/model` | Информация о модели |
| POST | `/predict` | Прогноз стоимости |

Интерактивная документация: `http://localhost:8000/docs`.

### Пример запроса

curl:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"snapshot_date":"2026-09-17","latitude":51.512862,"longitude":-0.136727,"accommodates":2.0,"bathrooms":1.0,"bedrooms":1.0,"beds":1.0,"minimum_nights":2.0,"neighbourhood_cleansed":"Westminster","property_type":"Entire home","room_type":"Entire home/apt"}'
```

PowerShell:

```powershell
$body = @{
  snapshot_date = "2026-09-17"
  latitude = 51.512862
  longitude = -0.136727
  accommodates = 2.0
  bathrooms = 1.0
  bedrooms = 1.0
  beds = 1.0
  minimum_nights = 2.0
  neighbourhood_cleansed = "Westminster"
  property_type = "Entire home"
  room_type = "Entire home/apt"
} | ConvertTo-Json

Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType "application/json" -Body $body
```

### Пример ответа

```json
{
  "predicted_price": 271.31,
  "currency": "GBP",
  "model_version": "catboost-ensemble-v1"
}
```

Поля `bathrooms`, `bedrooms`, `beds`, `minimum_nights`, `neighbourhood_cleansed`, `property_type`, `room_type` необязательны: пропуски обрабатываются Pipeline.

## Ноутбуки

- `notebooks/01_training.ipynb` — исследование данных, baseline, обучение CatBoost.
- `notebooks/02_pipeline.ipynb` — sklearn Pipeline, сохранение в `model.pkl`, загрузка и предсказания без переобучения.
- [03_mlflow.ipynb](notebooks/03_mlflow.ipynb) — сравнение двух экспериментов в MLflow.
- [04_statistics.ipynb](notebooks/04_statistics.ipynb) — дополнительное задание по статистике.

Ноутбуки проверены в Google Colab: ключи берутся из Colab Secrets (`S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`), а `02_pipeline.ipynb` сам клонирует репозиторий.

[![Open 01 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EmilMum/mlops-project/blob/main/notebooks/01_training.ipynb)
[![Open 02 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EmilMum/mlops-project/blob/main/notebooks/02_pipeline.ipynb)

Локальный запуск (из корня проекта, переменные S3 заданы заранее):

```bash
python -m venv .venv
pip install -r requirements-notebooks.txt
jupyter notebook
```

## Отслеживание экспериментов с помощью MLflow

В ноутбуке `notebooks/03_mlflow.ipynb` реализовано отслеживание экспериментов с помощью MLflow.

Для каждого запуска сохраняются:

- гиперпараметры модели;
- метрики на тестовой выборке (MAE, MedAE, RMSE, R², RMSLE, R²_log);
- обученный sklearn Pipeline в формате `model.pkl`.

Проведено два эксперимента с разным количеством деревьев в каждой модели ансамбля CatBoost. Остальные гиперпараметры зафиксированы.

| Количество деревьев | MAE | MedAE | RMSE | R² | RMSLE | R²_log |
|---:|---:|---:|---:|---:|---:|---:|
| 300 | 90.790 | 37.127 | 353.694 | 0.206 | 0.437 | 0.687 |
| 2400 | 88.445 | 36.303 | 348.851 | 0.227 | 0.427 | 0.700 |

Модель с 2400 деревьями показала лучшие результаты по всем рассматриваемым метрикам. Средняя абсолютная ошибка снизилась на 2.58%.

Результаты экспериментов сохраняются в локальной базе данных SQLite (`mlflow.db`), а артефакты — в директории `mlruns/`. Сравнение экспериментов выполняется с помощью `mlflow.search_runs()`. Запуск отдельного MLflow-сервера не требуется.

### Запуск

1. Откройте ноутбук в Google Colab.
2. Добавьте `S3_ACCESS_KEY_ID` и `S3_SECRET_ACCESS_KEY` в Colab Secrets и предоставьте ноутбуку доступ к ним.
3. Выполните все ячейки последовательно. Репозиторий клонируется и зависимости устанавливаются автоматически.

[![Open 03 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EmilMum/mlops-project/blob/main/notebooks/03_mlflow.ipynb)

## Тестирование

Для автоматического тестирования проекта используется pytest.

Реализовано 6 тестов:

- `test_load_data` — проверка загрузки данных из S3 с использованием mock-объекта.
- `test_prepare_data` — проверка удаления дубликатов, пропусков и некорректных значений цены.
- `test_pipeline` — проверка преобразования признаков и количества предсказаний.
- `test_save_load_pipeline` — проверка совпадения предсказаний до и после сериализации Pipeline.
- `test_predict` — проверка корректного ответа POST /predict.
- `test_invalid_input` — проверка обработки некорректных входных данных.

Для тестирования используется искусственный датасет из 40 объектов и упрощённая модель CatBoost с тремя деревьями. Доступ к S3, полноценное обучение модели и запуск Docker-контейнеров не требуются.

### Установка зависимостей

```bash
pip install -r requirements-test.txt
```

### Запуск тестов

Из корневой директории проекта выполните команду:

```bash
pytest
```

Ожидаемый результат — успешное прохождение всех 6 тестов.

## Непрерывная интеграция (CI)

Для автоматического тестирования проекта используется GitHub Actions.

Workflow описан в файле `.github/workflows/tests.yml` и запускается при каждом push и pull request.

Этапы выполнения:

1. Клонирование репозитория.
2. Установка Python 3.11.
3. Установка зависимостей из `requirements-test.txt`.
4. Запуск всех тестов командой `pytest -v`.

Тестирование выполняется в окружении Ubuntu без доступа к S3, запуска Docker-контейнеров, MLflow-сервера и полного обучения модели.

[История запусков GitHub Actions](https://github.com/EmilMum/mlops-project/actions)

## Анализ предсказаний в Streamlit

Приложение развёрнуто на Streamlit Community Cloud.

[Открыть интерактивный дашборд](https://london-rental-mlops.streamlit.app/)

Приложение сравнивает прогнозы стоимости аренды за ночь в Лондоне для базовой и новой выборок. Для запуска достаточно Python и двух CSV из репозитория. Доступ к S3, Docker и работающий API не требуются.

### Локальный запуск

Из корня репозитория выполните команды в отдельном виртуальном окружении Python 3.12.

```bash
python -m pip install -r streamlit_app/requirements.txt
python -m streamlit run streamlit_app/app.py
```

Откройте [http://localhost:8501](http://localhost:8501). По умолчанию приложение читает файлы [predictions_base.csv](examples/predictions_base.csv) и [predictions_new.csv](examples/predictions_new.csv).

### Сравнение выборок

Для демонстрации 3 892 прогноза ансамбля CatBoost с 2 400 деревьями в каждой модели случайно разделены на две равные части по 1 946 строк (`seed=42`). Обе части получены из одной тестовой выборки, поэтому сравнение не показывает изменение цен во времени.

Чтобы сравнить собственные данные, загрузите один или оба CSV на боковой панели. Каждый файл должен содержать столбец `predicted_price` с прогнозом цены за ночь в фунтах стерлингов. Например, файл может выглядеть так.

```csv
predicted_price
125.43
87.21
156.78
```

Приложение пропускает пустые и нечисловые значения. Для каждой выборки оно показывает количество корректных прогнозов, среднее, стандартное отклонение, минимум, квартили, медиану и максимум.

- Гистограмма показывает долю объектов в каждом ценовом интервале. Число интервалов можно менять ползунком.
- Диаграмма размаха (boxplot) позволяет сравнить медианы, разброс цен и выбросы.

Исходные прогнозы доступны в разделе «Посмотреть предсказания».

## Дополнительное задание по статистике

В [04_statistics.ipynb](notebooks/04_statistics.ipynb) я проверил, как меняется средняя абсолютная ошибка прогноза стоимости аренды за ночь при увеличении числа деревьев с 300 до 2400 в каждой модели ансамбля CatBoost.

Нулевая гипотеза предполагает, что ожидаемые абсолютные ошибки двух моделей равны. Альтернативная гипотеза предполагает, что они различаются. Уровень значимости составляет 5 процентов.

В тестовой выборке 3 892 строки и 1 798 уникальных объявлений. Для сравнения я провёл 10 000 повторов парного бутстрэпа. В каждом повторе я выбирал объявления с возвращением, сохранял все наблюдения по каждому выбранному объявлению и сравнивал обе модели на одних и тех же строках.

MAE снизилась с 90,79 до 88,44 фунта за ночь. Средняя ошибка уменьшилась на 2,35 фунта, или 2,58 процента. При уровне доверия 95 процентов интервал для разницы MAE составил от 1,22 до 3,49 фунта. Он целиком выше нуля, поэтому я отверг нулевую гипотезу.

Результат относится к двум обученным моделям. Эту же тестовую выборку я использовал для сравнения экспериментов в MLflow. Для независимой проверки нужны новые данные.

Для повторного запуска в Google Colab добавьте в Colab Secrets ключи S3_ACCESS_KEY_ID и S3_SECRET_ACCESS_KEY, разрешите ноутбуку доступ к ним и выполните ячейки по порядку. Ноутбук самостоятельно загружает код проекта и обучает обе модели.
