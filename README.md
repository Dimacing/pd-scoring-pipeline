# Конвейер прогнозирования дефолта по кредиту

Полный ML-конвейер для прогнозирования кредитного дефолта на датасете UCI
"Default of Credit Card Clients". Проект включает валидацию данных, генерацию
признаков, обучение модели с трекингом MLflow, пайплайны DVC, сервис FastAPI,
CI-проверки и мониторинг дрейфа.

Ссылка на датасет: https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients

## Структура проекта

```

data/ 
  raw/                 Сырые данные (отслеживаются DVC)
  processed/           Train/test разбиения
  expectations/        Набор Great Expectations
models/                Обученные модели (отслеживаются DVC)
reports/figures/        Графики (ROC-кривая)
src/
  data/                Загрузка и валидация
  features/            Генерация признаков
  models/              Пайплайн, обучение, метрики, эксперименты
  api/                 Приложение FastAPI
  monitoring/          Мониторинг дрейфа (PSI)
tests/                 Unit-тесты
```

## Установка

```bash
python -m venv .venv
. .venv/bin/activate  # или .venv\\Scripts\\activate на Windows
pip install -r requirements.txt
```

## Подготовка данных и валидация

1. Скачайте датасет с UCI и положите его в `data/raw/` как
   `UCI_Credit_Card.csv.zip`.
2. Запустите валидацию (Great Expectations):

```bash
python -m src.data.validation --data-path data/raw/UCI_Credit_Card.csv.zip --fail-on-error
```

3. Сформируйте train/test разбиения:

```bash
python -m src.data.make_dataset --input data/raw/UCI_Credit_Card.csv.zip --output-dir data/processed
```

## Обучение и MLflow

```bash
python -m src.models.train \
  --train-path data/processed/train.csv \
  --test-path data/processed/test.csv \
  --model gb \
  --search-method grid
```

Запуск UI MLflow:

```bash
mlflow ui --backend-store-uri mlruns
```

Автозапуск 5 экспериментов:

```bash
python -m src.models.run_experiments \
  --train-path data/processed/train.csv \
  --test-path data/processed/test.csv
```

## DVC-пайплайн

Инициализация DVC и трекинг данных/моделей (только при первом запуске):

```bash
dvc init
dvc add data/raw/UCI_Credit_Card.csv.zip
```

Воспроизвести пайплайн:

```bash
dvc repro
```

## Сервис FastAPI

Запуск API локально:

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

Пример запроса:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"LIMIT_BAL":20000,"SEX":2,"EDUCATION":2,"MARRIAGE":1,"AGE":24,"PAY_0":-1,"PAY_2":-1,"PAY_3":0,"PAY_4":0,"PAY_5":0,"PAY_6":0,"BILL_AMT1":3913,"BILL_AMT2":3102,"BILL_AMT3":689,"BILL_AMT4":0,"BILL_AMT5":0,"BILL_AMT6":0,"PAY_AMT1":0,"PAY_AMT2":689,"PAY_AMT3":0,"PAY_AMT4":0,"PAY_AMT5":0,"PAY_AMT6":0}'
```

Пример запроса (PowerShell):

```powershell
$body = @{
  LIMIT_BAL = 20000
  SEX = 2
  EDUCATION = 2
  MARRIAGE = 1
  AGE = 24
  PAY_0 = -1
  PAY_2 = -1
  PAY_3 = 0
  PAY_4 = 0
  PAY_5 = 0
  PAY_6 = 0
  BILL_AMT1 = 3913
  BILL_AMT2 = 3102
  BILL_AMT3 = 689
  BILL_AMT4 = 0
  BILL_AMT5 = 0
  BILL_AMT6 = 0
  PAY_AMT1 = 0
  PAY_AMT2 = 689
  PAY_AMT3 = 0
  PAY_AMT4 = 0
  PAY_AMT5 = 0
  PAY_AMT6 = 0
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

## Docker

Сборка и запуск контейнера (ожидается обученная модель в `models/`):

```powershell
./scripts/build_and_run_docker.ps1
```

## Мониторинг дрейфа

При запущенном API симулируйте новые данные и посчитайте PSI:

```bash
python -m src.monitoring.drift \
  --train-path data/processed/train.csv \
  --test-path data/processed/test.csv \
  --api-url http://localhost:8000/predict
```

## Тесты и CI

Запуск тестов локально:

```bash
pytest
```

GitHub Actions запускает линтинг, тесты и валидацию Great Expectations при push.
