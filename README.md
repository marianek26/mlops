# MLOps проект: предсказание цены по данным listings

Задача: регрессия. По признакам объявления предсказываем `price`.
Данные лежат в S3 (Яндекс Object Storage): бакет `mlops26-course-bucket`, ключ `prepared/listings.csv`.
Код читает их напрямую через boto3, ничего скачивать руками не нужно.

## Структура

    notebooks/01_training.ipynb   обучение модели, метрики
    notebooks/02_pipeline.ipynb   sklearn Pipeline и model.pkl
    notebooks/03_mlflow.ipynb     эксперименты в MLflow
    notebooks/04_statistics.ipynb доп. задание: bootstrap и сравнение двух моделей
    src/data.py                   чтение из S3, подготовка данных
    src/pipeline.py               Pipeline и метрики
    src/train.py                  скрипт обучения (его запускает Docker)
    src/api.py                    FastAPI приложение
    src/make_predictions.py       csv с предсказаниями для Streamlit
    src/stats.py                  bootstrap для сравнения моделей
    tests/                        pytest тесты
    app.py                        Streamlit приложение
    Dockerfile.train, Dockerfile.api, compose.yaml

## Настройка S3

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `S3_ENDPOINT` (https://storage.yandexcloud.net)
- `S3_BUCKET` (mlops26-course-bucket)
- `S3_KEY` (prepared/listings.csv)
- `TARGET` (имя целевой колонки, по умолчанию price)


Для локального запуска:

    export AWS_ACCESS_KEY_ID=...
    export AWS_SECRET_ACCESS_KEY=...
    export S3_ENDPOINT=https://storage.yandexcloud.net
    export S3_BUCKET=mlops26-course-bucket
    export S3_KEY=prepared/listings.csv

## Запуск через Docker

    cp .env.example .env     
    docker compose up --build

    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"data": {"latitude": 52.37, "longitude": 4.89, "accommodates": 4, "bathrooms": 1, "bedrooms": 2, "beds": 2, "minimum_nights": 2, "neighbourhood_cleansed": "De Pijp - Rivierenbuurt", "property_type": "Entire rental unit", "room_type": "Entire home/apt"}}'

Ответ: `{"prediction": 271.5}`

## Локальный запуск

    pip install -r requirements-extra.txt
    python -m src.train                  
    pytest                              
    jupyter notebook                   
    python -m src.make_predictions      
    streamlit run app.py                 

## CI

GitHub Actions (`.github/workflows/tests.yml`) запускает pytest при каждом push и pull request

## Доп задание

В `notebooks/04_statistics.ipynb` сравниваем случайный лес и Ridge.
Гипотеза: у случайного леса MAE ниже. Для разницы MAE считаем 95% доверительный интервал
и p-value парным bootstrap (код в `src/stats.py`, тесты в `tests/test_stats.py`)
