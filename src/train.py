import os
import pickle

from src.data import get_column_types, prepare_data, read_csv_from_s3, split_data
from src.pipeline import build_pipeline, get_metrics

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")


def main():
    print("Читаю данные из S3...")
    df = read_csv_from_s3()
    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    num_cols, cat_cols = get_column_types(X_train)
    print("Числовые:", num_cols)
    print("Категориальные:", cat_cols)

    pipe = build_pipeline(num_cols, cat_cols)
    pipe.fit(X_train, y_train)

    metrics = get_metrics(y_test, pipe.predict(X_test))
    print("Метрики на тесте:", metrics)

    os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipe, f)
    print("Модель сохранена в", MODEL_PATH)


if __name__ == "__main__":
    main()
