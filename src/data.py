import os

import boto3
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = os.getenv("TARGET", "price")
# колонки, которые точно не нужны как признаки
DROP_COLS = ["id", "listing_id", "snapshot_date"]


def read_csv_from_s3(bucket=None, key=None):
    """Читает csv из S3 напрямую, без скачивания на диск."""
    bucket = bucket or os.environ["S3_BUCKET"]
    key = key or os.environ["S3_KEY"]
    # ключи boto3 сам берет из AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY
    s3 = boto3.client("s3", endpoint_url=os.getenv("S3_ENDPOINT"))
    obj = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(obj["Body"])


def prepare_data(df, target=TARGET):
    """Делит таблицу на признаки X и целевую переменную y."""
    df = df.copy()
    df[target] = pd.to_numeric(df[target], errors="coerce")
    df = df.dropna(subset=[target])
    y = df[target]
    X = df.drop(columns=[target] + DROP_COLS, errors="ignore")
    return X, y


def get_column_types(X, max_categories=100):
    """Числовые и категориальные колонки. Текст с кучей значений пропускаем."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = []
    for col in X.select_dtypes(exclude="number").columns:
        if X[col].nunique() <= max_categories:
            cat_cols.append(col)
    return num_cols, cat_cols


def split_data(X, y, test_size=0.2, seed=42):
    return train_test_split(X, y, test_size=test_size, random_state=seed)
