import io
from unittest.mock import patch

import pandas as pd

from src.data import get_column_types, prepare_data, read_csv_from_s3, split_data


def test_read_csv_from_s3_mock():
    csv_bytes = b"a,b\n1,2\n3,4\n"
    fake_s3 = patch("src.data.boto3.client")
    with fake_s3 as mock_client:
        mock_client.return_value.get_object.return_value = {"Body": io.BytesIO(csv_bytes)}
        df = read_csv_from_s3(bucket="bucket", key="file.csv")
    assert df.shape == (2, 2)


def test_prepare_data(small_df):
    small_df.loc[0, "price"] = None
    X, y = prepare_data(small_df, target="price")
    assert len(X) == len(y) == len(small_df) - 1
    assert "price" not in X.columns
    assert "id" not in X.columns


def test_column_types(small_df):
    X, y = prepare_data(small_df, target="price")
    num_cols, cat_cols = get_column_types(X)
    assert set(num_cols) == {"rooms", "area"}
    assert cat_cols == ["city"]


def test_split(small_df):
    X, y = prepare_data(small_df, target="price")
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.25)
    assert len(X_test) == 15
    assert len(X_train) == 45
