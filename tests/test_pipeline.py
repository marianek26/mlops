import pickle

import numpy as np

from src.data import get_column_types, prepare_data
from src.pipeline import build_pipeline, get_metrics


def make_fitted_pipe(df):
    X, y = prepare_data(df, target="price")
    num_cols, cat_cols = get_column_types(X)
    pipe = build_pipeline(num_cols, cat_cols, n_estimators=5, max_depth=3)
    pipe.fit(X, y)
    return pipe, X, y


def test_pipeline_predictions_count(small_df):
    pipe, X, y = make_fitted_pipe(small_df)
    preds = pipe.predict(X)
    assert len(preds) == len(X)


def test_preprocessing_output(small_df):
    pipe, X, y = make_fitted_pipe(small_df)
    transformed = pipe.named_steps["prep"].transform(X)
    # 2 числовых + 3 города после one-hot
    assert transformed.shape == (len(X), 5)


def test_save_and_load(small_df, tmp_path):
    pipe, X, y = make_fitted_pipe(small_df)
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(pipe, f)
    with open(path, "rb") as f:
        loaded = pickle.load(f)
    np.testing.assert_allclose(pipe.predict(X), loaded.predict(X))


def test_metrics():
    m = get_metrics([1, 2, 3], [1, 2, 3])
    assert m["mae"] == 0
    assert m["r2"] == 1
