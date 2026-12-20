import numpy as np
from sklearn.linear_model import Ridge

from src.pipeline import build_pipeline
from src.stats import bootstrap_mae_diff
from tests.test_pipeline import make_fitted_pipe


def test_bootstrap_better_model():
    y = np.arange(100, dtype=float)
    good = y.copy()      # идеальная модель
    bad = y + 10         # ошибается на 10
    res = bootstrap_mae_diff(y, good, bad, n_boot=200)
    assert res["diff"] == -10
    assert res["ci_diff"][1] < 0
    assert res["p_value"] < 0.05


def test_bootstrap_same_model():
    y = np.arange(100, dtype=float)
    res = bootstrap_mae_diff(y, y + 1, y + 1, n_boot=200)
    assert res["diff"] == 0


def test_pipeline_with_custom_model(small_df):
    from src.data import get_column_types, prepare_data
    X, y = prepare_data(small_df, target="price")
    num_cols, cat_cols = get_column_types(X)
    pipe = build_pipeline(num_cols, cat_cols, model=Ridge())
    pipe.fit(X, y)
    assert len(pipe.predict(X)) == len(X)
