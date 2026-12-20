from fastapi.testclient import TestClient

from src import api
from tests.test_pipeline import make_fitted_pipe


def test_predict(small_df):
    pipe, X, y = make_fitted_pipe(small_df)
    api.model = pipe  # подставляем маленькую модель вместо загрузки из файла
    client = TestClient(api.app)

    response = client.post("/predict", json={"data": {"rooms": 2, "area": 50.0, "city": "A"}})
    assert response.status_code == 200
    assert isinstance(response.json()["prediction"], float)
