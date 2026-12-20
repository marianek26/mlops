import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def small_df():
    rng = np.random.default_rng(0)
    n = 60
    rooms = rng.integers(1, 5, n)
    area = rng.uniform(20, 100, n)
    city = rng.choice(["A", "B", "C"], n)
    price = rooms * 1000 + area * 10 + rng.normal(0, 50, n)
    return pd.DataFrame({"id": range(n), "rooms": rooms, "area": area,
                         "city": city, "price": price})
