"""Делает два csv с предсказаниями для Streamlit-приложения."""
import os
import pickle

from src.data import prepare_data, read_csv_from_s3, split_data

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")

with open(MODEL_PATH, "rb") as f:
    pipe = pickle.load(f)

X, y = prepare_data(read_csv_from_s3())
X_train, X_test, y_train, y_test = split_data(X, y)

os.makedirs("sample_data", exist_ok=True)
base = X_train.sample(min(500, len(X_train)), random_state=1).copy()
base["prediction"] = pipe.predict(base)
base.to_csv("sample_data/predictions_base.csv", index=False)

new = X_test.copy()
new["prediction"] = pipe.predict(new)
new.to_csv("sample_data/predictions_new.csv", index=False)
print("Готово: sample_data/predictions_base.csv и predictions_new.csv")
