import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from scipy.stats import ks_2samp

st.title("Анализ предсказаний модели")

st.sidebar.header("Данные")
base_file = st.sidebar.file_uploader("Базовая выборка (CSV)", type="csv")
new_file = st.sidebar.file_uploader("Новая выборка (CSV)", type="csv")
col = st.sidebar.text_input("Колонка с предсказанием", "prediction")

if base_file is None:
    st.info("Загрузите CSV с предсказаниями слева (можно файлы из sample_data/).")
    st.stop()

base = pd.read_csv(base_file)
if col not in base.columns:
    st.error(f"В базовом файле нет колонки {col}")
    st.stop()

st.header("Базовая выборка")
st.write("Число объектов:", len(base))
st.write(base[col].describe())

fig, ax = plt.subplots()
ax.hist(base[col].dropna(), bins=30)
ax.set_title("Распределение предсказаний")
st.pyplot(fig)

fig, ax = plt.subplots()
ax.boxplot(base[col].dropna(), vert=False)
ax.set_title("Boxplot предсказаний")
st.pyplot(fig)

if new_file is not None:
    new = pd.read_csv(new_file)
    if col not in new.columns:
        st.error(f"В новом файле нет колонки {col}")
        st.stop()

    st.header("Сравнение базовой и новой выборок")
    st.write("Объектов в базовой:", len(base), "| в новой:", len(new))

    stats = pd.DataFrame({"base": base[col].describe(), "new": new[col].describe()})
    st.write(stats)

    fig, ax = plt.subplots()
    ax.hist(base[col].dropna(), bins=30, alpha=0.5, density=True, label="base")
    ax.hist(new[col].dropna(), bins=30, alpha=0.5, density=True, label="new")
    ax.legend()
    ax.set_title("Сравнение распределений")
    st.pyplot(fig)

    # тест Колмогорова-Смирнова: похожи ли распределения
    stat, p_value = ks_2samp(base[col].dropna(), new[col].dropna())
    st.write(f"KS-статистика: {stat:.3f}, p-value: {p_value:.4f}")
    if p_value < 0.05:
        st.warning("Распределения заметно отличаются (возможен дрейф).")
    else:
        st.success("Существенных отличий в распределениях нет.")
