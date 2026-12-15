import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="Анализ предсказаний",
    layout="wide"
)

st.title("Анализ предсказаний стоимости аренды жилья")
st.write(
    "Сравнение прогнозируемой стоимости посуточной "
    "аренды жилья в Лондоне."
)

st.sidebar.header("Загрузка данных")

base_file = st.sidebar.file_uploader(
    "Базовая выборка", type="csv"
)

new_file = st.sidebar.file_uploader(
    "Новая выборка", type="csv"
)

st.sidebar.info(
    "CSV должен содержать столбец predicted_price. "
    "По умолчанию используются демонстрационные данные."
)


def load_predictions(file):
    df = pd.read_csv(file)

    if "predicted_price" not in df.columns:
        st.error("В файле отсутствует столбец predicted_price")
        st.stop()

    predictions = pd.to_numeric(
        df["predicted_price"], errors="coerce"
    ).dropna()

    if predictions.empty:
        st.error("В файле нет корректных предсказаний")
        st.stop()

    return predictions


try:
    base = load_predictions(
        base_file or "examples/predictions_base.csv"
    )
    new = load_predictions(
        new_file or "examples/predictions_new.csv"
    )

except (ValueError, FileNotFoundError):
    st.error("Ошибка чтения CSV-файла")
    st.stop()


st.header("Основные показатели")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Объектов в базовой выборке", len(base))
col2.metric("Объектов в новой выборке", len(new))
col3.metric("Средняя цена, базовая", f"£{base.mean():.2f}")
col4.metric(
    "Средняя цена, новая",
    f"£{new.mean():.2f}",
    delta=f"£{new.mean() - base.mean():.2f}"
)


st.header("Сравнение статистик")

stats = pd.DataFrame({
    "Базовая выборка": base.describe(),
    "Новая выборка": new.describe()
})

stats.index = [
    "Количество объектов",
    "Среднее",
    "Стандартное отклонение",
    "Минимум",
    "Первый квартиль",
    "Медиана",
    "Третий квартиль",
    "Максимум"
]

st.dataframe(stats.round(2), use_container_width=True)


df = pd.concat([
    pd.DataFrame({
        "Цена": base,
        "Выборка": "Базовая"
    }),
    pd.DataFrame({
        "Цена": new,
        "Выборка": "Новая"
    })
], ignore_index=True)


st.header("Распределение предсказаний")

bins = st.slider("Количество интервалов", 10, 100, 50)

fig_hist = px.histogram(
    df,
    x="Цена",
    color="Выборка",
    nbins=bins,
    barmode="overlay",
    opacity=0.6,
    histnorm="percent",
    labels={"Цена": "Стоимость аренды за ночь, £"}
)

fig_hist.update_layout(yaxis_title="Доля объектов, %")

st.plotly_chart(fig_hist, use_container_width=True)


st.header("Сравнение распределений (Boxplot)")

fig_box = px.box(
    df,
    x="Выборка",
    y="Цена",
    color="Выборка",
    labels={"Цена": "Стоимость аренды за ночь, £"}
)

st.plotly_chart(fig_box, use_container_width=True)


with st.expander("Посмотреть предсказания"):
    st.dataframe(df, use_container_width=True)
