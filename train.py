import os
import pickle

import pandas as pd

from ml.data import load_data, prepare_data, split_by_listing, clip_outliers
from ml.metrics import get_metrics
from ml.pipeline import build_pipeline, N_TREES


def main():
    print("Загрузка данных из S3...")
    df = load_data()
    df = prepare_data(df)

    print("Размер датасета:", df.shape)

    print("Разделение на train и test...")
    X_train, X_test, y_train, y_test, groups_train, groups_test = (
        split_by_listing(df)
    )

    print("Train:", X_train.shape)
    print("Test:", X_test.shape)
    print("Пересечение listing_id:", len(set(groups_train) & set(groups_test)))

    print("Обработка выбросов в train...")
    X_train_clean, y_train_clean, low, high = clip_outliers(
        X_train, y_train
    )

    print(f"Диапазон цен: {low:.2f} - {high:.2f}")
    print("Train после обработки:", X_train_clean.shape)

    print("Сборка Pipeline...")
    pipeline = build_pipeline()

    print("Обучение модели...")
    pipeline.fit(X_train_clean, y_train_clean)

    print("Оценка на test...")
    y_pred = pipeline.predict(X_test)

    inside = y_test.between(low, high)

    metrics = pd.DataFrame({
        "Все объявления": get_metrics(y_test, y_pred),
        "Без экстремальных цен": get_metrics(
            y_test[inside],
            y_pred[inside]
        )
    }).T

    print(metrics.round(3))

    model_path = os.getenv("MODEL_PATH", "model.pkl")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)

    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"Модель сохранена: {model_path}")
    print(f"Количество деревьев в ансамбле: {N_TREES}")
    print("Обучение завершено успешно!")


if __name__ == "__main__":
    main()