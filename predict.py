import csv
import pickle
from typing import Tuple

import numpy as np

from preprocess import load_dataset


def predict(test_path: str, output_path: str = "prediction.csv") -> Tuple[int, str]:
    # Загрузить модели
    with open("model_dept.pkl", "rb") as f:
        model_dept = pickle.load(f)
    with open("model_cat.pkl", "rb") as f:
        model_cat = pickle.load(f)

    # Загрузить тестовые данные
    X_test, rows = load_dataset(test_path, has_labels=False)
    print(f"Test set: {X_test.shape[0]} rows")

    # Предсказать department_id
    dept_pred = model_dept.predict(X_test).flatten().astype(int)

    # Добавить dept как признак и предсказать category_id
    X_test_cat = np.column_stack([X_test, dept_pred])
    cat_pred = model_cat.predict(X_test_cat).flatten().astype(int)

    # Записать результат
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["department_id", "category_id"])
        for dept, cat in zip(dept_pred, cat_pred):
            writer.writerow([dept, cat])

    print(f"Saved {output_path} ({len(dept_pred)} rows)")
    return len(dept_pred), output_path


if __name__ == "__main__":
    predict("test.tsv")

