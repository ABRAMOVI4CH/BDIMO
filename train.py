import pickle

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from preprocess import load_dataset


def main() -> None:
    # 1. Загрузка данных
    X, y_dept, y_cat = load_dataset("train.tsv")
    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features")

    # 2. Обучение модели department_id
    print("\n=== Training department model ===")

    model_dept = CatBoostClassifier(
        iterations=800,
        learning_rate=0.07,
        depth=8,
        loss_function="MultiClass",
        eval_metric="Accuracy",
        random_seed=42,
        verbose=100,
        task_type="CPU",  # можно сменить на 'GPU', если есть видеокарта
        thread_count=-1,
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    dept_oof = np.zeros(len(y_dept), dtype=int)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y_dept), start=1):
        m = CatBoostClassifier(
            iterations=800,
            learning_rate=0.07,
            depth=8,
            loss_function="MultiClass",
            random_seed=42,
            verbose=0,
            task_type="CPU",
            thread_count=-1,
        )
        m.fit(X[tr_idx], y_dept[tr_idx])
        preds = m.predict(X[val_idx]).flatten().astype(int)
        dept_oof[val_idx] = preds
        fold_f1 = f1_score(y_dept[val_idx], preds, average="macro")
        print(f"  Fold {fold} dept F1: {fold_f1:.4f}")

    oof_f1 = f1_score(y_dept, dept_oof, average="macro")
    print(f"OOF dept F1 (macro): {oof_f1:.4f}")

    # Финальное обучение на всех данных
    model_dept.fit(X, y_dept)
    with open("model_dept.pkl", "wb") as f:
        pickle.dump(model_dept, f)
    print("Saved model_dept.pkl")

    # 3. Обучение модели category_id
    print("\n=== Training category model ===")

    # Добавляем OOF department_id как дополнительный признак
    X_cat_train = np.column_stack([X, dept_oof])  # (N, 516)

    model_cat = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.07,
        depth=8,
        loss_function="MultiClass",
        eval_metric="Accuracy",
        random_seed=42,
        verbose=200,
        task_type="CPU",
        thread_count=-1,
    )

    # Для большого количества классов используем hold-out валидацию
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_cat_train, y_cat, test_size=0.2, random_state=42, stratify=None
    )

    model_cat.fit(
        X_tr,
        y_tr,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
    )

    val_pred = model_cat.predict(X_val).flatten().astype(int)
    val_f1 = f1_score(y_val, val_pred, average="macro")
    print(f"Val category F1 (macro): {val_f1:.4f}")

    # Финальное обучение на всех данных
    model_cat.fit(X_cat_train, y_cat)
    with open("model_cat.pkl", "wb") as f:
        pickle.dump(model_cat, f)
    print("Saved model_cat.pkl")


if __name__ == "__main__":
    main()

