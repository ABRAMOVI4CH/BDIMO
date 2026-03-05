# Обучение модели и предсказание

## Архитектура решения

**Двухголовая иерархическая классификация:**

1. **Модель A** → предсказывает `department_id` (16 классов)
2. **Модель B** → предсказывает `category_id` (~4582 классов)

Модель B получает на вход признаки товара **+ предсказанный `department_id`** (как дополнительный признак). Это иерархия: отдел → категория.

Обе модели — **CatBoost** (или LightGBM как альтернатива).

---

## Зависимости

```bash
pip install catboost lightgbm scikit-learn numpy pandas
```

---

## train.py — полный скрипт обучения

```python
import numpy as np
import pickle
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from catboost import CatBoostClassifier

# Импортируем предобработку из 01_preprocessing.md
from preprocess import load_dataset

# ─── 1. Загрузка данных ───────────────────────────────────────────────────────

X, y_dept, y_cat = load_dataset('data/train.tsv')
print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features")

# ─── 2. Обучение модели department_id ────────────────────────────────────────

print("\n=== Training department model ===")

model_dept = CatBoostClassifier(
    iterations=800,
    learning_rate=0.07,
    depth=8,
    loss_function='MultiClass',
    eval_metric='Accuracy',
    random_seed=42,
    verbose=100,
    task_type='CPU',   # поменять на 'GPU' если есть видеокарта
    thread_count=-1,
)

# Кросс-валидация для department
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
dept_oof = np.zeros(len(y_dept), dtype=int)

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y_dept)):
    m = CatBoostClassifier(
        iterations=800, learning_rate=0.07, depth=8,
        loss_function='MultiClass', random_seed=42, verbose=0
    )
    m.fit(X[tr_idx], y_dept[tr_idx])
    dept_oof[val_idx] = m.predict(X[val_idx]).flatten().astype(int)
    print(f"  Fold {fold+1} dept F1: {f1_score(y_dept[val_idx], dept_oof[val_idx], average='macro'):.4f}")

print(f"OOF dept F1 (macro): {f1_score(y_dept, dept_oof, average='macro'):.4f}")

# Финальное обучение на всех данных
model_dept.fit(X, y_dept)
with open('model_dept.pkl', 'wb') as f:
    pickle.dump(model_dept, f)
print("Saved model_dept.pkl")

# ─── 3. Обучение модели category_id ──────────────────────────────────────────
# Добавляем OOF предсказание department_id как признак (предотвращает лик)

print("\n=== Training category model ===")

# Добавляем dept_id как числовой признак
X_cat_train = np.column_stack([X, dept_oof])  # (N, 516)

model_cat = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.07,
    depth=8,
    loss_function='MultiClass',
    eval_metric='Accuracy',
    random_seed=42,
    verbose=200,
    task_type='CPU',
    thread_count=-1,
)

# Для ~4582 классов кросс-валидация дорогая — используем hold-out 20%
from sklearn.model_selection import train_test_split

X_tr, X_val, y_tr, y_val = train_test_split(
    X_cat_train, y_cat, test_size=0.2, random_state=42, stratify=None
)

model_cat.fit(
    X_tr, y_tr,
    eval_set=(X_val, y_val),
    early_stopping_rounds=50,
)

val_pred = model_cat.predict(X_val).flatten().astype(int)
print(f"Val category F1 (macro): {f1_score(y_val, val_pred, average='macro'):.4f}")

# Финал на всех данных
model_cat.fit(X_cat_train, y_cat)
with open('model_cat.pkl', 'wb') as f:
    pickle.dump(model_cat, f)
print("Saved model_cat.pkl")
```

---

## predict.py — скрипт инференса

```python
import numpy as np
import pickle
import csv

from preprocess import load_dataset, build_features, clean_text
import csv

def predict(test_path: str, output_path: str = 'prediction.csv'):
    # Загрузить модели
    with open('model_dept.pkl', 'rb') as f:
        model_dept = pickle.load(f)
    with open('model_cat.pkl', 'rb') as f:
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
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['department_id', 'category_id'])
        for dept, cat in zip(dept_pred, cat_pred):
            writer.writerow([dept, cat])

    print(f"Saved {output_path} ({len(dept_pred)} rows)")

if __name__ == "__main__":
    predict('data/test.tsv')
```

---

## Запуск

```bash
# 1. Обучение (один раз)
python train.py

# 2. Инференс на тесте
python predict.py
```

---

## Оптимизации для улучшения качества

### A. TF-IDF поверх хэш-признаков (если нужно выжать больше)

Заменить `ngram_hash_features` на `sklearn.feature_extraction.text.TfidfVectorizer` с `analyzer='char_wb'`, `ngram_range=(2,4)`, `max_features=10000`. Тогда признаковое пространство будет богаче, но обучение медленнее.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix

tfidf_title = TfidfVectorizer(analyzer='char_wb', ngram_range=(2,4), max_features=5000)
tfidf_desc  = TfidfVectorizer(analyzer='char_wb', ngram_range=(2,3), max_features=5000)
tfidf_cat   = TfidfVectorizer(analyzer='word',    ngram_range=(1,2), max_features=2000)

# fit только на train, transform на test
```

### B. LightGBM как альтернатива CatBoost

```python
import lightgbm as lgb

model = lgb.LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=127,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
)
```

### C. Ансамбль department + category через один мультивыходной прогон

Если метрика — совместная точность (dept, cat) одновременно, рассмотреть обучение одной модели с мульти-выходом или стекинг.

---

## Метрики валидации (ориентиры)

| Метрика | Ожидаемый результат |
|---|---|
| department F1 macro | ≥ 0.92 |
| category F1 macro | ≥ 0.65 |
| category Accuracy | ≥ 0.75 |

---

## Структура выходного файла `prediction.csv`

```
department_id,category_id
0,70508071
1,63041523
2,62740547
...
```

- Порядок строк соответствует порядку строк в `test.tsv`
- Только две колонки, без индекса
