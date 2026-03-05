# Задача: предобработка данных для классификации товаров

## Постановка задачи

Входной файл `train.tsv` (8605 строк) — товары с известными метками:
- **`department_id`** — отдел (16 уникальных классов: 0–15)
- **`category_id`** — подкатегория (~4582 уникальных значений)

Задача: обучить модель, которая по `test.tsv` (тот же формат, без целевых колонок) выдаёт `prediction.csv` с колонками `department_id`, `category_id`.

---

## Структура входных данных

| Поле | Описание | Пропуски |
|---|---|---|
| `vendor_name` | Название вендора | ~28 |
| `vendor_code` | Артикул вендора | ~3484 (40%) — ненадёжный признак |
| `title` | Название товара | 0 |
| `description` | Описание (HTML, длинный текст) | ~845 |
| `shop_category_name` | Категория в магазине (строка) | ~4 |
| `category_id` | **TARGET** подкатегория | — |
| `department_id` | **TARGET** отдел | — |

---

## Стратегия предобработки

### 1. Очистка текстовых полей

```python
import re
from html import unescape

def clean_text(text: str) -> str:
    """Убирает HTML-теги, нормализует пробелы."""
    if not text or not text.strip():
        return ""
    text = unescape(text)
    text = re.sub(r'<[^>]+>', ' ', text)       # убрать HTML теги
    text = re.sub(r'\\n', ' ', text)            # литеральные \n
    text = re.sub(r'\s+', ' ', text)            # схлопнуть пробелы
    return text.strip().lower()
```

### 2. Построение синтаксического дерева признаков (Feature Tree)

Идея: каждое текстовое поле интерпретируется через **хэш-сигнатуры n-граммов** вместо сырых токенов. Это даёт устойчивые числовые признаки фиксированной длины.

```python
import hashlib
import numpy as np

def ngram_hash_features(text: str, n: int = 2, num_buckets: int = 256) -> np.ndarray:
    """
    Строит вектор из 256 бит (uint8) через хэши символьных n-грамм.
    Каждый n-грамм хэшируется в [0, num_buckets), соответствующий бит инкрементируется.
    """
    vec = np.zeros(num_buckets, dtype=np.float32)
    text = text[:2000]  # обрезать длинные описания
    grams = [text[i:i+n] for i in range(len(text) - n + 1)]
    for gram in grams:
        h = int(hashlib.md5(gram.encode('utf-8')).hexdigest(), 16) % num_buckets
        vec[h] += 1
    # L2-нормализация
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec
```

**Почему это лучше сырых данных:**
- Хэши символьных биграмм/триграмм устойчивы к опечаткам и морфологии
- Фиксированная длина вектора — никаких проблем с OOV
- Быстро вычисляется без внешних NLP-библиотек

### 3. Полный набор признаков на один товар

```python
def build_features(row: dict) -> np.ndarray:
    title   = clean_text(row.get('title', ''))
    desc    = clean_text(row.get('description', ''))
    cat     = clean_text(row.get('shop_category_name', ''))
    vendor  = clean_text(row.get('vendor_name', ''))

    # Конкатенируем поля с весами через повторение
    combined = f"{title} {title} {title} {cat} {cat} {vendor} {desc}"

    f_bigrams  = ngram_hash_features(combined, n=2, num_buckets=256)
    f_trigrams = ngram_hash_features(combined, n=3, num_buckets=256)

    # Дополнительные скалярные признаки
    title_len  = min(len(title), 500) / 500
    desc_len   = min(len(desc),  3000) / 3000
    has_vendor = float(bool(vendor))

    scalars = np.array([title_len, desc_len, has_vendor], dtype=np.float32)

    return np.concatenate([f_bigrams, f_trigrams, scalars])
    # Итого: 256 + 256 + 3 = 515 признаков на товар
```

### 4. Загрузка и трансформация датасета

```python
import csv
import numpy as np

def load_dataset(path: str, has_labels: bool = True):
    rows, X_list = [], []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            rows.append(row)
            X_list.append(build_features(row))

    X = np.vstack(X_list)

    if has_labels:
        y_dept = np.array([int(r['department_id']) for r in rows])
        y_cat  = np.array([int(r['category_id'])   for r in rows])
        return X, y_dept, y_cat
    else:
        return X, rows
```

---

## Файловая структура проекта

```
project/
├── data/
│   ├── train.tsv
│   └── test.tsv
├── preprocess.py      # этот модуль
├── train.py           # следующий шаг (02_training.md)
├── predict.py         # финальный inference
└── prediction.csv     # результат
```

---

## Проверка предобработки (быстрый sanity-check)

```python
if __name__ == "__main__":
    X, y_dept, y_cat = load_dataset('data/train.tsv')
    print(f"X shape: {X.shape}")          # (8605, 515)
    print(f"dept classes: {np.unique(y_dept)}")
    print(f"cat classes:  {len(np.unique(y_cat))}")
    assert not np.isnan(X).any(), "NaN в признаках!"
    print("OK")
```
