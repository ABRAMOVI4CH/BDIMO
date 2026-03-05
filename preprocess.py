import csv
import hashlib
import re
from html import unescape
from typing import Dict, List, Tuple, Union

import numpy as np


def clean_text(text: str) -> str:
    """Убирает HTML-теги и нормализует пробелы в тексте."""
    if not text or not text.strip():
        return ""
    text = unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)  # убрать HTML теги
    text = re.sub(r"\\n", " ", text)  # литеральные \n
    text = re.sub(r"\s+", " ", text)  # схлопнуть пробелы
    return text.strip().lower()


def ngram_hash_features(text: str, n: int = 2, num_buckets: int = 256) -> np.ndarray:
    """
    Строит вектор длины num_buckets через хэши символьных n-грамм.

    Каждый n-грамм хэшируется в [0, num_buckets), соответствующий индекс
    инкрементируется. В конце вектор L2-нормализуется.
    """
    vec = np.zeros(num_buckets, dtype=np.float32)
    if not text:
        return vec

    text = text[:2000]  # обрезать слишком длинные описания
    if len(text) < n:
        return vec

    grams = [text[i : i + n] for i in range(len(text) - n + 1)]
    for gram in grams:
        h = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16) % num_buckets
        vec[h] += 1.0

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


def build_features(row: Dict[str, str]) -> np.ndarray:
    """
    Собирает полный вектор признаков по одной строке датасета.

    Использует текстовые поля (title, description, shop_category_name, vendor_name)
    и несколько простых скалярных фичей.
    """
    title = clean_text(row.get("title", ""))
    desc = clean_text(row.get("description", ""))
    cat = clean_text(row.get("shop_category_name", ""))
    vendor = clean_text(row.get("vendor_name", ""))

    # Конкатенируем поля с "весами" через повторение
    combined = f"{title} {title} {title} {cat} {cat} {vendor} {desc}"

    f_bigrams = ngram_hash_features(combined, n=2, num_buckets=256)
    f_trigrams = ngram_hash_features(combined, n=3, num_buckets=256)

    title_len = min(len(title), 500) / 500.0
    desc_len = min(len(desc), 3000) / 3000.0
    has_vendor = float(bool(vendor))

    scalars = np.array([title_len, desc_len, has_vendor], dtype=np.float32)

    return np.concatenate([f_bigrams, f_trigrams, scalars])


def load_dataset(
    path: str, has_labels: bool = True
) -> Union[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, List[Dict[str, str]]]]:
    """
    Загружает датасет из TSV и собирает матрицу признаков.

    Если has_labels=True, возвращает:
        X, y_dept, y_cat
    иначе:
        X, rows
    """
    rows: List[Dict[str, str]] = []
    X_list: List[np.ndarray] = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rows.append(row)
            X_list.append(build_features(row))

    if not X_list:
        raise ValueError(f"No rows read from {path}")

    X = np.vstack(X_list)

    if has_labels:
        y_dept = np.array([int(r["department_id"]) for r in rows], dtype=int)
        y_cat = np.array([int(r["category_id"]) for r in rows], dtype=int)
        return X, y_dept, y_cat

    return X, rows


if __name__ == "__main__":
    # Быстрый sanity-check для train.tsv в корне проекта
    X, y_dept, y_cat = load_dataset("train.tsv")
    print(f"X shape: {X.shape}")
    print(f"dept classes: {np.unique(y_dept)}")
    print(f"cat classes: {len(np.unique(y_cat))}")
    assert not np.isnan(X).any(), "NaN в признаках!"
    print("OK")

